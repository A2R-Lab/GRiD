"""The archive verifier accepts a small sound campaign and refuses each way its records can go wrong. CPU only."""
import base64
import copy
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import struct
import subprocess
import sys
import tarfile
import zipfile
import zlib

import pytest

from test.benchmarks.campaign import environments
from test.benchmarks.campaign import verify_archive as v

BLOCK, BATCHES = 'iiwa14-forward_dynamics', [2, 4]
KAPPA = [1000.] * 4
CONDITIONING = {'iiwa14': dict(fixture='f' * 64, oracle='c' * 64, k=KAPPA)}
CALL_US = {'grid_cuda': 10., 'grid_jax': 30., 'cusadi2_jax': 20., 'cusadi2_pin': 40.}


def check(batch, error, *, pair=False, dtype='float32'):
    """One comparison whose every state has a reference peak of 100 and the given largest error."""
    limit = 1e-3 + 2e-4 * 100
    row = (100., 100., error, error, error - limit, float(error > limit))
    allowance = 100 * min(2**-24 * (256 + 4 * KAPPA[0]), v.CAP)
    passed = error <= limit or (dtype == 'float32' and row[4] <= allowance and error <= .2)
    tier = 'strict' if error <= limit else 'fp32' if passed else 'rejected'
    out = dict(atol=1e-3, rtol=2e-4, passed=passed, strict=error <= limit, tier=tier,
               blocks=[dict(shape=[batch, 7], max_abs=error, bad_entries=int(row[5]) * batch)],
               natural=[dict(states=base64.b64encode(zlib.compress(struct.pack('<6d', *row) * batch)).decode())])
    if pair:
        out.update(reproducible='bitwise' if error == 0 else tier, scale='oracle')
    return out


def make_job(backend):
    return dict(robot='iiwa14', operation='forward_dynamics', backend=backend, algorithm='inverse mass and RNEA', cpu_threads=None,
                boundary='framework_gpu_call_to_completion' if backend == 'grid_jax' else 'native_gpu_call_to_completion',
                batches=BATCHES, unavailable=None)


def make_worker(backend, repeat=None, error=1e-4):
    metadata = dict(backend=backend, dtype='float32', library_sha256=backend.ljust(64, '0'), source_urdf_sha256='u' * 64, workspace_slots=4)
    if backend.startswith('grid_'):
        metadata['build_metadata'] = dict(dtype='float32', num_vel=7)
    cells = []
    for n in BATCHES:
        checks = dict(before=check(n, error), repeat=check(n, error), variation=check(n, 0., pair=True))
        cell = dict(batch=n, status='validated', rows_checked=n, entries=7 * n, checks=checks, metadata=metadata)
        if repeat is not None:
            checks.update(last=check(n, error), pre_post=check(n, 0., pair=True))
            cell.update(status='measured', samples_us=[CALL_US[backend] * (1 + repeat / 100) + i / 1000 for i in range(30)])
        cells.append(cell)
    return dict(schema='compute-1', complete=True, purpose='correctness' if repeat is None else 'measurement', job=make_job(backend),
                requested=BATCHES, collector={'compute.py': 'd' * 64}, fixture=dict(nv=7, urdf_sha256='u' * 64),
                fixture_sha256='f' * 64, oracle_sha256='o' * 64, cells=cells)


class Campaign:
    """A complete campaign in memory. A test changes one thing, seals it again as an honest writer would, and verifies."""
    def __init__(self):
        self.workers = {(phase, b): make_worker(b, None if phase == 'preflight' else int(phase[-1]))
                        for phase in ('preflight', 'repeat-0', 'repeat-1', 'repeat-2') for b in CALL_US}
        self.eligible = {f'{b}-1': list(BATCHES) for b in CALL_US}
        self.log = [f'{BLOCK} repeat-{r} {b}-1 {BATCHES}' for r in range(3) for b in CALL_US]
        self.extra, self.dropped, self.approvals = [], set(), {}

    def seal(self, phase, backend):
        w = self.workers[phase, backend]
        for c in w['cells']:
            if 'metadata' in c:
                c['artifact'] = v.same({k: x for k, x in c['metadata'].items() if k in v.IDENTITY})
        return json.dumps(w).encode()

    def stream(self):
        members = [('final-preflight/plan.json', json.dumps(dict(paths=[make_job(b) for b in CALL_US], collector={'compute.py': 'd' * 64})).encode()),
                   (f'final-preflight/{BLOCK}/eligible.json', json.dumps(self.eligible).encode())]
        for (phase, b), w in self.workers.items():
            record = self.seal(phase, b)
            approved = self.approvals.get((phase, b), None if phase == 'preflight' else json.loads(self.seal('preflight', b)))
            request = json.dumps(dict(job=w['job'], batches=BATCHES, phase=w['purpose'], approved=approved)).encode()
            seal = json.dumps(dict(record=hashlib.sha256(record).hexdigest(), request=hashlib.sha256(request).hexdigest())).encode()
            for file, raw in (('request.json', request), ('out/worker.json', record), ('seal.json', seal)):
                members.append((f'final-preflight/{BLOCK}/{phase}/{b}-1/{file}', raw))
        members.append(('measure-main/launch-01-1.log', '\n'.join(self.log).encode()))
        out = io.BytesIO()
        with tarfile.open(fileobj=out, mode='w') as tar:
            for name, raw in [m for m in members if m[0] not in self.dropped] + self.extra:
                info = tarfile.TarInfo(name)
                info.size = len(raw)
                tar.addfile(info, io.BytesIO(raw))
        return io.BytesIO(out.getvalue())


def publish(folder, rows):
    """Write the published tables of a campaign, as the campaign's own reporter would."""
    pairs = list(v.pair_table(rows))
    for name, table in {'main/cases.csv': v.case_table(rows), 'main/pairs.csv': pairs, 'main/by_operation.csv': v.operation_table(pairs),
                        'main/coverage.csv': v.coverage_table(rows),
                        'all-cases.csv': v.all_cases_table(rows)}.items():
        table = list(table)
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w', newline='') as stream:
            w = csv.DictWriter(stream, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)


@pytest.fixture
def published(tmp_path):
    rows, _ = v.classify('main', v.read_stream(Campaign().stream(), CONDITIONING))
    publish(tmp_path, rows)
    return tmp_path


def verify(campaign, folder):
    expected = {'main': dict(rows=8, accepted=8, noisy=0, coverage_excluded=0, rejected=0, excluded=0)}
    return v.verify(campaign.stream(), folder, CONDITIONING, expected)


def test_a_sound_campaign_reproduces_its_tables(published):
    rows, summary, differences = verify(Campaign(), published)
    assert differences == [] and summary['series']['main']['accepted'] == 8
    native = rows['main'][0]
    assert native['path'] == 'grid_cuda' and native['tier'] == 'strict' and native['reproducible'] == 'bitwise'
    assert native['median_us'] == pytest.approx(10.1 + .0145)          # the middle one of three medians, each of 30 samples
    jax = next(p for p in v.pair_table(rows['main']) if p['cohort'] == 'interface')
    assert jax['other_over_base'] == pytest.approx(3, rel=1e-2)


@pytest.mark.parametrize('error, dtype, grade', [(.02, 'float32', 'strict'), (.04, 'float32', 'fp32'), (.06, 'float32', 'rejected'),
                                                 (.25, 'float32', 'rejected'), (.04, 'float64', 'rejected')])
def test_accuracy_rule_boundaries(error, dtype, grade):
    # Strict allows 0.021 here. The FP32 budget adds 100 * 2**-24 * (256 + 4000) = 0.0254.
    found = v.grade_check(check(2, error, dtype=dtype), make_job('grid_cuda'), dtype, KAPPA, [[2, 7]], None)
    assert found['grade'] == grade


def test_a_relabelled_verdict_is_refused():
    wrong = check(2, .06)
    wrong.update(passed=True, tier='fp32')
    with pytest.raises(v.Refused, match='the rule gives rejected'):
        v.grade_check(wrong, make_job('grid_cuda'), 'float32', KAPPA, [[2, 7]], None)


def test_a_noisy_case_never_yields_a_ratio(published):
    c = Campaign()
    for cell in c.workers['repeat-2', 'grid_cuda']['cells']:
        cell['samples_us'] = [2 * x for x in cell['samples_us']]
    rows, _, differences = verify(c, published)
    assert [r['status'] for r in rows['main'][:2]] == ['noisy', 'noisy'] and rows['main'][0]['median_us'] is None
    assert all(p['other_over_base'] is None for p in v.pair_table(rows['main']) if 'grid_cuda' in (p['base'], p['other']))
    assert any('pairs.csv' in d and 'other_over_base' in d for d in differences) and any('counts are' in d for d in differences)


def wrong_binary(c):
    for cell in c.workers['repeat-1', 'grid_jax']['cells']:
        cell['metadata'] = dict(cell['metadata'], library_sha256='b' * 64)


def wrong_launch_setting(c):
    for cell in c.workers['repeat-1', 'grid_cuda']['cells']:
        cell['metadata'] = dict(cell['metadata'], workspace_slots=2)


def changed_model(c):
    c.workers['repeat-0', 'grid_cuda']['fixture'] = dict(nv=7, urdf_sha256='x' * 64)


def path_loaded_another_model(c):
    for cell in c.workers['preflight', 'cusadi2_pin']['cells']:
        cell['metadata'] = dict(cell['metadata'], source_urdf_sha256='x' * 64)


def changed_inputs(c):
    c.workers['repeat-0', 'grid_cuda']['fixture_sha256'] = 'x' * 64


def stale_record_of_an_older_collector(c):
    c.workers['repeat-2', 'cusadi2_jax']['collector'] = {'compute.py': 'e' * 64}


def stale_preflight(c):
    old = make_worker('grid_cuda', error=2e-4)
    c.approvals['repeat-1', 'grid_cuda'] = old


def lost_worker(c):
    del c.workers['repeat-2', 'grid_jax']


def lost_batch(c):
    c.workers['repeat-2', 'grid_jax']['cells'].pop()


def repeat_copied_from_another(c):
    for cell, other in zip(c.workers['repeat-1', 'grid_cuda']['cells'], c.workers['repeat-0', 'grid_cuda']['cells']):
        cell['samples_us'] = list(other['samples_us'])


def file_stored_twice(c):
    c.extra.append((f'final-preflight/{BLOCK}/repeat-0/grid_cuda-1/seal.json', b'{}'))


def worker_outside_the_plan(c):
    c.extra.append((f'final-preflight/{BLOCK}/repeat-3/grid_cuda-1/seal.json', b'{}'))


def interrupted_before_the_seal(c):
    c.dropped.add(f'final-preflight/{BLOCK}/repeat-2/cusadi2_pin-1/seal.json')


def interrupted_worker(c):
    c.workers['repeat-2', 'cusadi2_pin']['complete'] = False


def record_edited_after_the_seal(c):
    c.dropped.add(f'final-preflight/{BLOCK}/repeat-0/grid_cuda-1/seal.json')
    c.extra.append((f'final-preflight/{BLOCK}/repeat-0/grid_cuda-1/seal.json', json.dumps(dict(record='0' * 64, request='0' * 64)).encode()))


def launch_missing_from_the_log(c):
    c.log.pop()


def eligibility_widened(c):
    c.eligible['grid_jax-1'] = [2]


@pytest.mark.parametrize('damage, reason', [
    (wrong_binary, 'binary, model or launch settings differ'), (wrong_launch_setting, 'binary, model or launch settings differ'),
    (changed_model, 'model changed'), (path_loaded_another_model, 'loaded another model'), (changed_inputs, 'frozen fixture'),
    (stale_record_of_an_older_collector, 'another collector'), (stale_preflight, 'approved against another preflight'),
    (lost_worker, 'worker missing'), (lost_batch, 'batches missing'), (repeat_copied_from_another, 'the same samples'),
    (file_stored_twice, 'appears twice'), (worker_outside_the_plan, 'outside the plan'), (interrupted_before_the_seal, 'interrupted'),
    (interrupted_worker, 'did not finish'), (record_edited_after_the_seal, 'seal does not match'),
    (launch_missing_from_the_log, 'dispatch log'), (eligibility_widened, 'eligible batches changed')], ids=lambda x: getattr(x, '__name__', None))
def test_damaged_records_are_refused(published, damage, reason):
    campaign = Campaign()
    damage(campaign)
    with pytest.raises(v.Refused, match=reason):
        verify(campaign, published)


def first(c):
    return c.workers['repeat-1', 'grid_cuda']['cells'][0]


def set_state(check, **values):
    """Rewrite the first state's error statistics: peak, norm, error, error_norm, excess, misses."""
    raw = bytearray(zlib.decompress(base64.b64decode(check['natural'][0]['states'])))
    names = ('peak', 'norm', 'error', 'error_norm', 'excess', 'misses')
    row = dict(zip(names, struct.unpack_from('<6d', raw)))
    row.update(values)
    struct.pack_into('<6d', raw, 0, *(row[n] for n in names))
    check['natural'][0]['states'] = base64.b64encode(zlib.compress(bytes(raw))).decode()


def put(path, value):
    """Set one nested field of the first measured cell."""
    def edit(c):
        at = first(c)
        for key in path[:-1]:
            at = at[key]
        at[path[-1]] = value
    return edit


def on_worker(field, value):
    return lambda c: c.workers['repeat-1', 'grid_cuda'].update({field: value})


def short_statistics(c):
    first(c)['checks']['before']['natural'][0]['states'] = base64.b64encode(zlib.compress(bytes(48))).decode()


def nameless_program(c):
    seal = c.seal
    def forged(phase, backend):
        w = json.loads(seal(phase, backend))
        if (phase, backend) == ('repeat-1', 'grid_cuda'):
            w['cells'][0]['artifact'] = '0' * 64
        return json.dumps(w).encode()
    c.seal = forged


def error_cell(c, **more):
    c.workers['repeat-1', 'grid_cuda']['cells'][0] = dict(batch=2, status='error', reason='RESOURCE_EXHAUSTED', **more)


def failed_in_one_repeat(c):
    error_cell(c)


def error_with_results(c):
    error_cell(c, samples_us=[1.])


def preflight_with_samples(c):
    c.workers['preflight', 'grid_cuda']['cells'][0]['samples_us'] = [1.] * 30


def pinned_threads_ignored(c):
    c.workers['preflight', 'grid_cuda']['job']['cpu_threads'] = 8


def another_path_in_its_place(c):
    c.workers['repeat-1', 'grid_cuda'] = make_worker('cusadi2_pin', 1)


def preflight_in_its_place(c):
    c.workers['repeat-1', 'grid_cuda'] = make_worker('grid_cuda')


def other_reference_answers(c):
    for (_, b), w in c.workers.items():
        if b == 'grid_jax':
            w['oracle_sha256'] = 'x' * 64


@pytest.mark.parametrize('damage, reason', [
    (put(('checks', 'before', 'rtol'), 1e-3), 'strict tolerance changed'),
    (put(('checks', 'before', 'blocks'), [dict(shape=[7, 2], max_abs=0., bad_entries=0)]), 'output axes changed'),
    (put(('checks', 'before', 'natural'), []), 'coefficient blocks missing'),
    (short_statistics, 'states missing'),
    (lambda c: set_state(first(c)['checks']['before'], excess=float('nan')), 'not finite'),
    (lambda c: set_state(first(c)['checks']['before'], norm=1.), 'impossible error statistic'),
    (lambda c: set_state(first(c)['checks']['before'], misses=1., excess=1e-5), 'smaller than the absolute tolerance'),
    (put(('checks', 'before', 'blocks', 0, 'bad_entries'), 1), 'miss count differs'),
    (lambda c: set_state(first(c)['checks']['variation'], peak=50., norm=50.), 'judged against another reference'),
    (put(('rows_checked',), 1), 'not checked in full'),
    (lambda c: first(c)['checks'].pop('pre_post'), 'accuracy check pre_post missing'),
    (put(('checks', 'variation', 'reproducible'), 'fp32'), 'repeat grade fp32 is not supported'),
    (put(('checks', 'another'), {}), 'unexpected accuracy check'),
    (error_with_results, 'failed cell carries results'), (failed_in_one_repeat, 'failed in only some repeats'),
    (put(('status',), 'rejected'), 'recorded status rejected'), (nameless_program, 'program identity'),
    (put(('metadata', 'build_metadata'), dict(dtype='float32', num_vel=6)), 'another model or precision'),
    (put(('samples_us',), [1.] * 29), 'invalid samples'), (preflight_with_samples, 'samples without a valid answer'),
    (lambda c: first(c)['samples_us'].__setitem__(0, 0.), 'invalid samples'),
    (pinned_threads_ignored, 'CPU thread count'), (on_worker('requested', [2, 8]), 'batches missing'),
    (another_path_in_its_place, 'ran another job'), (preflight_in_its_place, 'wrong phase'),
    (other_reference_answers, 'reference answers changed')])
def test_inconsistent_records_are_refused(published, damage, reason):
    campaign = Campaign()
    damage(campaign)
    with pytest.raises(v.Refused, match=reason):
        verify(campaign, published)


def test_a_failure_in_every_repeat_is_an_exclusion():
    c = Campaign()
    for r in range(3):
        c.workers[f'repeat-{r}', 'grid_jax']['cells'][1] = dict(batch=4, status='error', reason='RESOURCE_EXHAUSTED')
    rows, _ = v.classify('main', v.read_stream(c.stream(), CONDITIONING))
    row = next(r for r in rows if r['path'] == 'grid_jax' and r['batch'] == 4)
    assert (row['status'], row['reason'], row['median_us']) == ('excluded', 'RESOURCE_EXHAUSTED', None)


def test_a_failed_answer_is_a_rejection_and_is_never_measured():
    c = Campaign()
    for cell in c.workers['preflight', 'cusadi2_pin']['cells']:
        cell.update(status='rejected', checks=dict(before=check(cell['batch'], .06)))
    c.eligible['cusadi2_pin-1'] = []
    for r in range(3):
        del c.workers[f'repeat-{r}', 'cusadi2_pin']
    c.log = [line for line in c.log if 'cusadi2_pin' not in line]
    rows, _ = v.classify('main', v.read_stream(c.stream(), CONDITIONING))
    assert [r['status'] for r in rows if r['path'] == 'cusadi2_pin'] == ['rejected', 'rejected']


def test_frax_chart_exclusion_needs_its_evidence():
    w = object.__new__(v.Worker)
    w.job = dict(backend='frax')
    cell = dict(batch=8, status='coverage_excluded', excluded_samples=2, worst_chart_condition=12., max_chart_condition=10)
    assert w.cell(cell, {}, [])['excluded'] == 2
    for wrong in (dict(excluded_samples=0), dict(worst_chart_condition=9.), dict(max_chart_condition=11)):
        with pytest.raises(v.Refused, match='no evidence'):
            w.cell(dict(cell, **wrong), {}, [])
    w.job = dict(backend='grid_cuda')
    with pytest.raises(v.Refused, match='no evidence'):
        w.cell(cell, {}, [])


def test_repeated_keys_and_missing_plans_are_refused():
    with pytest.raises(v.Refused, match='repeated JSON key'):
        v.parse(b'{"a": 1, "a": 2}')
    c = Campaign()
    c.dropped.add('final-preflight/plan.json')
    with pytest.raises(v.Refused, match='plan missing'):
        v.read_stream(c.stream(), CONDITIONING)


def test_a_pair_needs_the_same_inputs():
    rows, _ = v.classify('main', v.read_stream(Campaign().stream(), CONDITIONING))
    rows[0]['oracle'] = 'x' * 64
    with pytest.raises(v.Refused, match='had different inputs'):
        list(v.pair_table(rows))


def test_profiler_table_needs_every_path_and_ten_replays():
    rows, _ = v.classify('main', v.read_stream(Campaign().stream(), CONDITIONING))
    def record(backend, count=10):
        core = dict(role='core', block=[256, 1, 1])
        return dict(spec=dict(block=BLOCK, backend=backend), results=[dict(batch=2, signature=[core], replays=[dict(active_ns=5000)] * count)])
    kernels = {b: record(b) for b in CALL_US}
    row, = v.matched_table(rows, kernels)
    assert row['grid_cuda_active_us'] == 5 and row['grid_cuda_threads'] == 256 and row['grid_shorter_than_both_call_us'] == 'yes'
    with pytest.raises(v.Refused, match='incomplete or repeated'):
        list(v.matched_table(rows, dict(kernels, grid_jax=record('grid_jax', 9))))
    del kernels['cusadi2_jax']
    with pytest.raises(v.Refused, match='cusadi2_jax is missing'):
        list(v.matched_table(rows, kernels))


def test_an_abandoned_attempt_is_reported_and_adds_no_row(published):
    c = Campaign()
    c.extra.append((f'final-preflight/{BLOCK}/repeat-0/.grid_cuda-1-x1/request.json', json.dumps(dict(approved=None)).encode()))
    c.log.insert(0, c.log[0])
    rows, summary, differences = verify(c, published)
    assert differences == [] and len(rows['main']) == 8
    assert summary['abandoned']['main'] == [f'{BLOCK}/repeat-0/.grid_cuda-1-x1']


@pytest.mark.parametrize('edit, reason', [
    (lambda rows: rows[1:], 'is missing'), (lambda rows: rows + rows[:1], 'is listed twice'),
    (lambda rows: [dict(rows[0], median_us='9.5')] + rows[1:], "median_us is '9.5'"),
    (lambda rows: [dict(rows[0], batch='8')] + rows, 'has no record')], ids=['lost', 'duplicated', 'edited', 'invented'])
def test_published_table_edits_are_found(published, edit, reason):
    path = published / 'main/cases.csv'
    with path.open(newline='') as stream:
        rows = edit(list(csv.DictReader(stream)))
    with path.open('w', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    assert any(reason in d for d in verify(Campaign(), published)[2])


def test_inputs_are_pinned(tmp_path):
    (tmp_path / 'table.csv').write_text('a\n')
    lock = {'files': {'campaign': {'table.csv': hashlib.sha256(b'a\n').hexdigest()}}}
    v.check_inputs(lock, dict(campaign=tmp_path))
    (tmp_path / 'table.csv').write_text('b\n')
    with pytest.raises(v.Refused, match='differs from archive.lock.json'):
        v.check_inputs(lock, dict(campaign=tmp_path))
    (tmp_path / 'table.csv').unlink()
    with pytest.raises(v.Refused, match='is missing'):
        v.check_inputs(lock, dict(campaign=tmp_path))


# Environments ------------------------------------------------------------------------------------

@pytest.fixture
def here():
    """This test's own interpreter, described the way the lock describes an environment."""
    import importlib.metadata as m
    return dict(python=sys.version.split()[0], packages=dict(pytest=m.version('pytest')))


def test_environment_drift_is_named(here):
    assert environments.check_environment('main', sys.executable, here) == []
    changed = copy.deepcopy(here)
    changed['packages'].update({'pytest': '0.0.1', 'no-such-comparator': '1.0'})
    assert [d.split(' is ')[0] for d in environments.check_environment('main', sys.executable, changed)] == \
        ['main: pytest', 'main: no-such-comparator']
    assert 'the lock names 3.0.0' in environments.check_environment('main', sys.executable, dict(here, python='3.0.0'))[0]
    assert 'did not run' in environments.check_environment('main', '/no/such/python', here)[0]
    missing = dict(here, files=[dict(package='pytest', path='pytest/__init__.py', sha256='0' * 64)])
    assert 'pytest/__init__.py is' in environments.check_environment('main', sys.executable, missing)[0]


def test_checkout_must_be_at_the_commit_and_clean(tmp_path):
    def git(*args):
        return subprocess.run(['git', '-C', str(tmp_path), '-c', 'user.name=t', '-c', 'user.email=t', *args], capture_output=True, text=True, check=True).stdout
    git('init', '-q')
    (tmp_path / 'a.py').write_text('1\n')
    git('add', 'a.py')
    git('commit', '-qm', 'a')
    head = git('rev-parse', 'HEAD').strip()
    assert environments.check_checkout('x', tmp_path, head) == []
    assert 'the lock names 000' in environments.check_checkout('x', tmp_path, '0' * 40)[0]
    (tmp_path / 'a.py').write_text('2\n')
    assert 'local changes' in environments.check_checkout('x', tmp_path, head)[0]
    git('checkout', '-q', 'a.py')
    (tmp_path / 'b.py').write_text('')
    assert 'local changes' in environments.check_checkout('x', tmp_path, head)[0]
    assert 'not a readable checkout' in environments.check_checkout('x', tmp_path / 'none', head)[0]


def test_wheel_and_its_installed_files(tmp_path):
    wheel, site = tmp_path / 'p.whl', tmp_path / 'site'
    with zipfile.ZipFile(wheel, 'w') as z:
        z.writestr('p/a.py', '1\n')
    lock = dict(sha256=hashlib.sha256(wheel.read_bytes()).hexdigest())
    (site / 'p').mkdir(parents=True)
    (site / 'p/a.py').write_text('1\n')
    assert environments.check_wheel(wheel, lock, site) == []
    (site / 'p/a.py').write_text('2\n')
    assert 'differs from the wheel' in environments.check_wheel(wheel, lock, site)[0]
    assert 'the lock names 00' in environments.check_wheel(wheel, dict(sha256='00'))[0]


def test_competitors_stay_out_of_normal_installs():
    root = Path(__file__).resolve().parents[2]
    lock = json.loads((root / 'test/benchmarks/campaign/environments.lock.json').read_text())
    optional = {'mujoco-warp', 'warp-lang', 'nvidia-curobo', 'bard', 'casadi', 'cusadi2'}
    assert optional <= {p for e in lock['environments'].values() for p in e['packages']}
    named = re.compile(rf"""(?:^\s*(?:- )?|["' ])({'|'.join(optional)})(?=[\s"'<>=~\[]|$)""", re.M)
    assert named.search('x\n  "casadi>=3"') and named.search('- bard') and named.search('pip install warp-lang')
    for file in ('pyproject.toml', 'setup.py', 'install/requirements-dev.txt', 'install/environment.yml',
                 'install/base_install.sh', 'install/developer_install.sh'):
        assert not (found := named.findall((root / file).read_text().lower())), f'{file}: {found}'
