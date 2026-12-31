"""Rebuild the December 21, 2026 benchmark tables from the raw records, offline.

    python test/benchmarks/campaign/verify_archive.py <timed-dec21> <fair-dec20>

Standard library only: no GPU, no GRiD import, no competitor package, nothing timed and nothing
written. The zstd command reads the archive. Every input is pinned by archive.lock.json. Each case is
classified again from its own samples and per-state error statistics, and the published tables must
follow from those classifications. Any difference is printed with its row and the exit code is 1.
"""
import argparse
import ast
import base64
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median
import struct
import subprocess
import sys
import tarfile
import zlib

HERE = Path(__file__).resolve().parent
SERIES = {'main': 'final-preflight', 'fp64': 'double/qualification'}
STATE = struct.Struct('<6d')     # peak and norm of the reference, peak and norm of the error, worst excess over strict, misses
SOLVES = {'minv', 'forward_dynamics', 'aba', 'forward_dynamics_gradient', 'fdsva_so'}
STAGES = ('before', 'repeat', 'variation', 'last', 'pre_post')
PAIRED = {'variation', 'pre_post'}
CAP = .002                       # largest FP32 allowance, as a fraction of the block's peak and of its norm
WORKER = re.compile(r'(?P<block>[^/]+)/(?P<phase>preflight|repeat-\d+)/(?P<path>[^/]+)/(?P<file>request\.json|seal\.json|out/worker\.json)')
# Metadata that names the program and how it is launched. A repeat must match its preflight in every other field too.
IDENTITY = set('''backend dtype library_sha256 function_sha256 plan_sha256 bridge_sha256 kernel_bridge_sha256
    artifact_header_sha256 driver_sha256 bridge_flags library_version pin_version mujoco_version version workspace_slots
    threads_requested active_cpu_threads launch_policy shared_object_sha256 model_xml_sha256 chart convention method
    codegen_cache_key source_urdf_sha256 runtime model_policy active_jit matmul_precision cuda_arch driver_key commit'''.split())


class Refused(ValueError):
    """The records do not support the tables."""


def need(ok, why):
    if not ok:
        raise Refused(why)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def same(value):
    return sha(json.dumps(value, sort_keys=True).encode())


def parse(raw):
    def pairs(items):
        need(len(dict(items)) == len(items), 'repeated JSON key')
        return dict(items)
    def constant(name):
        raise Refused(f'JSON holds {name}')
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)


def path_name(job):
    return f"{job['backend']}-{job['cpu_threads'] or 1}"


def table_name(job):
    return job['backend'] + (f"/{job['cpu_threads']}t" if job['cpu_threads'] else '')


def expected_shapes(job, batch, nv):
    op = job['operation']
    if op.endswith('sva_so'):
        return [[batch, nv, nv, nv]] * 4
    if op.startswith('end_effector_pose'):
        return [[batch, 6] + [nv] * (op.endswith('_gradient') + 2 * op.endswith('_hessian'))]
    if op in ('crba', 'minv'):
        return [[batch, nv, nv]]
    return [[batch, nv, 2 * nv] if op.endswith('_gradient') else [batch, nv]]


def grade_check(check, job, dtype, kappa, shapes, reference):
    """Apply fair-dec20/METHOD.md to one comparison. Returns its grade and the worst relative errors."""
    need(check['atol'] == 1e-3 and check['rtol'] == 2e-4, 'strict tolerance changed')
    need([b['shape'] for b in check['blocks']] == shapes, 'output axes changed')
    op, batch = job['operation'], shapes[0][0]
    # Position and rotation, configuration and velocity, and each Hessian are judged apart.
    parts = 4 if op.endswith('sva_so') else 2 if op.startswith('end_effector_pose') or op.endswith('_gradient') else 1
    need(len(check['natural']) == parts, 'coefficient blocks missing')
    width = sum(math.prod(s) for s in shapes) // (batch * parts)
    grade, misses, scales, worst = 'strict', 0, [], defaultdict(list)
    for part in check['natural']:
        raw = zlib.decompress(base64.b64decode(part['states'], validate=True))
        need(len(raw) == STATE.size * batch, 'states missing from the error statistics')
        for i, (peak, norm, error, error_norm, excess, count) in enumerate(STATE.iter_unpack(raw)):
            need(all(map(math.isfinite, (peak, norm, error, error_norm, excess, count))), 'error statistic is not finite')
            need(0 <= peak <= norm * (1 + 1e-12) and norm <= peak * math.sqrt(width) * (1 + 1e-12)
                 and 0 <= error <= error_norm * (1 + 1e-12) and error_norm <= error * math.sqrt(width) * (1 + 1e-12)
                 and count == int(count) and 0 <= count <= width and (count > 0) == (excess > 0), 'impossible error statistic')
            need(count == 0 or error > 1e-3, 'a miss is smaller than the absolute tolerance')
            scales.append((peak, norm))
            k = kappa[i] if op in SOLVES else 0.
            worst['peak_relative'].append(error / peak if peak else math.inf if error else 0.)
            worst['normwise'].append(error_norm / norm if norm else math.inf if error_norm else 0.)
            if k:
                worst['conditioned'].append(error / (peak * 2**-24 * k) if peak else math.inf if error else 0.)
            if count:
                misses += int(count)
                allowance = peak * min(2**-24 * (256 + 4 * k), CAP)
                if dtype != 'float32' or not peak or excess > allowance or error > CAP * peak or error_norm > CAP * norm:
                    grade = 'rejected'
                elif grade == 'strict':
                    grade = 'fp32'
    need(misses == sum(b['bad_entries'] for b in check['blocks']), 'miss count differs from the per-state statistics')
    need(reference is None or scales == reference, 'a pair was judged against another reference')
    need(check['tier'] == grade and check['passed'] is (grade != 'rejected') and check['strict'] is (misses == 0),
         f"recorded verdict {check['tier']}, the rule gives {grade}")
    return dict(grade=grade, misses=misses, scales=scales, worst={k: max(v) for k, v in worst.items()})


def grade_cell(cell, job, nv, kappa, measured):
    """Judge every comparison in one cell. A pair also gets a repeat grade."""
    dtype, shapes = cell['metadata']['dtype'], expected_shapes(job, cell['batch'], nv)
    need(cell['rows_checked'] == cell['batch'] and cell['entries'] == sum(map(math.prod, shapes)), 'output not checked in full')
    found = {}
    for stage in STAGES if measured else STAGES[:3]:
        # The collector stops after a failed first answer, and after a failed repeat or pair before sampling.
        if stage in ('repeat', 'last') and any(v['grade'] == 'rejected' for v in found.values()):
            break
        need(stage in cell['checks'], f'accuracy check {stage} missing')
        check = cell['checks'][stage]
        reference = found['before']['scales'] if stage in PAIRED and dtype == 'float32' else None
        found[stage] = grade_check(check, job, dtype, kappa, shapes, reference)
        if stage in PAIRED:
            seen = check['reproducible']
            identical = all(b['max_abs'] == 0 for b in check['blocks'])
            need(seen == found[stage]['grade'] or (seen == 'bitwise' and identical), f'repeat grade {seen} is not supported')
            found[stage]['repeat'] = seen
    need(set(cell['checks']) == set(found), 'unexpected accuracy check')
    return dict(found=found, failed=[s for s, v in found.items() if v['grade'] == 'rejected'])


class Worker:
    """The parts of one worker record needed later. Built and dropped one at a time."""
    def __init__(self, raw, plan, conditioning):
        w = parse(raw)
        self.digest, self.canonical, self.job = sha(raw), same(w), w['job']
        self.purpose, self.requested = w['purpose'], w['requested']
        self.fixture, self.oracle = w.get('fixture_sha256'), w.get('oracle_sha256')
        need(w['schema'] == 'compute-1' and w['complete'] is True and 'error' not in w, 'worker did not finish')
        need(w['collector'] == plan['collector'], 'worker used another collector')
        need([c['batch'] for c in w['cells']] == w['requested'], 'batches missing, repeated or out of order')
        table = conditioning[self.job['robot']]
        need(self.fixture == table['fixture'], 'inputs differ from the frozen fixture')
        need(w['fixture']['urdf_sha256'] == plan['models'].setdefault(self.job['robot'], w['fixture']['urdf_sha256']), 'model changed')
        need(self.job['operation'] != 'crba' or self.oracle == table['oracle'], 'condition numbers belong to another mass matrix')
        self.cells = {c['batch']: self.cell(c, w['fixture'], table['k']) for c in w['cells']}

    def cell(self, c, fixture, kappa):
        out = dict(status=c['status'], reason=c.get('reason'), metadata=c.get('metadata', {}), samples=c.get('samples_us'))
        if c['status'] == 'coverage_excluded':
            need(self.job['backend'] == 'frax' and 0 < c['excluded_samples'] <= c['batch']
                 and c['worst_chart_condition'] > c['max_chart_condition'] == 10, 'chart exclusion has no evidence')
            return dict(out, excluded=c['excluded_samples'])
        if c['status'] == 'error':
            need(set(c) == {'batch', 'status', 'reason'} and c['reason'], 'failed cell carries results')
            return out
        measured = self.purpose == 'measurement'
        out.update(grade_cell(c, self.job, fixture['nv'], kappa, measured))
        want = 'rejected' if out['failed'] else 'measured' if measured else 'validated'
        need(c['status'] == want, f"recorded status {c['status']}, the checks give {want}")
        m = c['metadata']
        need(m.get('source_urdf_sha256', fixture['urdf_sha256']) == fixture['urdf_sha256'], 'path loaded another model')
        need(c['artifact'] == same({k: v for k, v in m.items() if k in IDENTITY}), 'program identity does not match its metadata')
        need(self.job['cpu_threads'] in (None, m.get('active_cpu_threads')), 'CPU thread count differs from the label')
        if self.job['backend'].startswith('grid_'):
            build = m['build_metadata']
            need(build['dtype'] == m['dtype'] and build['num_vel'] == fixture['nv'], 'GRiD build belongs to another model or precision')
        if want == 'measured':
            xs = c['samples_us']
            need(len(xs) == 30 and all(type(x) in (int, float) and 0 < x < math.inf for x in xs), 'invalid samples')
        else:
            need('samples_us' not in c, 'samples without a valid answer')
        # Another operation may add libraries to the shared Pinocchio cache between runs.
        out['identity'] = c['artifact'], same({k: v for k, v in m.items() if k != 'jit_libraries'})
        return out


def read_stream(stream, conditioning):
    """Collect the raw records from one tar stream. Nothing is unpacked."""
    kept = {'logs': defaultdict(list), 'kernels': {}, 'plans': {}, 'eligible': defaultdict(dict)}
    raw_plan, files = {}, defaultdict(lambda: defaultdict(dict))
    seen, pending = set(), []
    with tarfile.open(fileobj=stream, mode='r|') as tar:
        for member in tar:
            name = member.name.removeprefix('./')
            if not member.isfile():
                need(member.isdir(), f'{name} is not a regular file')
                continue
            need(name not in seen, f'{name} appears twice')
            seen.add(name)
            if m := re.fullmatch(r'measure-(main|fp64)/launch-(\d+)-\d+\.log', name):
                kept['logs'][m[1]].append((int(m[2]), tar.extractfile(member).read().decode()))
            elif m := re.fullmatch(r'traces/([^./][^/]*)/kernels\.json', name):
                kept['kernels'][m[1]] = parse(tar.extractfile(member).read())
            for series, root in SERIES.items():
                if not name.startswith(root + '/'):
                    continue
                rest = name.removeprefix(root + '/')
                if rest == 'plan.json':
                    plan = parse(tar.extractfile(member).read())
                    raw_plan[series] = dict(plan, models={})
                    for item in [p for p in pending if p[0] == series]:
                        add(files, item, raw_plan[series], conditioning)
                    pending = [p for p in pending if p[0] != series]
                elif m := re.fullmatch(r'([^/]+)/eligible\.json', rest):
                    kept['eligible'][series][m[1]] = parse(tar.extractfile(member).read())
                elif m := WORKER.fullmatch(rest):
                    item = series, (m['block'], m['phase'], m['path']), m['file'], tar.extractfile(member).read()
                    if series in raw_plan:
                        add(files, item, raw_plan[series], conditioning)
                    else:
                        pending.append(item)
    need(not pending and set(raw_plan) == set(files), 'plan missing')
    kept['plans'], kept['files'] = raw_plan, files
    return kept


def add(files, item, plan, conditioning):
    series, key, kind, raw = item
    slot = files[series][key]
    if kind == 'out/worker.json':
        try:
            slot['worker'] = Worker(raw, plan, conditioning)
        except Refused as error:
            raise Refused(f"{series} {'/'.join(key)}: {error}") from None
    elif kind == 'request.json':
        request = parse(raw)
        slot['request'] = dict(request, digest=sha(raw), approved=request['approved'] and same(request['approved']))
    else:
        slot['seal'] = parse(raw)


def classify(series, kept):
    """One row per planned case, in plan order."""
    plan, files, eligible = kept['plans'][series], kept['files'][series], kept['eligible'][series]
    jobs = [j for j in plan['paths'] if not j['unavailable']]
    blocks = defaultdict(list)
    for j in jobs:
        blocks[f"{j['robot']}-{j['operation']}"].append(j)
    abandoned = sorted('/'.join(k) for k in files if k[2].startswith('.'))
    wanted, rows, launches, oracles = set(), [], Counter(), {}
    def take(block, phase, job, batches, before):
        key = block, phase, path_name(job)
        where = f"{series} {'/'.join(key)}"
        need(key in files, f'{where}: worker missing')
        slot = files[key]
        need({'worker', 'request', 'seal'} <= set(slot), f'{where}: interrupted, no sealed record')
        w, request = slot['worker'], slot['request']
        need(slot['seal'] == dict(record=w.digest, request=request['digest']), f'{where}: seal does not match')
        need(w.job == job == request['job'] and w.requested == batches == request['batches'], f'{where}: ran another job')
        need(w.purpose == request['phase'] == ('measurement' if before else 'correctness'), f'{where}: wrong phase')
        need(request['approved'] == (before.canonical if before else None), f'{where}: approved against another preflight')
        need(w.oracle and w.oracle == oracles.setdefault((job['robot'], 'forward_dynamics' if job['operation'] == 'aba' else job['operation']), w.oracle),
             f'{where}: reference answers changed')
        wanted.add(key)
        return w
    for block, members in blocks.items():
        for job in members:
            name = path_name(job)
            before = take(block, 'preflight', job, job['batches'], None)
            allowed = [n for n in job['batches'] if before.cells[n]['status'] == 'validated']
            need(eligible[block][name] == allowed, f'{series} {block}/{name}: eligible batches changed')
            repeats = [take(block, f'repeat-{r}', job, allowed, before) for r in range(3)] if allowed else []
            for r in range(len(repeats)):
                launches[f'{block} repeat-{r} {name} {allowed}'] += 1
            for n in job['batches']:
                rows.append(classify_case(series, job, n, before.cells[n], [w.cells[n] for w in repeats if n in w.cells], before))
    extra = {'/'.join(k) for k in files if k not in wanted} - set(abandoned)
    need(not extra, f'{series}: records outside the plan: {sorted(extra)[:3]}')
    logged = Counter(line.strip() for _, text in sorted(kept['logs'][series]) for line in text.splitlines() if ' repeat-' in line)
    retried = sum((logged - launches).values())
    need(not launches - logged and retried == len([a for a in abandoned if '/repeat-' in a]), f'{series}: dispatch log and records disagree')
    return rows, abandoned


def classify_case(series, job, batch, before, repeats, worker):
    m, cells = before['metadata'], [before, *repeats]
    where = f"{series} {job['robot']} {job['operation']} {batch} {table_name(job)}"
    row = dict(series=series, robot=job['robot'], operation=job['operation'], batch=batch, path=table_name(job), job=job,
               fixture=worker.fixture, oracle=worker.oracle, dtype=m.get('dtype'), metadata=m, excluded=before.get('excluded'),
               reason=before['reason'], medians=None, spread=None, median_us=None)
    done = [c for c in cells if 'found' in c]
    checks = [(stage, v) for c in done for stage, v in c['found'].items()]
    failed = any(c['failed'] for c in done)
    tiers = {v['grade'] for _, v in checks}
    row['tier'] = 'rejected' if failed else 'fp32' if 'fp32' in tiers else 'strict' if tiers else before['status']
    row['strict_preflight'] = bool(done) and before.get('failed') == [] and all(v['grade'] == 'strict' for v in before['found'].values())
    row['misses'] = before['found']['before']['misses'] if 'found' in before else 0
    pairs = [v['repeat'] for _, v in checks if 'repeat' in v]
    row['reproducible'] = max(pairs, key=['bitwise', 'strict', 'fp32', 'rejected'].index, default='not_checked')
    oracle = [v['grade'] for s, v in checks if s not in PAIRED]
    row['oracle_tier'] = max(oracle, key=['strict', 'fp32', 'rejected'].index, default='not_checked')
    for k in ('peak_relative', 'normwise', 'conditioned'):
        values = [v['worst'][k] for _, v in checks if k in v['worst']]
        row[k] = max(values) if values and max(values) < math.inf else None
    if before['status'] != 'validated':
        need(not repeats, f'{where}: measured although not eligible')
        row['status'] = before['status']
        return row
    need(len(repeats) == 3, f'{where}: {len(repeats)} of 3 repeats')
    errors = [c for c in repeats if c['status'] == 'error']
    if errors:
        need(len(errors) == 3 and len({c['reason'] for c in errors}) == 1, f'{where}: failed in only some repeats')
        row.update(status='excluded', reason=errors[0]['reason'], tier='preflight_only')
        return row
    need(all(c['identity'] == before['identity'] for c in repeats), f'{where}: binary, model or launch settings differ from the preflight')
    if failed:
        row['status'] = 'excluded'
        return row
    need(len({tuple(c['samples']) for c in repeats}) == 3, f'{where}: two repeats hold the same samples')
    row['medians'] = [median(c['samples']) for c in repeats]
    middle = median(row['medians'])
    row['spread'] = (max(row['medians']) - min(row['medians'])) / middle
    row['status'] = 'noisy' if row['spread'] > .1 else 'accepted'
    row['median_us'] = middle if row['status'] == 'accepted' else None
    return row


# Published tables --------------------------------------------------------------------------------

def differs(text, value):
    """Compare one CSV field with a rebuilt value."""
    if value is None or value == '':
        return text != ''
    if isinstance(value, bool):
        return text != str(value)
    if isinstance(value, float):
        return text == '' or not math.isclose(float(text), value, rel_tol=1e-12, abs_tol=0)
    if isinstance(value, list):
        return text == '' or ast.literal_eval(text) != value
    return text != str(value)


def compare(name, folder, wanted, key):
    """Every rebuilt field equals the published one, and neither side has a row the other lacks."""
    with (folder / name).open(newline='') as stream:
        published = list(csv.DictReader(stream))
    index, out = {}, []
    for row in published:
        k = tuple(row[c] for c in key)
        if k in index:
            out.append(f'{name}: {" ".join(k)} is listed twice')
        index[k] = row
    for row in wanted:
        k = tuple(str(row[c]) for c in key)
        if k not in index:
            out.append(f'{name}: {" ".join(k)} is missing')
            continue
        text = index.pop(k)
        out += [f'{name}: {" ".join(k)}: {c} is {text[c]!r}, the records give {v!r}' for c, v in row.items() if differs(text[c], v)]
    return out + [f'{name}: {" ".join(k)} has no record' for k in index]


def case_table(rows):
    for r in rows:
        job, m = r['job'], r['metadata']
        yield {**{k: r[k] for k in ('robot', 'operation', 'batch', 'path', 'status', 'reproducible', 'oracle_tier', 'tier',
                                    'strict_preflight', 'normwise', 'peak_relative', 'conditioned', 'spread', 'median_us', 'dtype')},
               'algorithm': job['algorithm'], 'boundary': job['boundary'], 'cpu_threads': m.get('active_cpu_threads'),
               'cuda_threads': m.get('threads_requested'), 'workspace': m.get('workspace_slots'), 'bad_entries': r['misses'],
               'excluded_samples': r['excluded'], 'repeat_medians_us': r['medians']}


def pair_table(rows):
    """Every published ratio. It exists only when all the cases it needs are stable."""
    shapes = defaultdict(dict)
    for r in rows:
        shapes[r['robot'], r['operation'], r['batch']][r['path']] = r
    both = ['cusadi2_jax', 'cusadi2_pin']
    for (robot, op, batch), g in sorted(shapes.items()):
        todo = [('interface', 'grid_cuda', 'grid_jax')]
        for other in sorted(set(g) - {'grid_cuda', 'grid_jax'}):
            todo.append(('pairwise', 'grid_cuda', other))
            if 'gpu' in g[other]['job']['boundary']:
                todo.append(('pairwise', 'grid_jax', other))
        if set(both) <= set(g):
            todo += [('both_frontends', 'grid_cuda', other) for other in both]
        todo += [('implementation', a, b) for a, b in (('casadi_vm', 'casadi_c'), ('mujoco_warp', 'mujoco_warp_graph')) if a in g and b in g]
        for t in ('1t', '8t'):
            plain = f'pinocchio_composed/{t}' if f'pinocchio_composed/{t}' in g else f'pinocchio_plain/{t}'
            if plain in g and f'pinocchio/{t}' in g:
                todo.append(('implementation', plain, f'pinocchio/{t}'))
        for cohort, a, b in todo:
            x, y = g[a], g[b]
            need((x['fixture'], x['oracle']) == (y['fixture'], y['oracle']), f'{robot} {op} {batch}: {a} and {b} had different inputs')
            used = [g[p] for p in (['grid_cuda', *both] if cohort == 'both_frontends' else [a, b])]
            stable = all(r['status'] == 'accepted' for r in used)
            yield dict(robot=robot, operation=op, batch=batch, cohort=cohort, base=a, other=b,
                       eligible=all(r['status'] in ('accepted', 'noisy', 'excluded') for r in used),
                       exclusion='|'.join(f"{r['path']}={r['status']}" for r in used if r['status'] != 'accepted'),
                       base_us=x['median_us'] if stable else None, other_us=y['median_us'] if stable else None,
                       other_over_base=y['median_us'] / x['median_us'] if stable else None,
                       base_tier=x['tier'], other_tier=y['tier'], base_type=x['dtype'], other_type=y['dtype'],
                       base_boundary=x['job']['boundary'], other_boundary=y['job']['boundary'],
                       base_algorithm=x['job']['algorithm'], other_algorithm=y['job']['algorithm'],
                       base_reproducible=x['reproducible'], other_reproducible=y['reproducible'])


def operation_table(pairs):
    groups = defaultdict(list)
    for p in pairs:
        span = '16–128' if p['batch'] <= 128 else str(p['batch'])
        groups[p['robot'], p['operation'], span, p['cohort'], p['base'], p['other']].append(p)
    for (robot, op, span, cohort, base, other), ps in groups.items():
        kept = [p for p in ps if p['other_over_base'] is not None]
        ratios = [p['other_over_base'] for p in kept]
        yield dict(robot=robot, operation=op, batch_range=span, cohort=cohort, base=base, other=other, planned=len(ps),
                   eligible=sum(p['eligible'] for p in ps), paired=len(kept), batches='|'.join(str(p['batch']) for p in kept),
                   strict_both=sum(p['base_tier'] == p['other_tier'] == 'strict' for p in kept),
                   fp32_on_either=sum('fp32' in (p['base_tier'], p['other_tier']) for p in kept),
                   median_base_us=median(p['base_us'] for p in kept) if kept else None,
                   median_other_us=median(p['other_us'] for p in kept) if kept else None,
                   median_other_over_base=median(ratios) if kept else None,
                   base_shorter=sum(r > 1 for r in ratios) if kept else None, other_shorter=sum(r < 1 for r in ratios) if kept else None)


def all_cases_table(rows):
    for r in rows:
        known = r['status'] != 'excluded'
        yield dict(series=r['series'], robot=r['robot'], operation=r['operation'], batch=r['batch'],
                   path=r['path'], dtype=r['dtype'], status=r['status'],
                   comparison_us=r['median_us'], diagnostic_us=median(r['medians']) if r['medians'] else None,
                   spread_percent=r['spread'] * 100 if r['spread'] is not None else None,
                   reproducible=r['reproducible'] if known else 'no measured answer', accuracy=r['tier'] if known else 'preflight only',
                   failure='' if known else r['reason'], **{f'r{i+1}_us': v for i, v in enumerate(r['medians'] or [None] * 3)})


def coverage_table(rows):
    """Shapes that offer each kind of comparison: those with qualified cases, then those with stable ones."""
    shapes = defaultdict(dict)
    for r in rows:
        shapes[r['robot'], r['operation'], r['batch']][r['path']] = r
    plans = {'cusadi2_jax', 'cusadi2_pin'}
    for span, wanted in (('16–128', lambda n: n <= 128), ('256', lambda n: n == 256), ('1024', lambda n: n == 1024), ('all', lambda n: True)):
        groups = [g for (_, _, n), g in shapes.items() if wanted(n)]
        out = dict(batch_range=span, planned_shapes=len(groups))
        for prefix, allowed in (('eligible', ('accepted', 'noisy', 'excluded')), ('stable', ('accepted',))):
            kept = [{p: r for p, r in g.items() if r['status'] in allowed} for g in groups]
            kept = [g for g in kept if 'grid_cuda' in g]
            peers = [{p: r for p, r in g.items() if not p.startswith('grid_') and r['dtype'] == 'float32'} for g in kept]
            out.update({f'{prefix}_native': len(kept), f'{prefix}_both_grid': sum('grid_jax' in g for g in kept),
                        f'{prefix}_fp32_peer': sum(bool(g) for g in peers),
                        f'{prefix}_fp32_gpu_peer': sum(any('gpu' in r['job']['boundary'] for r in g.values()) for g in peers),
                        f'{prefix}_native_fp32_peer': sum(bool(plans & set(g)) for g in peers),
                        f'{prefix}_both_frontends': sum(plans <= set(g) for g in peers)})
        yield out


def matched_table(rows, kernels):
    """Native GRiD beside both cuSADi2 plans: stable calls and kernel time from the separate profiler run."""
    calls = {(r['robot'], r['operation'], r['batch'], r['path']): r for r in rows}
    paths, traced = ('grid_cuda', 'grid_jax', 'cusadi2_jax', 'cusadi2_pin'), {}
    for record in kernels.values():
        robot, op = record['spec']['block'].split('-', 1)
        for c in record['results']:
            core = [k for k in c['signature'] if k['role'] == 'core']
            key = robot, op, c['batch'], record['spec']['backend']
            need(len(core) == 1 and len(c['replays']) == 10 and key not in traced, f'trace {key} is incomplete or repeated')
            traced[key] = median(x['active_ns'] for x in c['replays']) / 1000, core[0]['block'][0]
    for shape in sorted({k[:3] for k in traced}):
        out = dict(zip(('robot', 'operation', 'batch'), shape))
        for p in paths:
            need((*shape, p) in traced, f'trace {shape} {p} is missing')
            active, width = traced[(*shape, p)]
            r = calls[(*shape, p)]
            out.update({f'{p}_active_us': active, f'{p}_threads': width, f'{p}_call_us': r['median_us'], f'{p}_status': r['status']})
        for kind in ('active_us', 'call_us'):
            a, b, c = (out[f'{p}_{kind}'] for p in ('grid_cuda', 'cusadi2_jax', 'cusadi2_pin'))
            out[f'grid_shorter_than_both_{kind}'] = 'unpaired' if None in (a, b, c) else 'yes' if a < min(b, c) else 'no'
        yield out


def verify(stream, tables, conditioning, expected):
    """Return the rows, the summary and every difference from the published tables."""
    kept = read_stream(stream, conditioning)
    rows, out, abandoned = {}, [], {}
    for series in kept['plans']:
        rows[series], abandoned[series] = classify(series, kept)
        folder = tables / series
        out += compare('cases.csv', folder, case_table(rows[series]), ('robot', 'operation', 'batch', 'path'))
        pairs = list(pair_table(rows[series]))
        out += compare('pairs.csv', folder, pairs, ('robot', 'operation', 'batch', 'cohort', 'base', 'other'))
        out += compare('by_operation.csv', folder, operation_table(pairs), ('robot', 'operation', 'batch_range', 'cohort', 'base', 'other'))
        out += compare('coverage.csv', folder, coverage_table(rows[series]), ('batch_range',))
    both = [r for s in rows.values() for r in s]
    out += compare('all-cases.csv', tables, all_cases_table(both), ('series', 'robot', 'operation', 'batch', 'path'))
    if kept['kernels']:
        out += compare('matched.csv', tables, matched_table(rows['main'], kept['kernels']), ('robot', 'operation', 'batch'))
    summary = {s: dict(rows=len(r), **{k: sum(x['status'] == k for x in r) for k in ('accepted', 'noisy', 'coverage_excluded', 'rejected', 'excluded')})
               for s, r in rows.items()}
    out += [f'{s}: counts are {summary.get(s)}, the lock expects {want}' for s, want in expected.items() if summary.get(s) != want]
    return rows, dict(series=summary, traces=len(kept['kernels']), abandoned=abandoned), out


def check_inputs(lock, folders):
    for name, files in lock['files'].items():
        for file, digest in files.items():
            path = folders[name] / file
            need(path.is_file(), f'{path} is missing')
            actual = hashlib.sha256()
            with path.open('rb') as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                    actual.update(chunk)
            need(actual.hexdigest() == digest, f'{path} differs from archive.lock.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('campaign', type=Path, help='timed-dec21 folder: observations.tar.zst and the published tables')
    parser.add_argument('packet', type=Path, help='fair-dec20 folder: the qualification packet')
    parser.add_argument('--lock', type=Path, default=HERE / 'archive.lock.json')
    args = parser.parse_args()
    lock = json.loads(args.lock.read_text())
    check_inputs(lock, dict(campaign=args.campaign, packet=args.packet))
    conditioning = parse((args.packet / 'verifier/conditioning.json').read_bytes())
    with subprocess.Popen(['zstd', '-dcq', str(args.campaign / 'observations.tar.zst')], stdout=subprocess.PIPE) as unpack:
        _, summary, differences = verify(unpack.stdout, args.campaign, conditioning, lock['expected'])
        unpack.stdout.read()
    need(unpack.returncode == 0, 'the archive did not decompress')
    print(json.dumps(summary, indent=2))
    for line in differences[:50]:
        print('DIFFERENT', line)
    if differences:
        raise Refused(f'{len(differences)} differences from the published tables')
    print('The published tables follow from the raw records.')


if __name__ == '__main__':
    try:
        main()
    except (Refused, OSError, KeyError, TypeError, ValueError, zlib.error, tarfile.TarError) as error:
        sys.exit(f'REFUSED: {type(error).__name__}: {error}' if not isinstance(error, Refused) else f'REFUSED: {error}')
