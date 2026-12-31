import copy
from types import SimpleNamespace
import numpy as np
import pytest
from test.benchmarks.release.consumer_contract import contract
from test.benchmarks.release.consumer_worker import run_cell
from test.benchmarks.release.consumer_collect import plan, summarize


class Adapter:
    metadata = {'test_double': True, 'workspace_slots': 4}
    def __init__(self, fault=None):
        self.fault, self.measurements = fault, []
    def once(self, boundary):
        return np.zeros((4, 3), np.float32)
    def measure(self, boundary, *args):
        self.measurements.append(boundary)
        result = self.once(boundary)
        if self.fault == boundary:
            result[3, 1] = 1
        return [10., 12.], result


@pytest.mark.parametrize('fault', [None, 'host', 'gpu'])
def test_worker_checks_actual_last_timed_outputs(fault):
    adapter = Adapter(fault)
    meta = contract('inverse_dynamics', 4, 3, 3, 'a'*64)
    result = run_cell(adapter, meta, np.zeros((4,3)), correctness_only=False,
                      warmups=1, iterations=2, warm_seconds=0)
    assert result['comparison_eligible'] is (fault is None)
    assert adapter.measurements == ['host', 'gpu']


def test_preflight_failure_prevents_timing_and_smoke_never_times():
    meta = contract('inverse_dynamics', 4, 3, 3, 'a'*64)
    for correct, expected in ((True, np.zeros((4,3))), (False, np.ones((4,3)))):
        adapter = Adapter()
        result = run_cell(adapter, meta, expected, correctness_only=correct,
                          warmups=1, iterations=2, warm_seconds=0)
        assert not result['comparison_eligible'] and adapter.measurements == []


def test_plan_is_equal_repeats_and_bounded():
    args = SimpleNamespace(robots=None, backends=None, operations=None, batches=None,
                           repeats=3, iterations=2, warmups=1, warm_seconds=0,
                           cpu_threads=2, timeout=30, prepare_only=False,
                           correctness_only=False, smoke=False, accuracy_policy='strict')
    result = plan(args)
    assert result['batches'] == [1,4,16,64,256,1024]
    assert len(result['jobs']) == 54
    assert {j['cpu_threads'] for j in result['jobs'] if j['backend']=='pinocchio_plain'} == {1,2}
    args.robots = ['g1']
    with pytest.raises(ValueError): plan(args)


def test_report_rejects_missing_repeats_legacy_and_different_boundaries():
    meta = contract('inverse_dynamics', 4, 3, 3, 'a'*64)
    cell = run_cell(Adapter(), meta, np.zeros((4,3)), correctness_only=False,
                    warmups=1, iterations=2, warm_seconds=0)
    captures = [dict(robot='iiwa14', operation='inverse_dynamics', backend=backend,
                     repeat=i, collector_sources={'collector.py': 'a'*64}, cells=[copy.deepcopy(cell)])
                for backend in ('grid_cuda', 'pinocchio_plain') for i in range(3)]
    report = summarize(captures, repeats=3)
    assert len(report['ratios']) == 1
    assert not summarize(captures[:-1], repeats=3)['ratios']
    different = copy.deepcopy(captures)
    different[-1]['cells'][0]['contract']['completion'] = 'asynchronous enqueue'
    assert not summarize(different, repeats=3)['ratios']
    legacy = copy.deepcopy(captures)
    for capture in legacy:
        del capture['cells'][0]['contract']
    assert not summarize(legacy, repeats=3)['ratios']
    changed = copy.deepcopy(captures)
    changed[-1]['cells'][0]['adapter']['cpu_threads'] = 17
    assert not summarize(changed, repeats=3)['ratios']
    changed = copy.deepcopy(captures)
    changed[-1]['collector_sources'] = {'collector.py': 'b'*64}
    assert not summarize(changed, repeats=3)['ratios']
    captures[-1]['cells'][0]['validation']['status'] = 'accuracy_warning'
    assert summarize(captures, repeats=3)['cells'][-1]['status'] == 'accuracy_warning'


@pytest.mark.parametrize('fault', [None, 'native_gpu'])
def test_native_layout_is_separately_validated_and_never_relabels_dense(fault):
    adapter = Adapter(fault)
    adapter.supports_native = True
    adapter.native_contract = {'boundary':'gpu_native_layout','included':'compute and completion'}
    meta = contract('inverse_dynamics',4,3,3,'a'*64)
    result = run_cell(adapter,meta,np.zeros((4,3)),correctness_only=False,warmups=1,iterations=2,warm_seconds=0)
    assert result['comparison_eligible'] is (fault is None)
    assert result['native_layout']['comparison_eligible'] is (fault is None)
    assert result['native_layout']['contract'] != result['contract']
    assert adapter.measurements == ['host','gpu','native_gpu']


def test_pinocchio_thread_variants_are_not_combined():
    meta = contract('inverse_dynamics',4,3,3,'a'*64)
    cell = run_cell(Adapter(),meta,np.zeros((4,3)),correctness_only=False,warmups=1,iterations=2,warm_seconds=0)
    captures = [dict(robot='iiwa14',operation='inverse_dynamics',backend=b,cpu_threads=t,repeat=i,
                     collector_sources={'a':'a'*64},cells=[copy.deepcopy(cell)])
                for b,t in [('grid_cuda',None),('pinocchio_plain',1),('pinocchio_plain',4)] for i in range(3)]
    result = summarize(captures,repeats=3)
    assert result['headline_boundary'] is None
    assert {r['cpu_threads'] for r in result['ratios']} == {1,4}
    result = summarize(captures[:-1],repeats=3)
    assert [r['cpu_threads'] for r in result['ratios']] == [1]


def test_optional_frontends_are_isolated_and_large_batches_are_explicit():
    from test.benchmarks.release.consumer_contract import compatible
    args = SimpleNamespace(robots=['g1'], operations=['forward_dynamics'], batches=[256, 1024, 4096, 16384],
                           backends=['cusadi2_pin', 'cusadi2_jax', 'grid_cuda'], repeats=2,
                           iterations=2, warmups=1, warm_seconds=0, cpu_threads=2, timeout=30,
                           prepare_only=False, correctness_only=False, smoke=False, accuracy_policy='strict')
    p = plan(args)
    assert len(p['jobs']) == 12 and all(j['cpu_threads'] is None for j in p['jobs'])
    for backend in args.backends:
        for repeat in range(args.repeats):
            groups = [j['batches'] for j in p['jobs'] if j['backend'] == backend and j['repeat'] == repeat]
            assert groups == [[256, 1024, 4096], [16384]]
    for batch in args.batches:
        meta = contract('forward_dynamics', batch, 36, 35, 'b'*64)
        assert compatible(meta, meta)
    args.batches = [16385]
    with pytest.raises(ValueError):
        plan(args)


def test_frontends_never_select_a_winner_or_inherit_another_rows_validation():
    meta = contract('inverse_dynamics', 4, 3, 3, 'a'*64)
    cell = run_cell(Adapter(), meta, np.zeros((4, 3)), correctness_only=False,
                    warmups=1, iterations=2, warm_seconds=0)
    captures = [dict(robot='iiwa14', operation='inverse_dynamics', backend=b,
                     repeat=0, collector_sources={'a.py': 'b'*64}, cells=[copy.deepcopy(cell)])
                for b in ('grid_cuda', 'cusadi2_pin', 'cusadi2_jax')]
    assert {r['backend'] for r in summarize(captures, repeats=1)['ratios']} == {'cusadi2_pin', 'cusadi2_jax'}
    captures[1]['cells'][0]['validation']['comparison_eligible'] = False
    rows = summarize(captures, repeats=1)['ratios']
    assert len(rows) == 1 and rows[0]['backend'] == 'cusadi2_jax'
    assert rows[0]['cusadi2_over_grid'] == {'gpu': 1, 'host': 1}


def test_optional_driver_rejects_unpinned_or_modified_code(monkeypatch):
    from test.benchmarks.release import cusadi_frontend as front
    for tip, status in [('0'*40, ''), (front.PIN, ' M cusadi2/plan.py')]:
        monkeypatch.setattr(front.subprocess, 'check_output',
                            lambda cmd, **kw: tip if 'rev-parse' in cmd else status)
        with pytest.raises(RuntimeError, match='clean source'):
            front.check_source('.')


@pytest.mark.parametrize('backend', ['grid_cuda', 'pinocchio_plain', 'cusadi2_jax', 'cusadi2_pin'])
def test_complete_accuracy_failures_are_backend_independent(backend):
    from test.benchmarks.release.consumer_collect import _complete_validation_failure
    job = dict(backend=backend, robot='g1', operation='forward_dynamics')
    meta = contract(job['operation'], 4, 3, 3, 'a'*64)
    cell = run_cell(Adapter(), meta, np.ones((4, 3)), correctness_only=True,
                    warmups=1, iterations=2, warm_seconds=0)
    capture = dict(**job, collector_sources={'source': 'b'*64}, cells=[cell], worker_complete=True)
    assert _complete_validation_failure(job, [4], capture)
    assert not _complete_validation_failure(job, [4, 16], capture)
    for patch in (dict(worker_complete=False), dict(setup_error='failed'), dict(robot='go2'),
                  dict(cells=[dict(cell, status='error')]), dict(cells=[dict(cell, comparison_eligible=True)])):
        assert not _complete_validation_failure(job, [4], {**capture, **patch})
    for patch in (dict(validated_row_ids=[0]), dict(fixture_sha256='c'*64), dict(accuracy_policy='other')):
        altered = dict(cell, validation={**cell['validation'], **patch})
        assert not _complete_validation_failure(job, [4], dict(capture, cells=[altered]))
    assert not _complete_validation_failure(job, [4], dict(capture, cpu_threads=8))


def test_hessian_scope_and_rotating_frontend_order():
    args = SimpleNamespace(robots=['iiwa14', 'go2'], backends=['grid_cuda','cusadi2_jax','cusadi2_pin'],
        operations=['end_effector_pose_hessian'], batches=[16,64,256], repeats=3, iterations=2,
        warmups=1, warm_seconds=0, cpu_threads=2, timeout=30, prepare_only=False,
        correctness_only=False, smoke=False, accuracy_policy='strict')
    jobs = plan(args)['jobs']
    assert len(jobs) == 18
    assert [j['backend'] for j in jobs[:9:3]] == args.backends
    c = contract(args.operations[0], 64, 19, 18, 'a'*64)
    assert c['input']['width'] == 19 and c['output']['width'] == 6 * 18 * 18
    for field, bad in [('batches',[1024]), ('robots',['g1']), ('backends',['pinocchio_plain']),
                       ('backends',['grid_cuda','grid_cuda'])]:
        with pytest.raises(ValueError):
            plan(SimpleNamespace(**{**vars(args),field:bad}))


def test_pose_retraction_has_the_right_mixed_terms_and_quaternion_sign():
    from test.benchmarks.release.cusadi_frontend import retract_second_order
    # Exercise the expression with NumPy, without installing the optional frontend.
    def skew(x):
        a, b, c = x
        return np.array([[0,-c,b],[c,0,-a],[-b,a,0]])

    ca = SimpleNamespace(skew=skew, SX=SimpleNamespace(eye=np.eye), cross=np.cross,
                         dot=np.dot, vertcat=lambda *parts: np.concatenate([np.atleast_1d(x) for x in parts]))
    # Initial 90 degrees about z. Translate along local y and rotate about local x.
    s = np.sqrt(.5)
    q = np.array([1.,2.,3.,0.,0.,s,s,.8])
    d = np.array([0.,.2,0.,.4,0.,0.,.1])
    result = retract_second_order(ca,q,d,True)
    np.testing.assert_allclose(result, [.8,2.,3.04,.2*s,.2*s,.98*s,.98*s,.9], atol=1e-14)
    np.testing.assert_allclose(retract_second_order(ca,q[-1:],d[-1:],False), [.9])


@pytest.mark.parametrize('failure', ['accuracy', 'native', 'abort', 'setup', 'timeout'])
def test_collector_preserves_failed_rows_and_independent_peers(tmp_path, monkeypatch, failure):
    import json
    from test.benchmarks.release import collect as runner
    from test.benchmarks.release.consumer_collect import collect

    args = SimpleNamespace(robots=['g1'], operations=['forward_dynamics'], batches=[4],
                           backends=['grid_cuda', 'cusadi2_jax'], repeats=1, iterations=2,
                           warmups=1, warm_seconds=0, cpu_threads=1, timeout=30, prepare_only=False,
                           correctness_only=True, smoke=False, accuracy_policy='strict', execute=True,
                           output=tmp_path/'probe')
    sources = {'probe': 'a'*64}
    monkeypatch.setattr(runner, 'provenance', lambda: dict(collector_sources=sources))

    def run(cmd, log, timeout):
        backend = cmd[cmd.index('--backend')+1]
        first = backend == 'grid_cuda'
        if first and failure in ('abort', 'timeout'):
            return -6, failure == 'timeout'
        adapter = Adapter()
        if first and failure == 'native':
            adapter.once = lambda b: np.full((4, 3), int(b == 'native_gpu'), dtype=np.float32)
        adapter.supports_native = first
        adapter.native_contract = {'boundary': 'gpu_native_layout'}
        meta = contract('forward_dynamics', 4, 3, 3, 'b'*64)
        expected = np.ones((4, 3)) if first and failure == 'accuracy' else np.zeros((4, 3))
        cell = run_cell(adapter, meta, expected, correctness_only=True,
                        warmups=1, iterations=1, warm_seconds=0)
        capture = dict(backend=backend, robot='g1', operation='forward_dynamics',
                       cpu_threads=None, collector_sources=sources, cells=[cell], worker_complete=True)
        if first and failure == 'setup':
            capture.update(cells=[], setup_error='out of memory')
        log.with_suffix('.json').write_text(json.dumps(capture))
        return int(first), False

    monkeypatch.setattr(runner, 'run_job', run)
    with pytest.raises(SystemExit) as result:
        collect(args)
    assert result.value.code == 1
    report = json.loads((args.output/'consumer-report.json').read_text())
    assert report['ratios'] == []
    cells = {r['backend']: r for r in report['cells']}
    assert report['campaign_complete'] == report['validation_rejected'] == (failure in ('accuracy', 'native'))
    if failure != 'timeout':
        assert cells['cusadi2_jax']['repeat_status'] == ['validated']
    row = cells['grid_cuda']
    assert row['batch'] == 4 and not row['comparison_eligible']
    if failure in ('accuracy', 'native'):
        assert row['repeat_status'] == ['validation_failed']
    else:
        assert row['repeat_status'] == ['error']
        assert {'abort': 'exit -6', 'setup': 'out of memory', 'timeout': 'timeout'}[failure] in row['repeat_reasons'][0]


def test_workspace_slots_are_reported_and_must_match_across_repeats():
    meta = contract('inverse_dynamics', 4, 3, 3, 'a'*64)
    cell = run_cell(Adapter(), meta, np.zeros((4,3)), correctness_only=False,
                    warmups=1, iterations=2, warm_seconds=0)
    captures = [dict(robot='iiwa14', operation='inverse_dynamics', backend=backend,
                     repeat=i, collector_sources={'x': 'a'*64}, cells=[copy.deepcopy(cell)])
                for backend in ('grid_cuda', 'pinocchio_plain') for i in (1, 0)]
    for capture in captures[:2]:
        capture['cells'][0]['adapter']['workspace_slots'] = 3
    ratio, = summarize(captures, repeats=2)['ratios']
    assert ratio['workspace_slots'] == 3 and ratio['workspace_limited']
    for bad in (4, None, 0, True):
        captures[0]['cells'][0]['adapter']['workspace_slots'] = bad
        report = summarize(captures, repeats=2)
        row = report['cells'][0]
        assert [r['slots'] for r in row['workspace_by_repeat']] == [3, bad]
        assert 'workspace slot' in row['pooling_error']
        assert not row['comparison_eligible'] and not report['ratios']
