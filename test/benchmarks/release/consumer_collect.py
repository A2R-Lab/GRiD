"""Bounded collector stage: first-slice native consumer contracts only."""
import json
import sys
from .consumer_contract import (
    BATCHES, ROBOTS, OPERATIONS, EXTRA_BATCHES, EXTRA_ROBOTS, EXTRA_OPERATIONS,
    POSE_HESSIAN, compatible, summarize_repeats,
)
from .protocol import write_json
from .cusadi_adapter import FRONTENDS

BACKENDS = ('grid_cuda', 'pinocchio_plain')


def plan(args):
    robots, backends = args.robots or list(ROBOTS), args.backends or list(BACKENDS)
    operations, batches = args.operations or list(OPERATIONS), args.batches or list(BATCHES)
    if (not set(robots) <= set(ROBOTS + EXTRA_ROBOTS)
            or not set(backends) <= set(BACKENDS + FRONTENDS)
            or not set(operations) <= set(OPERATIONS + EXTRA_OPERATIONS)):
        raise ValueError('unsupported consumer selection, operations are ' + '/'.join(OPERATIONS + EXTRA_OPERATIONS))
    if any(len(set(items)) != len(items) for items in (robots, backends, operations)):
        raise ValueError('duplicate consumer jobs would overwrite evidence')
    if POSE_HESSIAN in operations:
        if 'pinocchio_plain' in backends:
            raise ValueError('no analytical plain Pinocchio pose Hessian adapter')
        if 'g1' in robots or not set(batches) <= {16, 64, 256}:
            raise ValueError('pose Hessian pilot requires iiwa14 or go2 and batches 16, 64 or 256')
    if 'g1' in robots and 'inverse_dynamics' in operations:
        raise ValueError('g1 pilot covers only forward dynamics and pose')
    if not batches or not set(batches) <= set(BATCHES + EXTRA_BATCHES) or len(batches) != len(set(batches)):
        raise ValueError('consumer batches must be unique members of 1,4,16,64,256,1024,4096,16384')
    if args.prepare_only:
        raise ValueError('use --correctness-only for the consumer correctness smoke')
    if args.smoke or args.accuracy_policy != 'strict':
        raise ValueError('first consumer slice uses --correctness-only and the strict accuracy policy')
    repeats = 1 if args.correctness_only else args.repeats
    if min(repeats, args.iterations, args.warmups, args.cpu_threads, args.timeout) < 1 or args.warm_seconds < 0:
        raise ValueError('invalid consumer run counts')
    variants = [(b, t) for b in backends
                for t in (sorted({1, args.cpu_threads}) if b == 'pinocchio_plain' else [None])]
    # A registration reserves its maximum batch even for the smallest row.
    # Isolate the high-memory pilot on every backend, with identical fixtures.
    groups = [[b for b in batches if b < 16384], [b for b in batches if b == 16384]]
    # Preserve a balanced count while rotating which implementation runs first.
    return dict(schema=1, boundary_contract_version=1,
                purpose='correctness' if args.correctness_only else 'consumer-measurement',
                batches=batches, repeats=repeats,
                cpu_thread_policy='report 1 and ceiling separately; no tuning',
                jobs=[dict(robot=r, backend=b, operation=o, repeat=i, cpu_threads=t, batches=group)
                      for group in groups if group for r in robots
                      for o in operations for i in range(repeats)
                      for offset in [i % len(variants)]
                      for b, t in variants[offset:] + variants[:offset]])


def summarize(captures, *, repeats):
    groups = {}
    for capture in captures:
        for cell in capture.get('cells', []):
            metadata = cell.get('contract', {})
            key = (capture['robot'], capture['operation'], metadata.get('batch', cell.get('batch')), capture['backend'],
                   capture.get('cpu_threads', 1 if capture['backend'] == 'pinocchio_plain' else None))
            groups.setdefault(key, []).append((capture['repeat'], cell, capture.get('collector_sources')))
    output = []
    for key, values in sorted(groups.items()):
        ids = [i for i, _, _ in values]
        cells = [cell for _, cell, _ in sorted(values, key=lambda pair: pair[0])]
        sources = values[0][2]
        first = cells[0].get('contract', {})
        row = dict(zip(('robot', 'operation', 'batch', 'backend', 'cpu_threads'), key), contract=first,
                   collector_sources=sources, adapter=cells[0].get('adapter'), comparison_eligible=False)
        if row['backend'] == 'grid_cuda':
            slots = [(c.get('adapter') or {}).get('workspace_slots') for c in cells]
            row['workspace_by_repeat'] = [
                dict(repeat=i, slots=n, limited=(n < key[2]) if type(n) is int and n > 0 and key[2] else None)
                for i, n in zip(sorted(ids), slots)]
            if any(type(n) is not int or n <= 0 for n in slots):
                row['pooling_error'] = 'missing or invalid workspace slot count'
            elif len(set(slots)) != 1:
                row['pooling_error'] = 'workspace slot count changed across repeats'
            else:
                row['workspace_slots'] = slots[0]
                row['workspace_limited'] = row['workspace_by_repeat'][0]['limited']
        if ('pooling_error' not in row and sorted(ids) == list(range(repeats)) and all(c.get('comparison_eligible')
                and c.get('validation', {}).get('comparison_eligible')
                and c['validation'].get('validated_row_ids') == list(range(first.get('batch', 0)))
                and c['validation'].get('fixture_sha256') == first.get('fixture_sha256') for c in cells)
                and sources and all(s == sources for _, _, s in values)
                and row['adapter'] and all(c.get('adapter') == row['adapter'] for c in cells)
                and all(c['validation'].get('accuracy_policy') == cells[0]['validation'].get('accuracy_policy')
                        and c['validation'].get('accuracy_policy_version') == cells[0]['validation'].get('accuracy_policy_version')
                        for c in cells)
                and all(compatible(first, c.get('contract', {})) for c in cells)):
            row.update(comparison_eligible=True,
                       status='accuracy_warning' if any(c['validation']['status']=='accuracy_warning' for c in cells) else 'validated',
                       boundaries={b: summarize_repeats([c['samples_us'][b] for c in cells], expected_repeats=repeats)
                                   for b in ('gpu', 'host')})
            native = [c.get('native_layout') for c in cells]
            if all(n and n.get('comparison_eligible') and n['validation'].get('comparison_eligible')
                   and n['validation'].get('validated_row_ids') == list(range(first['batch']))
                   and n['validation'].get('fixture_sha256') == first['fixture_sha256']
                   and n['contract'] == native[0]['contract'] for n in native):
                row['native_layout'] = dict(contract=native[0]['contract'], comparison_eligible=True,
                    summary=summarize_repeats([n['samples_us'] for n in native], expected_repeats=repeats))
        if not row['comparison_eligible']:
            row.update(status='ineligible', repeat_status=[c.get('status') for c in cells],
                       repeat_reasons=[c.get('reason') for c in cells])
        output.append(row)
    ratios = []
    for row in output:
        if row['backend'] != 'grid_cuda' or not row['comparison_eligible']:
            continue
        peers = [p for p in output if p['backend'] in ('pinocchio_plain', *FRONTENDS)
                 and all(p[k] == row[k] for k in ('robot', 'operation', 'batch'))]
        for peer in peers:
            if (peer['comparison_eligible'] and row['collector_sources'] == peer['collector_sources']
                    and compatible(row['contract'], peer['contract'])):
                label = 'cpu_over_grid' if peer['backend'] == 'pinocchio_plain' else 'cusadi2_over_grid'
                ratios.append(dict(robot=row['robot'], operation=row['operation'], batch=row['batch'],
                                   backend=peer['backend'], cpu_threads=peer['cpu_threads'],
                                   workspace_slots=row['workspace_slots'], workspace_limited=row['workspace_limited'],
                                   boundary_contract='dense-contract only', **{label: {
                                       b: peer['boundaries'][b]['median_repeat_mean_us'] /
                                          row['boundaries'][b]['median_repeat_mean_us']
                                       for b in ('gpu', 'host')
                                       if row['boundaries'][b]['median_repeat_mean_us'] > 0}}))
    return dict(schema=1, headline_boundary=None,
                boundary_labels={'gpu': 'GPU dense contract', 'native_layout': 'GPU native layout (GRiD only)', 'host': 'host dense contract'},
                cells=output, ratios=ratios)


def _complete_validation_failure(job, batches, capture):
    """Only completed strict numerical rejections are ordinary failed cells."""
    if (not capture.get('worker_complete') or capture.get('setup_error')
            or not capture.get('collector_sources')
            or any(capture.get(k) != job.get(k) for k in ('robot', 'backend', 'operation', 'cpu_threads'))):
        return False
    cells = capture.get('cells', [])
    if [c.get('contract', {}).get('batch') for c in cells] != batches:
        return False
    rejected = False
    for cell in cells:
        c = cell['contract']
        if not cell.get('adapter') or c.get('operation') != job['operation'] or not c.get('fixture_sha256'):
            return False
        results = [cell.get('validation', {})]
        if 'native_layout' in cell:
            results.append(cell['native_layout'].get('validation', {}))
        for v in results:
            if (c['fixture_sha256'] != v.get('fixture_sha256')
                    or v.get('validated_row_ids') != list(range(c['batch']))
                    or v.get('accuracy_policy') != 'strict' or v.get('reason')
                    or v.get('status') not in ('validated', 'validation_failed')
                    or v.get('comparison_eligible') is not (v['status'] == 'validated')):
                return False
        if any(v['status'] == 'validation_failed' for v in results):
            if cell.get('status') != 'validation_failed' or cell.get('comparison_eligible') is not False:
                return False
            rejected = True
        elif cell.get('status') != 'validated':
            return False
    return rejected


def _worker_result(job, path, rc, expired, sources):
    """Map a failed worker back to its planned cells, even after a process abort."""
    try:
        capture = json.loads(path.read_text())
        if (not capture.get('worker_complete') or capture.get('setup_error')
                or capture.get('collector_sources') != sources
                or any(capture.get(k) != job[k] for k in ('robot', 'operation', 'backend', 'cpu_threads'))):
            raise ValueError(capture.get('setup_error') or 'incomplete or mismatched worker record')
        if expired:
            raise ValueError('worker timeout')
        if rc == 1 and _complete_validation_failure(job, job['batches'], capture):
            return capture, 'rejected'
        cells = capture['cells']
        if rc or [c['contract']['batch'] for c in cells] != job['batches'] or any(
                c.get('status') != 'validated' for c in cells):
            raise ValueError(next((c['reason'] for c in cells if c.get('reason')), 'incomplete worker result'))
        return capture, 'ok'
    except (OSError, ValueError, KeyError, AttributeError, TypeError) as error:
        reason = 'worker timeout' if expired else f'worker exit {rc}: {error}'
        # A partial worker cannot certify any of its rows. Keep its raw file.
        return dict(**job, cells=[dict(batch=b, status='error', comparison_eligible=False,
                    reason=f'{reason} (see {path.with_suffix(".log").name})') for b in job['batches']]), 'error'


def collect(args):
    from .collect import run_job, provenance
    payload = plan(args)
    if not args.execute:
        print(json.dumps(payload, indent=2)); return
    if args.output is None:
        raise ValueError('--execute requires a fresh --output directory')
    args.output.mkdir(parents=True, exist_ok=False)
    payload['provenance'] = provenance()
    write_json(args.output/'plan.json', payload)
    failed, rejected, captures = False, False, []
    for job in payload['jobs']:
        name = '{robot}-{operation}-{backend}-t{cpu_threads}-r{repeat}'.format(**job)
        if job['batches'] != payload['batches']:
            name += f"-cap{max(job['batches'])}"
        path = args.output/(name+'.json')
        command = [sys.executable, '-m', 'test.benchmarks.release.consumer_worker',
                   '--robot', job['robot'], '--backend', job['backend'], '--operation', job['operation'],
                   '--batches', *map(str, job['batches']), '--output', str(path),
                   '--warmups', str(args.warmups), '--iterations', str(args.iterations),
                   '--warm-seconds', str(args.warm_seconds), '--cpu-threads', str(job['cpu_threads'] or 1)]
        if args.correctness_only:
            command.append('--correctness-only')
        rc, expired = run_job(command, args.output/(name+'.log'), args.timeout)
        capture, result = _worker_result(job, path, rc, expired, payload['provenance']['collector_sources'])
        rejected |= result == 'rejected'
        failed |= result == 'error'
        capture['repeat'] = job['repeat']
        captures.append(capture)
        if expired:
            break  # respect the wall-time ceiling, including a hung compiler
    report = summarize(captures, repeats=payload['repeats'])
    report.update(purpose=payload['purpose'], validation_rejected=rejected, campaign_complete=not failed and len(captures)==len(payload['jobs']))
    if failed:
        report['ratios'] = []
    write_json(args.output/'consumer-report.json', report)
    if failed or rejected:
        raise SystemExit(1)
