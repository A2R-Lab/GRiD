"""Run from outside the source checkout to validate an installed release artifact.

CPU by default. --gpu additionally registers a tiny robot and checks the three
backends; --reload requires its existing cache and forbids recompilation.
Use --package-root only for overlaying an unpacked wheel on an existing framework
environment; every GRiD/peer import is asserted to come from that wheel.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

URDF = '''<robot name="package_probe"><link name="base"/>
<link name="arm"><inertial><origin xyz="0.3 0 0"/><mass value="1"/>
<inertia ixx="0.1" iyy="0.2" izz="0.2" ixy="0" ixz="0" iyz="0"/></inertial></link>
<joint name="hinge" type="revolute"><parent link="base"/><child link="arm"/>
<axis xyz="0 1 0"/><limit lower="-3" upper="3" effort="10" velocity="10"/></joint></robot>'''


def check_identification(work, reload):
    """Check the optional API, then restore its initializer in a fresh process.

    The ordinary --gpu / --gpu --reload release pair drives this check too.
    Saved expected values come from the bundled double-precision oracle, not
    from another backend using the same generated kernel.
    """
    import numpy as np
    import grid_rbd
    import grid_codegen
    import URDFParser
    import RBDReference
    import jax
    import jax.numpy as jnp
    import torch

    work = work / 'identification'
    work.mkdir(parents=True, exist_ok=True)
    source = work / 'probe.urdf'
    cache = work / 'cache'
    name = 'installed_armature_identification'
    if reload:
        assert not source.exists(), 'Prepared identification must not have its source'

        def forbidden(*a, **k):
            raise AssertionError('Prepared identification attempted parsing or compilation')

        import grid_rbd._compile as compiler
        compiler.find_nvcc = compiler.compile_so = compiler.compile_sources = forbidden
        grid_rbd.compile_sources = grid_rbd.generate_sources = grid_rbd.warm_robot = forbidden
        grid_codegen.GRiDCodeGenerator.gen_all_code = forbidden
        URDFParser.URDFParser.parse = forbidden
        h = grid_rbd.get_robot(name, cache_dir=cache)
    else:
        source.write_text(URDF)
        ref = RBDReference.RBDReference(URDFParser.URDFParser().parse(str(source)))
        ref.set_armature([.4])
        q = np.asarray([[.2], [.7]], np.float32)
        v = np.asarray([[.1], [-.2]], np.float32)
        u = np.asarray([[.3], [-.1]], np.float32)
        expected = np.stack([
            ref.forward_dynamics_armature_gradient(qr.astype(float), vr.astype(float), ur.astype(float))
            for qr, vr, ur in zip(q, v, u)])
        np.savez(work / 'expected.npz', q=q, v=v, u=u, expected=expected)
        h = grid_rbd.register_robot(
            name, str(source), cache_dir=cache, runtime_armature=True, armature=[.4],
            algorithm_list=['forward_dynamics_armature_gradient'],
            enable_mujoco_kernels=False, max_batch_size=2)
    handles = [h]
    try:
        np.testing.assert_array_equal(h.armature, np.asarray([.4], np.float32))
        with np.load(work / 'expected.npz') as data:
            q, v, u, expected = [data[k] for k in ('q', 'v', 'u', 'expected')]
        results = [h.forward_dynamics_armature_gradient(q, v, u)]
        for backend in ('jax', 'torch'):
            handle = grid_rbd.get_robot(name, backend=backend, cache_dir=cache)
            handles.append(handle)
            np.testing.assert_array_equal(handle.armature, np.asarray([.4], np.float32))
            if backend == 'jax':
                results.append(np.asarray(jax.jit(handle.forward_dynamics_armature_gradient)(
                    jnp.asarray(q), jnp.asarray(v), jnp.asarray(u))))
                grad = jax.grad(lambda a: handle.armature_regressor(a).sum())(jnp.asarray(u))
            else:
                tensors = [torch.as_tensor(a, device='cuda') for a in (q, v, u)]
                results.append(handle.forward_dynamics_armature_gradient(*tensors).cpu().numpy())
                acceleration = tensors[2].clone().requires_grad_(True)
                handle.armature_regressor(acceleration).sum().backward()
                grad = acceleration.grad.cpu().numpy()
            np.testing.assert_array_equal(np.asarray(grad), np.ones_like(u))
        for result in results:
            np.testing.assert_allclose(result, expected, rtol=2e-4, atol=2e-4)
        if not reload:
            # Live mutation must not overwrite immutable construction metadata.
            h.set_armature([.8])
            np.testing.assert_array_equal(h.armature, np.asarray([.8], np.float32))
            source.rename(work / 'source-hidden.urdf')
    finally:
        for handle in reversed(handles):
            handle.close()
    print('PASS installed identification, three backends, regressor autograd,',
          'source-free initializer reload' if reload else 'construction and mutation')


def check_memory_report(work):
    """The example of the memory report from an installed wheel: no checkout, no compiler, no GPU.

    What a user types is `python -m grid_rbd._memory go2 --max-batch-size 4096 --free-bytes N`. It runs in
    this process here, so that --package-root and -I hold for it too. The module is private and may change.
    """
    import contextlib
    import io
    import runpy
    import warnings

    def report(*args):
        printed, before = io.StringIO(), sys.argv
        sys.argv = ['grid_rbd._memory', *args]
        try:
            with contextlib.redirect_stdout(printed), warnings.catch_warnings():
                warnings.simplefilter('ignore')
                runpy.run_module('grid_rbd._memory', run_name='__main__')
        except SystemExit as done:
            assert not done.code, done.code
        finally:
            sys.argv = before
        return printed.getvalue()

    request = ('go2', '--max-batch-size', '4096')
    found = json.loads(report(*request, '--json'))
    needed = found['totals']['device']['bytes']
    # Independent of the report: q, qd and u of 4,096 states alone need (19 + 18 + 18) x 4 bytes each.
    assert needed > 4096 * 55 * 4 and found['contexts'][0]['device']['tables']
    text = report(*request, '--free-bytes', str(needed))
    assert f'fit on the device with {needed:,} free bytes: ' in text
    assert f'{needed:,} bytes' in text and 'left out of the device totals' in text and 'kernel_thread_stacks (device):' in text
    small = json.loads(report(*request, '--free-bytes', '1000000', '--json'))
    assert small['fit']['device']['status'] == 'does_not_fit'
    probe = json.loads(report(str(work / 'probe.urdf'), '--max-batch-size', '2', '--json'))
    assert probe['model']['num_vel'] == 1
    print(f'PASS installed memory report: go2, 4,096 states, {needed:,} counted device bytes')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--package-root', type=Path)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--reload', action='store_true')
    args = parser.parse_args()
    if args.reload and not args.gpu:
        parser.error('--reload requires --gpu')
    if args.package_root:
        sys.path.insert(0, str(args.package_root.resolve()))
    import grid_codegen
    import grid_rbd
    import URDFParser
    import RBDReference
    from grid_codegen import resources
    from grid_codegen.helpers._lin_alg_helpers import _glass_commit
    from grid_rbd import _cache
    import numpy as np
    root = Path(grid_codegen.__file__).resolve().parent.parent
    assert resources.checkout_root() is None, 'This checks installed artifacts, not editable installs'
    for module in (grid_rbd, URDFParser, RBDReference):
        assert Path(module.__file__).resolve().is_relative_to(root), module.__file__
    if args.package_root:
        assert root == args.package_root.resolve()
    provenance = resources.bundled_provenance()
    assert provenance and _glass_commit() == provenance['peers']['GLASS']['commit']
    for name, expected in provenance['resources'].items():
        assert hashlib.sha256((resources.data_dir() / name).read_bytes()).hexdigest() == expected, name
    for name, expected in provenance['python_sources'].items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected, name
    assert _cache._glass_content_hash() and _cache._codegen_source_hash()
    assert (resources.collision_include_dir() / 'grid_collision_geometry.cuh').is_file()
    from grid_codegen.launch_config import load_launch_config
    assert load_launch_config('iiwa14', False)
    args.work.mkdir(parents=True, exist_ok=True)
    urdf = args.work / 'probe.urdf'
    urdf.write_text(URDF)
    robot = URDFParser.URDFParser().parse(str(urdf))
    descriptor = grid_rbd.describe_model(urdf)
    assert descriptor['nq'] == robot.get_num_pos() and descriptor['nv'] == robot.get_num_vel()
    # The acceleration derivative of inverse dynamics uses the mass matrix.
    algorithms = ['inverse_dynamics', 'inverse_dynamics_gradient', 'crba']
    if not args.reload:
        grid_codegen.GRiDCodeGenerator(robot).gen_all_code(
            algorithm_list=algorithms,
            output_path=str(args.work / 'grid.cuh'))
        check_memory_report(args.work)
    if args.gpu:
        import jax
        import jax.numpy as jnp
        import torch
        cache = args.work / 'cache'
        if args.reload:
            # Any cache miss is a failure, not an unnoticed warmup/compile.
            def forbidden(*a, **k):
                raise AssertionError('Reload attempted generation or compilation')
            grid_rbd.generate_sources = forbidden
            grid_rbd.compile_sources = forbidden
            grid_codegen.GRiDCodeGenerator.gen_all_code = forbidden
        options = dict(urdf_path=str(urdf), cache_dir=str(cache),
                       algorithm_list=algorithms,
                       enable_mujoco_kernels=False)
        q = np.array([[.2], [.7]], dtype=np.float32)
        qd = np.array([[.1], [-.2]], dtype=np.float32)
        qdd = np.array([[.3], [-.1]], dtype=np.float32)
        ref = RBDReference.RBDReference(robot)
        expected = np.stack([ref.inverse_dynamics(a, b, c)[0] for a,b,c in zip(q,qd,qdd)]).reshape(2,1)
        handles = {b: grid_rbd.register_robot('package_probe', backend=b, **options)
                   for b in ('numpy', 'jax', 'torch')}
        for handle in handles.values():
            assert handle.model_descriptor == descriptor
            handle.model_descriptor['model_name'] = 'mutated caller copy'
            assert handle.model_descriptor == descriptor
        value = handles['numpy'].inverse_dynamics(q, qd, qdd)
        np.testing.assert_allclose(value, expected, rtol=2e-5, atol=2e-6)
        jvalue = handles['jax'].inverse_dynamics(jnp.asarray(q), jnp.asarray(qd), jnp.asarray(qdd))
        targs = [torch.tensor(a, device='cuda', requires_grad=True) for a in (q, qd, qdd)]
        tvalue = handles['torch'].inverse_dynamics(*targs)
        np.testing.assert_allclose(np.asarray(jvalue), value, rtol=2e-5, atol=2e-6)
        np.testing.assert_allclose(tvalue.detach().cpu().numpy(), value, rtol=2e-5, atol=2e-6)
        jgrad = jax.grad(lambda x: handles['jax'].inverse_dynamics(x, jnp.asarray(qd), jnp.asarray(qdd)).sum())(jnp.asarray(q))
        tvalue.sum().backward()
        np.testing.assert_allclose(np.asarray(jgrad), targs[0].grad.cpu().numpy(), rtol=2e-5, atol=2e-6)
        # The probe sums joint torques, so its acceleration gradient is M(q)^T @ 1.
        mass_grad = np.stack([ref.crba(row.astype(float)).sum(axis=0) for row in q])
        np.testing.assert_allclose(targs[2].grad.cpu().numpy(), mass_grad, rtol=2e-5, atol=2e-6)
        step = 1e-5
        oracle_grad = np.stack([(ref.inverse_dynamics(a.astype(float)+step, b, c)[0]
                                - ref.inverse_dynamics(a.astype(float)-step, b, c)[0])/(2*step)
                               for a,b,c in zip(q,qd,qdd)]).reshape(2,1)
        np.testing.assert_allclose(np.asarray(jgrad), oracle_grad, rtol=2e-4, atol=2e-5)
        print('PASS installed NumPy/JAX/PyTorch values, autograd parity,', 'warm reload' if args.reload else 'registration')
        for handle in handles.values():
            handle.close()
        check_identification(args.work, args.reload)
    print(json.dumps({'result': 'PASS', 'version': grid_rbd.__version__, 'root': str(root),
                      'bundled_peers': provenance['peers'], 'resource_count': len(provenance['resources'])}, indent=2))


if __name__ == '__main__':
    main()
