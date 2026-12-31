"""Optional cuSADi2 workers. Neither frontend is imported in GRiD's environment."""
import ctypes as C
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from .consumer_contract import build_identity, output_width, OPERATIONS, EXTRA_OPERATIONS
from .grid_adapter import build_locked
from .protocol import ROOT, digest

FRONTENDS = ('cusadi2_jax', 'cusadi2_pin')
SCRIPT = Path(__file__).with_name('cusadi_frontend.py')


def request(fixture, operation, backend, folder):
    pose = operation.startswith('end_effector_pose')
    if backend not in FRONTENDS or operation not in OPERATIONS + EXTRA_OPERATIONS:
        raise ValueError('unsupported cuSADi2 consumer')
    nq, nv = fixture.nq, fixture.nv
    spec = dict(backend=backend, operation=operation, floating=fixture.base == 'floating',
                urdf=str(fixture.urdf), target=fixture.target, nq=nq, nv=nv,
                width=nq if pose else nq+2*nv, output=output_width(operation, nv))
    if backend == 'cusadi2_jax':
        from .competitors import mujoco_model
        _, body, qi, vi, xml = mujoco_model(fixture, folder)
        spec.update(xml=str(xml), body=int(body), qi=qi.tolist(), vi=vi.tolist())
    else:
        oracle = fixture.oracle
        if (oracle.model.nq, oracle.model.nv) != (nq, nv):
            raise ValueError('unsupported Pinocchio dimensions')
        for q, v in zip(fixture.q, fixture.v):
            if (not np.allclose(oracle._to_pin_q(q.astype(float)), q, rtol=0, atol=1e-6)
                    or not np.array_equal(oracle._expand_project_v_to_pin(v.astype(float)), v)):
                raise ValueError('unsupported Pinocchio joint mapping')
    return spec


def prepare(fixture, operation, backend, folder):
    spec = request(fixture, operation, backend, folder)
    (folder/'request.json').write_text(json.dumps(spec))
    env = dict(os.environ, JAX_PLATFORMS='cpu', PYTHONDONTWRITEBYTECODE='1')
    env.pop('PYTHONPATH', None)
    python = os.environ['CUSADI2_PYTHON']
    frontend = os.environ['PIN_CASADI_PYTHON'] if backend == 'cusadi2_pin' else python
    for exe, mode in ((frontend, 'export'), (python, 'lower')):
        subprocess.run([exe, '-B', str(SCRIPT), mode, str(folder)], check=True, env=env)
    return spec


def compile_bridge(folder, include):
    from .consumer_adapter import cuda_root, host_compiler, dependencies
    from grid_rbd._cache import _untracked_compiler_environment
    if _untracked_compiler_environment() or any(os.environ.get(k) for k in ('NVCC_PREPEND_FLAGS', 'NVCC_APPEND_FLAGS')):
        raise ValueError('use a clean compiler environment for cuSADi2 measurements')
    from grid_rbd._cache import detect_cuda_arch
    arch = detect_cuda_arch()
    if not arch:
        raise RuntimeError('unknown compute capability')
    nvcc, host = cuda_root()/'bin/nvcc', Path(host_compiler())
    source, kernel = Path(__file__).with_name('cusadi_bridge.cu'), folder/'kernel.cu'
    flags = ['-std=c++17', '-O3', f'-arch=sm_{arch}', '-ccbin', str(host),
             '-DCUSADI2_SCALAR=float', f'-I{include}', '-Xcompiler', '-fPIC']
    versions = [subprocess.check_output([exe, '--version'], text=True) for exe in (nvcc, host)]
    paths = {nvcc, host}
    for unit in (source, kernel):
        paths.update(dependencies(nvcc, unit, flags))
    # The generated translation unit lives in a fresh job directory each run.
    paths.discard(kernel)
    key = build_identity(paths, flags, [*versions, digest(kernel)])
    lib = build_locked(ROOT/'test/benchmarks/results/release-build-cache'/f'cusadi2-{key}.so',
                       lambda out: [nvcc, *flags, source, kernel, '-shared', '-o', out])
    return lib, key, dict(bridge_compiler=str(nvcc), bridge_flags=[*flags, '-shared'],
                          bridge_toolchains=versions)


class CuSADiProgram:
    """One plan per worker, reused at every requested batch."""
    def __init__(self, fixture, operation, backend):
        self.temp = tempfile.TemporaryDirectory()
        folder = Path(self.temp.name)
        self.spec = prepare(fixture, operation, backend, folder)
        info = json.loads((folder/'lower.json').read_text())
        self.path = folder/'dense.plan'
        lib, key, build = compile_bridge(folder, info.pop('include'))
        self.library = C.CDLL(str(lib))
        self.metadata = dict(**build, **info, **json.loads((folder/'frontend.json').read_text()),
                             backend=backend, driver_key=key, driver_sha256=digest(lib),
                             plan_sha256=digest(self.path), mode='level', dense_conversion='in plan')
        self.library.cusadi_create.argtypes = [C.c_char_p, C.c_int, C.c_int, C.c_int]
        self.library.cusadi_create.restype = C.c_void_p
        self.library.cusadi_close.argtypes = [C.c_void_p]
        self.library.cusadi_close.restype = None

    def create(self, batch):
        return self.library.cusadi_create(bytes(self.path), batch, self.spec['width'], self.spec['output'])

    def close(self):
        self.temp.cleanup()
