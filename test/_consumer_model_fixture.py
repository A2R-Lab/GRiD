"""Minimal real descriptor emission for CPU-only mocked consumer builds."""
import json


def generate_metadata_header(urdf, options, out):
    from grid_rbd import describe_model
    from grid_codegen.model_metadata_cpp import emit_model_metadata
    descriptor = describe_model(urdf, floating_base=options.get('floating_base', False),
                                runtime_transform=options.get('runtime_transform', False))
    out.write_text(emit_model_metadata(descriptor))
    (out.parent/'model_descriptor.json').write_text(json.dumps(descriptor))


class FakeToolchain:
    """A resolved consumer toolchain for CPU tests: no host compiler is probed. Like the real
    one it carries the caller's extra flags into every compile command."""
    identity = {"host": "fake-host", "family": "fake"}
    prepend = []

    def __init__(self, extra_flags=(), link_flags=()):
        self.extra = [str(flag) for flag in extra_flags]

    def compile_flags(self):
        return list(self.extra)

    def environment(self):
        return None

    def link_command(self, nvcc, out, objects):
        return [nvcc, "--shared", "-o", str(out), *objects]


def compile_command(gen, arch, incs, defs, toolchain):
    """A stand-in shaped like `_artifacts._compile_command`: the shared kernel flags and the
    devices (both can come from the environment), the staging directory, the consumer's
    include directories and defines, then the toolchain's flags, so that each of them reaches
    the content key as it does with nvcc."""
    from grid_rbd._cache import effective_cuda_archs
    from grid_rbd._compile import _nvcc_default_flags
    devices = [f"-gencode=arch=compute_{a},code=sm_{a}" for a in effective_cuda_archs(arch) or [arch]]
    return ["fake-nvcc", *_nvcc_default_flags(), *devices, f"-I{gen}", *(f"-I{d}" for d in incs), *(f"-D{d}" for d in defs), *toolchain.compile_flags()]
