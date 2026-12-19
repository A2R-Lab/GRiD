"""Keep the source-selected host profile when a CUDA fixture passes a robot around."""
from grid_codegen import GRiDCodeGenerator
from RBDReference.equivalents.reference_backend import build_project_adapter
from URDFParser import URDFParser

from test.cuda_equivalents.header_sources import source_profile


def project_from_source(spec, resolved, base_mode):
    """Parse through the reference adapter and retain the exact fixture's profile."""
    model = build_project_adapter(spec, resolved, base_mode=base_mode)
    model.robot._test_source = source_profile(resolved.urdf_path)
    return model


def parse_from_source(path, *, floating_base=False):
    """For tests using the ordinary parser instead of the strict adapter."""
    robot = URDFParser().parse(str(path), floating_base=floating_base)
    robot._test_source = source_profile(path)
    return robot


def generator_for(robot, *args, **kwargs):
    """Unannotated callers of shared builders get ordinary generator defaults."""
    profile, _ = getattr(robot, "_test_source", (None, None))
    return GRiDCodeGenerator(robot, *args, LAUNCH_CONFIG_ROBOT=profile, **kwargs)
