"""Shared header inputs for the CUDA tests and benchmark generator.

Both callers build models through RBDReference's strict parser. Keep this
checkout-only dependency out of the installed wrapper cache.
"""
import hashlib
from pathlib import Path

from grid_codegen import resources
from grid_codegen.launch_config import _launch_configs_dir, resolve_launch_robot
from grid_codegen.helpers import _lin_alg_helpers as glass
from RBDReference.equivalents import reference_backend


def _digest(root, paths):
    digest = hashlib.sha256()
    for relative in sorted(paths):
        digest.update(str(relative).encode("utf-8") + b"\0")
        digest.update((root / relative).read_bytes() + b"\0")
    return digest.hexdigest()


def _python_sources(package):
    root = resources.package_dir(package)
    return _digest(root, (path.relative_to(root) for path in root.rglob("*.py") if path.is_file()))


def source_profile(path):
    """Profile and replay digest must describe the same bytes."""
    data = Path(path).read_bytes()
    return resolve_launch_robot(data), hashlib.sha256(data).hexdigest()


def launch_robot(path):
    return source_profile(path)[0]


def header_sources():
    """Hash the resolved sources, including uncommitted GLASS header changes."""
    configs = Path(_launch_configs_dir())
    return {
        "launch_tables": _digest(configs, (p.relative_to(configs) for p in configs.rglob("*.json"))),
        "codegen_hash": _python_sources("grid_codegen"),
        "parser_hash": _python_sources("URDFParser"),
        "adapter_hash": hashlib.sha256(Path(reference_backend.__file__).read_bytes()).hexdigest(),
        "glass_commit": glass._glass_commit(),
        "glass_hash": _digest(glass._glass_root(), glass._GLASS_BASE_FILES),
    }
