"""Test-side inputs for split receipts. Never import or execute the modules.

Generator/asset changes have separate replay gates. Track named imports within
test, tools and bindings here, including telemetry (receipt_cache_counts runs
inside the test process). Package initializers and pytest conftests execute too.
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from functools import lru_cache
from importlib.util import resolve_name
from pathlib import Path

CUDA = "test/cuda_equivalents"
WRAPPERS = "test/python_wrappers"
_NATIVE_SOURCE = re.compile(r"""["']([A-Za-z0-9_]+\.(?:cu|cuh))["']""")
# These probes load the extension just built by the test from the fingerprinted
# wrapper sources, not another Python source file from the checkout.
_GENERATED_PROBES = {
    f"{WRAPPERS}/test_consumer_artifact.py": "grid_abi_probe",
    f"{WRAPPERS}/consumer_artifact_migration.py": "grid_migration_probe",
}


@dataclass
class Inputs:
    paths: list[str]
    unresolved: list[str]

    def covered_by(self, fingerprint: dict) -> bool:
        """The plugin verified the old selection. Check it covers today's inputs."""
        included = set(fingerprint.get("included_paths") or [])
        excluded = set(fingerprint.get("excluded_paths") or [])
        if self.unresolved:
            return False
        for path in self.paths:
            ancestors = {path, *_parents(path)}
            if not ancestors.intersection(included):
                return False
            # The plugin excludes individual files. Refuse ambiguous directory
            # exclusions as well, in either direction, but allow sibling paths.
            if ancestors.intersection(excluded) or any(skip.startswith(path + "/") for skip in excluded):
                return False
        return True


def _parents(path: str):
    return (p.as_posix() for p in Path(path).parents if p != Path("."))


@lru_cache(maxsize=512)
def _references(path: str, source: bytes):
    """Cache parsing by content only. Recheck file existence on every walk."""
    names = set()
    unresolved = []
    package = path.rsplit("/", 1)[0].replace("/", ".")
    tree = ast.parse(source, filename=path)
    loaders = {name: name for name in ("__import__", "import_module", "spec_from_file_location",
                                       "run_module", "run_path")}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), package)
            names.add(base)
            names.update(f"{base}.{a.name}" for a in node.names if a.name != "*")
            if base in {"importlib", "importlib.util", "builtins", "runpy"}:
                for alias in node.names:
                    if alias.name in loaders and alias.asname:
                        loaders[alias.asname] = alias.name
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        loader = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
        loader = loaders.get(loader)
        if not loader:
            continue
        name = node.args[0].value if node.args and isinstance(node.args[0], ast.Constant) else None
        if loader == "spec_from_file_location" and name and name == _GENERATED_PROBES.get(path):
            continue
        if (loader in {"import_module", "run_module", "__import__"} and isinstance(name, str)
                and all(part.isidentifier() for part in name.split("."))):
            names.add(name)
            # __import__ may additionally load a fromlist of submodules.
            if loader != "__import__" or not (len(node.args) > 1 or node.keywords):
                continue
            if name == "URDFParser":  # Pinned peer, handled by the generator gate.
                continue
        unresolved.append(f"{path}:{node.lineno}")
    return names, unresolved


def _cuda_inputs(root: Path, mod: str):
    """Inputs not expressed by Python imports, including a nested pytest run."""
    if mod == "test_smem_poison":
        yield f"{CUDA}/test_cuda_executable_equivalence.py"
    if mod in {"test_cuda_executable_equivalence", "test_cuda_executable_equivalence_fp64"}:
        # EE Hessian oracle inputs can change with identical generated headers.
        yield from ("bindings/grid_rbd", "grid_codegen/model_descriptor.py",
                    "grid_codegen/model_origins.py", "grid_codegen/algorithms/_spherize.py",
                    "external/URDFParser")
        for extra in ("cuda_equivalence_runner.cu", "grid_runner_select.cuh"):
            if (root / CUDA / extra).is_file():
                yield f"{CUDA}/{extra}"
    if mod in {"test_cuda_base_force", "free_body_contract"}:
        yield f"{CUDA}/free_body_contract.urdf"
    runner = f"{CUDA}/{mod.removeprefix('test_')}_runner.cu"
    if (root / runner).is_file():
        yield runner


def _local_modules(root: Path, directory: str, names: set[str]):
    for name in names:
        stem = name.replace(".", "/")
        if name.partition(".")[0] in {"test", "tools", "bindings"}:
            stems = [stem]
        else:
            # The conftests add test/ to sys.path (e.g. import build_ledger).
            # Also recognize helpers loaded from a script's own directory.
            stems = [f"test/{stem}", f"{directory}/{stem}"]
        for local in stems:
            for candidate in (f"{local}.py", f"{local}/__init__.py"):
                if (root / candidate).is_file():
                    yield candidate


def resolve_inputs(root: Path, modules: set[str], wrapper_helpers: dict) -> Inputs:
    """Close over local imports and explicit fixture/runner ownership, once per file."""
    pending = set(modules)
    pending.add("external/RBDReference")
    for module in modules:
        suite = module.rsplit("/", 1)[0]
        for conf in ("test/conftest.py", f"{suite}/conftest.py"):
            if (root / conf).is_file():
                pending.add(conf)
        if suite == CUDA and (root / CUDA / "cuda_harness.py").is_file():
            pending.add(f"{CUDA}/cuda_harness.py")
        if suite == WRAPPERS:
            pending.update(("bindings/grid_rbd", "bindings/src"))

    seen = set()
    unresolved = []
    while pending:
        path = pending.pop()
        if path in seen:
            continue
        seen.add(path)
        if not path.endswith(".py"):
            continue
        directory, filename = path.rsplit("/", 1)
        mod = filename.removesuffix(".py")
        if directory == WRAPPERS:
            pending.update(wrapper_helpers.get(mod, ()))
        if directory == CUDA:
            pending.update(_cuda_inputs(root, mod))
        for parent in _parents(path):
            init = f"{parent}/__init__.py"
            if (root / init).is_file():
                pending.add(init)
        if not (root / path).is_file():
            continue
        source = (root / path).read_bytes()
        # Helpers such as the harness also own runners used by other tests.
        if directory == CUDA:
            for name in _NATIVE_SOURCE.findall(source.decode()):
                if (root / CUDA / name).is_file():
                    pending.add(f"{CUDA}/{name}")
        names, unknown = _references(path, source)
        unresolved.extend(unknown)
        pending.update(_local_modules(root, directory, names))
    return Inputs(sorted(seen), sorted(unresolved))
