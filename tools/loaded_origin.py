"""Where this process takes GRiD from. The part of the import-origin guard that a test session can call.

tools/check_import_origin.py uses it for its own process. It is a file of its own, and never imports
grid_rbd, because every file that test/conftest.py imports is an input of every GPU test shard: an
import of grid_rbd here would make each edit of the bindings stale all of them.
"""
import hashlib
import importlib.machinery
import importlib.util
import sys
from pathlib import Path

PACKAGES = ("grid_rbd", "grid_codegen", "URDFParser", "RBDReference")
CHECKOUT_DIRS = {"grid_rbd": "bindings/grid_rbd", "grid_codegen": "grid_codegen",
                 "URDFParser": "external/URDFParser", "RBDReference": "external/RBDReference"}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def kind_of(root):
    if (root / "pyproject.toml").is_file() and (root / "bindings/grid_rbd/__init__.py").is_file():
        return "checkout"
    if (root / "grid_rbd/__init__.py").is_file() and list(root.glob("grid_rbd-*.dist-info")):
        return "install"
    return None


def spec_dir(name):
    """Directory a top-level package would be imported from. Does not import it."""
    spec = importlib.util.find_spec(name)
    if spec is None or not spec.submodule_search_locations:
        return None
    return Path(next(iter(spec.submodule_search_locations))).resolve()


def find_extension(package_dir):
    for suffix in importlib.machinery.EXTENSION_SUFFIXES:
        path = package_dir / ("_core" + suffix)
        if path.is_file():
            return path
    return None


class MixedInstallation(RuntimeError):
    """The packages of this process come from more than one installation of GRiD."""


def installation_of(name, folder):
    """The checkout or site directory that the package folder belongs to."""
    root = folder
    for _ in Path(CHECKOUT_DIRS.get(name, name)).parts:
        root = root.parent
    return root if kind_of(root) == "checkout" else folder.parent


def require_one_installation(declared=None):
    """Where THIS process has loaded, or would load, each part of GRiD from. Returns one line each.

    tools/check_import_origin.py answers for its own process. A test session puts its checkout first on its own
    path and can then take grid_codegen from there and grid_rbd from an installed wheel. Call this in
    the process that matters. It imports nothing. Raises MixedInstallation, with the same lines, when
    the parts belong to different installations. `declared` names the parts that are meant to come from
    elsewhere and from where, for example {"grid_assets": "/path/to/checkout"}; a declaration that does
    not hold is refused too. It says nothing about versions or about how old the extension is."""
    declared = {name: Path(root).resolve() for name, root in (declared or {}).items()}
    lines, groups, wrong = [], {}, []

    def place(name, path, installation, state):
        if name not in declared:
            groups.setdefault(installation, []).append(name)
        elif installation != declared[name]:
            wrong.append(f"{name} was declared from {declared[name]} and comes from {installation}")
        else:
            state = f"declared from {installation}, {state}"
        lines.append(f"{name} {state} {path}")

    for name in (*PACKAGES, "grid_assets"):
        module = sys.modules.get(name)
        folder = Path(module.__file__).resolve().parent if getattr(module, "__file__", None) else spec_dir(name)
        if folder is None:
            lines.append(f"{name} not found")
            continue
        place(name, folder, installation_of(name, folder), "loaded from" if module else "would load from")
        if name == "grid_rbd":
            core = sys.modules.get("grid_rbd._core")
            path = Path(core.__file__).resolve() if core else find_extension(folder)
            if path is None:
                lines.append("grid_rbd._core not found")
            else:
                place("grid_rbd._core", path, installation_of(name, path.parent), "loaded from" if core else "would load from")
                lines.append(f"grid_rbd._core sha256 {sha256(path)}")
    known = {line.split()[0] for line in lines if not line.endswith("not found")}
    wrong += [f"{name} was declared and is not there to check" for name in declared if name not in known]
    if len(groups) > 1:
        wrong.append("GRiD comes from more than one installation. "
                     + "; ".join(f"{root}: {', '.join(sorted(names))}" for root, names in sorted(groups.items())))
    if wrong:
        raise MixedInstallation("\n".join([*wrong, *lines]))
    return lines
