#!/usr/bin/env python
"""Fail loudly when grid_rbd is not the copy you think it is, or its extension is stale.

    python tools/check_import_origin.py --root <checkout or site directory> [options]

--root is either a source checkout (pyproject.toml, bindings/grid_rbd, grid_codegen, external/...)
or the directory an installed wheel lives in (grid_rbd/, grid_codegen/, grid_rbd-*.dist-info).

What is checked, in this order:
  origin     grid_rbd, grid_codegen, URDFParser and RBDReference resolve inside --root, and the
             extension grid_rbd._core exists beside grid_rbd. Decided from import specs, so a wrong
             copy is refused BEFORE any of its code runs.
  version    grid_rbd.__version__ equals --expect-version, else the version --root itself declares
             (pyproject.toml for a checkout, the wheel's own metadata for an install).
  extension  checkout: _core is not older than bindings/src/_core.cpp (a fresh clone or a branch
             switch can trip this without a real difference: --rebuild-in decides, and
             --accept-older-extension goes on without deciding); every string the source
             contains is present in the binary (an extension built from older sources misses the
             messages that were added or reworded since); the generated regions of _core.cpp and
             wrapper_template.cu equal what the imported generator renders. With --rebuild-in DIR
             the extension is compiled again into DIR and compared byte for byte.
             install: every file the wheel recorded still has its recorded hash. That record cannot
             show a wheel that was built with a stale extension; give --sources <checkout> (or
             --expect-core-sha256) to compare the installed extension with the sources.
             Both: --expect-core-sha256 pins the extension to a known digest. That proves which
             binary is loaded and says nothing about the sources.

The last lines say in words what the run established and what it did not. Only a rebuild shows that
these sources build this extension: an edit of code that changes no message, with the file times in
order, passes every other check.

Exit status 0 only if nothing failed. A clean `git status` proves none of this: the extension is
an ignored build product. CPU only; needs a compiler only with --rebuild-in.
"""
import argparse
import base64
import csv
import hashlib
import importlib.machinery
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

PACKAGES = ("grid_rbd", "grid_codegen", "URDFParser", "RBDReference")
CHECKOUT_DIRS = {"grid_rbd": "bindings/grid_rbd", "grid_codegen": "grid_codegen",
                 "URDFParser": "external/URDFParser", "RBDReference": "external/RBDReference"}
MIN_LITERAL = 16


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Report:
    def __init__(self):
        self.rows = []
        self.established, self.open = [], []      # the verdict in words

    def add(self, status, check, detail):
        self.rows.append((status, check, detail))
        print(f"{status:4} {check}: {detail}", flush=True)

    def failed(self):
        return [r for r in self.rows if r[0] == "FAIL"]


def kind_of(root):
    if (root / "pyproject.toml").is_file() and (root / "bindings/grid_rbd/__init__.py").is_file():
        return "checkout"
    if (root / "grid_rbd/__init__.py").is_file() and list(root.glob("grid_rbd-*.dist-info")):
        return "install"
    return None


def expected_dirs(root, kind):
    return {n: (root / CHECKOUT_DIRS[n] if kind == "checkout" else root / n).resolve() for n in PACKAGES}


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


def string_literals(source):
    """Contents of the string literals of a C++ source, comments and character literals skipped.
    Literals with an escape or a raw-string prefix are left out: they are not compared."""
    out, i, n = [], 0, len(source)
    while i < n:
        two = source[i:i + 2]
        if two == "//":
            i = source.find("\n", i)
            i = n if i < 0 else i
        elif two == "/*":
            i = source.find("*/", i + 2)
            i = n if i < 0 else i + 2
        elif source[i] == "'":
            j = i + 1
            while j < n and source[j] != "'":
                j += 2 if source[j] == "\\" else 1
            i = j + 1
        elif source[i] == '"':
            raw = i > 0 and source[i - 1] == "R"
            j, escaped = i + 1, False
            while j < n and source[j] != '"':
                if source[j] == "\\":
                    escaped = True
                    j += 1
                j += 1
            if not raw and not escaped:
                out.append(source[i + 1:j])
            i = j + 1
        else:
            i += 1
    return out


def missing_literals(source, binary):
    wanted = sorted({s for s in string_literals(source) if len(s) >= MIN_LITERAL})
    return [s for s in wanted if s.encode() not in binary], len(wanted)


def declared_version(root, kind):
    if kind == "checkout":
        m = re.search(r'^version\s*=\s*"([^"]+)"', (root / "pyproject.toml").read_text(), re.M)
        return (m.group(1) if m else None), str(root / "pyproject.toml")
    info = sorted(root.glob("grid_rbd-*.dist-info"))
    if len(info) != 1:
        return None, f"{len(info)} grid_rbd dist-info directories in {root}"
    m = re.search(r"^Version: (.+)$", (info[0] / "METADATA").read_text(), re.M)
    return (m.group(1).strip() if m else None), str(info[0])


def record_mismatches(root):
    info = sorted(root.glob("grid_rbd-*.dist-info"))[0]
    bad, count = [], 0
    with open(info / "RECORD", newline="") as fh:
        for name, digest, _size in csv.reader(fh):
            if not digest or name.endswith(".pyc") or name.startswith(".."):
                continue  # RECORD itself, bytecode and console scripts outside the site directory
            count += 1
            algo, _, value = digest.partition("=")
            path = root / name
            if not path.is_file():
                bad.append(f"{name} (missing)")
                continue
            actual = base64.urlsafe_b64encode(hashlib.new(algo, path.read_bytes()).digest()).rstrip(b"=").decode()
            if actual != value:
                bad.append(name)
    return bad, count


def generated_drift(root):
    """Run both generators' drift checks with the grid_codegen of the checkout.

    ``-m`` puts the working directory first on the import path, so they run from the checkout:
    started inside another one they would check that one."""
    found = []
    for module in ("grid_codegen.wrapper_body_gen", "grid_codegen.core_body_gen"):
        r = subprocess.run([sys.executable, "-m", module, "--check"], cwd=root, capture_output=True, text=True,
                           env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        if r.returncode != 0:
            found.append(f"{module}: {(r.stdout + r.stderr).strip().splitlines()[-1][:160]}")
    return found


def rebuild(root, into):
    into = Path(into).resolve()
    cmd = [sys.executable, "setup.py", "-q", "build_ext", "--build-lib", str(into / "lib"), "--build-temp", str(into / "tmp")]
    r = subprocess.run(cmd, cwd=root, capture_output=True, text=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    if r.returncode != 0:
        return None, (r.stdout + r.stderr)[-400:]
    built = find_extension(into / "lib/grid_rbd")
    return (sha256(built), str(built)) if built else (None, "no extension produced")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--expect-version")
    ap.add_argument("--expect-core-sha256", help="full digest or a prefix of at least 8 hex digits")
    ap.add_argument("--warn-version", action="store_true", help="report a version mismatch without failing")
    ap.add_argument("--rebuild-in", type=Path, help="checkout only: compile _core again into this empty directory and compare bytes")
    ap.add_argument("--sources", type=Path, help="install only: the checkout the wheel was built from; its _core.cpp and templates are compared with the installed files")
    ap.add_argument("--accept-older-extension", action="store_true",
                    help="checkout only: go on with an extension older than _core.cpp. The verdict says what stays open")
    ap.add_argument("--skip-generated", action="store_true")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args(argv)
    rep = Report()
    root = args.root.resolve()
    kind = kind_of(root)
    print(f"interpreter {sys.executable}\nexpected    {root} ({kind})\nPYTHONPATH  {os.environ.get('PYTHONPATH', '')}", flush=True)
    if kind is None:
        rep.add("FAIL", "root", f"{root} is neither a GRiD checkout nor a directory holding an installed grid_rbd")
        return finish(rep, args)
    misplaced = [flag for flag, value, wanted in (("--rebuild-in", args.rebuild_in, "checkout"),
                                                              ("--accept-older-extension", args.accept_older_extension, "checkout"), ("--sources", args.sources, "install"))
                 if value and kind != wanted]
    if misplaced:      # never let a check that was asked for pass by not running
        rep.add("FAIL", "options", f"{' and '.join(misplaced)} does not apply to a root that is a {kind}")
        return finish(rep, args)

    # origin: nothing is imported until every package resolves inside the root
    want = expected_dirs(root, kind)
    for name in PACKAGES:
        got = spec_dir(name)
        if got == want[name]:
            rep.add("PASS", f"origin {name}", str(got))
        else:
            rep.add("FAIL", f"origin {name}", f"would be imported from {got}, expected {want[name]}")
    ext = find_extension(want["grid_rbd"])
    if ext is None:
        rep.add("FAIL", "origin grid_rbd._core", f"no built extension in {want['grid_rbd']}")
    if not rep.failed():
        rep.established.append("origin verified")
    else:
        print("Nothing was imported. Fix PYTHONPATH or the environment (an editable install of another checkout "
              "supplies whatever PYTHONPATH leaves out), then run this again.")
        return finish(rep, args)

    import grid_rbd
    from grid_rbd import _core
    core_path = Path(_core.__file__).resolve()
    core_sha = sha256(core_path)
    print(f"grid_rbd.__file__ {grid_rbd.__file__}\n_core             {core_path}\n_core sha256      {core_sha}", flush=True)
    rep.add("PASS" if core_path == ext.resolve() else "FAIL", "origin grid_rbd._core", f"{core_path}")
    for name in ("wrapper_template.cu", "wrapper_common.cuh"):
        path = want["grid_rbd"] / name
        rep.add("PASS" if path.is_file() else "FAIL", f"template {name}", f"{path} {sha256(path)[:16] if path.is_file() else 'missing'}")

    # version
    declared, where = declared_version(root, kind)
    expected = args.expect_version or declared
    import importlib.metadata as md
    seen = [(d.version, str(d._path)) for d in md.distributions() if re.sub(r"[-_.]+", "-", (d.metadata["Name"] or "").lower()) == "grid-rbd"]
    source = seen[0][1] if seen else "no installed metadata"
    if grid_rbd.__version__ == expected:
        rep.add("PASS", "version", f"{grid_rbd.__version__}")
    else:
        rep.add("WARN" if args.warn_version else "FAIL", "version",
                f"grid_rbd.__version__ is {grid_rbd.__version__!r} (read from {source}); expected {expected!r} "
                f"({'--expect-version' if args.expect_version else where}). The cache key and build records carry the reported value.")
        rep.open.append("that the reported version belongs to this copy (--warn-version)")
    foreign = [p for _, p in seen if not Path(p).resolve().is_relative_to(root)]
    if kind == "install" and seen and Path(seen[0][1]).resolve().parent != root:
        rep.add("FAIL", "metadata", f"version metadata comes from {seen[0][1]}, not from {root}")
    elif len(seen) > 1 or (kind == "checkout" and foreign and grid_rbd.__version__ != expected):
        rep.add("WARN", "metadata", f"{len(seen)} grid-rbd distribution(s) visible: " + "; ".join(f"{v} at {p}" for v, p in seen))

    # extension freshness
    if args.expect_core_sha256:
        want_sha = args.expect_core_sha256.lower()
        ok = len(want_sha) >= 8 and core_sha.startswith(want_sha)
        rep.add("PASS" if ok else "FAIL", "extension digest", f"{core_sha} {'matches' if ok else 'does not match'} {want_sha}")
        if ok:
            rep.established.append("binary identity verified")
    if not args.rebuild_in:
        rep.open.append("that these sources build this extension (only --rebuild-in shows it)")
    if kind == "install":
        bad, count = record_mismatches(root)
        rep.add("FAIL" if bad else "PASS", "installed files", (f"{len(bad)} of {count} differ from the wheel's record: " + ", ".join(bad[:6])) if bad else f"all {count} recorded files unchanged")
        if args.sources:
            # The wheel's own record cannot show that the wheel was BUILT with a stale extension.
            src = args.sources.resolve() / "bindings/src/_core.cpp"
            missing, total = missing_literals(src.read_text(), core_path.read_bytes())
            rep.add("FAIL" if missing else "PASS", "extension strings",
                    (f"{len(missing)} of {total} strings of {src} are not in the installed binary, so the wheel was built from other sources; first: "
                     + " | ".join(repr(x[:70]) for x in missing[:3])) if missing else f"all {total} strings of {src} present in the installed binary")
            for name in ("wrapper_template.cu", "wrapper_common.cuh"):
                same = sha256(args.sources.resolve() / "bindings/grid_rbd" / name) == sha256(want["grid_rbd"] / name)
                rep.add("PASS" if same else "FAIL", f"template {name} against sources", "equal" if same else "differs from the checkout")
    else:
        src = root / "bindings/src/_core.cpp"
        older = core_path.stat().st_mtime_ns < src.stat().st_mtime_ns
        if older and (args.rebuild_in or args.accept_older_extension):
            rep.add("WARN", "extension age", f"{core_path.name} is older than {src}; "
                    + ("the rebuild below decides" if args.rebuild_in else "accepted by --accept-older-extension"))
        else:
            rep.add("FAIL" if older else "PASS", "extension age", f"{core_path.name} is {'OLDER' if older else 'not older'} than {src}")
        missing, total = missing_literals(src.read_text(), core_path.read_bytes())
        rep.add("FAIL" if missing else "PASS", "extension strings",
                (f"{len(missing)} of {total} strings of _core.cpp are not in the binary, so it was built from other sources; first: "
                 + " | ".join(repr(s[:70]) for s in missing[:3])) if missing else f"all {total} source strings present in the binary")
        if not args.skip_generated:
            drift = generated_drift(root)
            rep.add("FAIL" if drift else "PASS", "generated regions", "; ".join(drift) if drift else "_core.cpp and wrapper_template.cu equal the generator's output")
        else:
            rep.open.append("that the generated regions are current (--skip-generated)")
        if args.rebuild_in:
            if args.rebuild_in.exists() and any(args.rebuild_in.iterdir()):
                rep.add("FAIL", "rebuild", f"{args.rebuild_in} is not empty")
            else:
                digest, where_built = rebuild(root, args.rebuild_in)
                if digest is None:
                    rep.add("FAIL", "rebuild", f"compile failed: {where_built}")
                else:
                    rep.add("PASS" if digest == core_sha else "FAIL", "rebuild", f"fresh build {digest[:16]} {'equals' if digest == core_sha else 'DIFFERS from'} imported {core_sha[:16]}")
                    if digest == core_sha:
                        rep.established.append("matches a rebuild of these sources")
    if rep.failed() and kind == "checkout":
        print("Rebuild the extension from this checkout: <python> setup.py build_ext --inplace")
    return finish(rep, args)


def finish(rep, args):
    failed = rep.failed()
    if args.json:
        args.json.write_text(json.dumps([dict(zip(("status", "check", "detail"), r)) for r in rep.rows], indent=1))
    if failed:
        print(f"ORIGIN GUARD: FAIL ({len(failed)})")
        return 1
    print("ORIGIN GUARD: no check failed")
    print("ESTABLISHED: " + "; ".join(rep.established))
    if rep.open:
        print("NOT ESTABLISHED: " + "; ".join(rep.open))
    return 0


if __name__ == "__main__":
    sys.exit(main())
