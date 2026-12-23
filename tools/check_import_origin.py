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
             show what the wheel was built from. --sources <checkout> compares every package file
             that is a copy of a source file with that file, names modules that only one side has,
             and looks for the messages of _core.cpp in the extension. With --rebuild-in as well the
             extension is compiled from those sources and compared byte for byte.
             Both: --expect-core-sha256 pins the extension to a known digest. That proves which
             binary is loaded and says nothing about the sources.

The last lines say in words what the run established and what it did not. Only a rebuild shows that
these sources build this extension: an edit of code that changes no message, with the file times in
order, passes every other check.

This runs as its own process and answers for its own import path. For the path of a running process,
such as a test session, call require_one_installation() of tools/loaded_origin.py in it.

Exit status 0 only if nothing failed. A clean `git status` proves none of this: the extension is
an ignored build product. CPU only; needs a compiler only with --rebuild-in.
"""
import argparse
import base64
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = str(Path(__file__).resolve().parent)
if HERE not in sys.path:      # `python -I` leaves the folder of the script out
    sys.path.append(HERE)
from loaded_origin import CHECKOUT_DIRS, PACKAGES, find_extension, kind_of, sha256, spec_dir

MIN_LITERAL = 16


class Report:
    def __init__(self):
        self.rows = []
        self.established, self.open = [], []      # the verdict in words

    def add(self, status, check, detail):
        self.rows.append((status, check, detail))
        print(f"{status:4} {check}: {detail}", flush=True)

    def failed(self):
        return [r for r in self.rows if r[0] == "FAIL"]


def expected_dirs(root, kind):
    return {n: (root / CHECKOUT_DIRS[n] if kind == "checkout" else root / n).resolve() for n in PACKAGES}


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


def check_messages(rep, source, binary, rebuilding):
    """The messages of _core.cpp that the extension lacks. A rebuild outranks this: the compiler drops a
    message that no call can reach, and an extension built from the same source then lacks it too."""
    missing, total = missing_literals(source.read_text(), binary.read_bytes())
    if not missing:
        rep.add("PASS", "extension strings", f"all {total} strings of {source} present in the extension")
        return
    rep.add("WARN" if rebuilding else "FAIL", "extension strings",
            f"{len(missing)} of {total} strings of {source} are not in the extension: it was built from other sources, "
            f"or the compiler dropped them; {'the rebuild below decides' if rebuilding else '--rebuild-in decides'}; first: "
            + " | ".join(repr(s[:70]) for s in missing[:3]))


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


def source_of(name, sources):
    """The file of the checkout `sources` that the build copies to `name` in an install, or None."""
    package, _, rest = name.partition("/")
    if package == "grid_codegen" and rest.startswith("_data/") and not (sources / name).is_file():
        kind, _, inner = rest[len("_data/"):].partition("/")
        folder = {"GLASS": "external/GLASS", "launch_configs": "grid_assets/launch_configs", "licenses": "external"}.get(kind)
        return sources / folder / inner if folder else None
    return sources / CHECKOUT_DIRS[package] / rest


def listed_files(sources):
    """The package files that tools/sdist-files.txt of the checkout lists, by their name in an install. None without a list."""
    names = sources / "tools/sdist-files.txt"
    if not names.is_file():
        return None
    return {f"{package}/{name[len(folder) + 1:]}" for name in names.read_text().splitlines()
            for package, folder in CHECKOUT_DIRS.items() if name.startswith(folder + "/")}


def against_sources(root, sources):
    """Compare each package file of an install with its source: (problems, files compared, files without a counterpart).

    What should be there is every module of the sources and every file of tools/sdist-files.txt. The extension has no counterpart here: it is compiled, and only a rebuild compares it."""
    wrong, compared, alone, installed = [], 0, [], set()
    for package in PACKAGES:
        for path in sorted((root / package).rglob("*")):
            name = path.relative_to(root).as_posix()
            if not path.is_file() or path.suffix == ".pyc" or path == find_extension(root / "grid_rbd"):
                continue
            installed.add(name)
            source = source_of(name, sources)
            if source is None:
                alone.append(name)
            elif not source.is_file():
                wrong.append(f"not in the sources: {name}")
            else:
                compared += 1
                if source.read_bytes() != path.read_bytes():
                    wrong.append(f"differ: {name}")
    expected = listed_files(sources) or set()
    for package in PACKAGES:      # the peers ship their top-level modules only
        base = sources / CHECKOUT_DIRS[package]
        for path in sorted(base.rglob("*.py") if package.startswith("grid_") else base.glob("*.py")):
            expected.add(f"{package}/{path.relative_to(base).as_posix()}")
    wrong += [f"not installed: {name}" for name in sorted(expected - installed)]
    return wrong, compared, alone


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
    ap.add_argument("--rebuild-in", type=Path, help="compile _core again, from the checkout or from --sources, into this empty directory and compare bytes")
    ap.add_argument("--sources", type=Path, help="install only: the checkout the wheel was built from; the installed files are compared with it")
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
    misplaced = [flag for flag, value, wanted in (("--accept-older-extension", args.accept_older_extension, "checkout"), ("--sources", args.sources, "install"))
                 if value and kind != wanted]
    if misplaced:      # never let a check that was asked for pass by not running
        rep.add("FAIL", "options", f"{' and '.join(misplaced)} does not apply to a root that is a {kind}")
        return finish(rep, args)
    if kind == "install" and args.rebuild_in and not args.sources:
        rep.add("FAIL", "options", "--rebuild-in needs --sources when the root is an install: there is nothing to compile in it")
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
    rep.add("PASS" if core_path == ext.resolve() else "FAIL", "origin grid_rbd._core",
            f"{core_path}" + ("" if core_path == ext.resolve() else f" was loaded, expected {ext.resolve()}"))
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
            check_messages(rep, args.sources.resolve() / "bindings/src/_core.cpp", core_path, args.rebuild_in)
            wrong, compared, alone = against_sources(root, args.sources.resolve())
            rep.add("FAIL" if wrong else "PASS", "files against sources",
                    f"{len(wrong)} problem(s): " + "; ".join(wrong[:8]) if wrong else
                    f"{compared} equal; {len(alone)} without a counterpart" + (f": {', '.join(alone)}" if alone else ""))
            if not wrong:
                rep.established.append("installed files equal the sources")
            if alone:
                rep.open.append(f"that {', '.join(alone)} is what a build writes")
            if listed_files(args.sources.resolve()) is None:
                rep.open.append("that no data file is missing (the sources have no tools/sdist-files.txt)")
        else:
            rep.open.append("that the installed files are those of any sources (--sources compares them)")
    else:
        src = root / "bindings/src/_core.cpp"
        older = core_path.stat().st_mtime_ns < src.stat().st_mtime_ns
        if older and (args.rebuild_in or args.accept_older_extension):
            rep.add("WARN", "extension age", f"{core_path.name} is older than {src}; "
                    + ("the rebuild below decides" if args.rebuild_in else "accepted by --accept-older-extension"))
        else:
            rep.add("FAIL" if older else "PASS", "extension age", f"{core_path.name} is {'OLDER' if older else 'not older'} than {src}")
        check_messages(rep, src, core_path, args.rebuild_in)
        if not args.skip_generated:
            drift = generated_drift(root)
            rep.add("FAIL" if drift else "PASS", "generated regions", "; ".join(drift) if drift else "_core.cpp and wrapper_template.cu equal the generator's output")
        else:
            rep.open.append("that the generated regions are current (--skip-generated)")
    if args.rebuild_in:
        if args.rebuild_in.exists() and any(args.rebuild_in.iterdir()):
            rep.add("FAIL", "rebuild", f"{args.rebuild_in} is not empty")
        else:
            digest, where_built = rebuild(root if kind == "checkout" else args.sources.resolve(), args.rebuild_in)
            if digest is None:
                rep.add("FAIL", "rebuild", f"compile failed: {where_built}")
            else:
                rep.add("PASS" if digest == core_sha else "FAIL", "rebuild", f"fresh build {digest[:16]} {'equals' if digest == core_sha else 'DIFFERS from'} imported {core_sha[:16]}")
                if digest == core_sha:
                    rep.established.append("matches a rebuild of these sources")
                else:
                    print("Either the extension was built from other sources, or from these with another pybind11 or compiler than "
                          "this environment has, as an isolated build (pip, make build) may be. Both need the same remedy.")
    if kind == "checkout" and any(check in ("extension age", "extension strings", "rebuild") for _, check, _ in rep.failed()):
        print(f"Rebuild the extension from this checkout with this environment: {sys.executable} setup.py build_ext --inplace --force")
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
