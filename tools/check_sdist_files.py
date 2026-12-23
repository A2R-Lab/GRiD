#!/usr/bin/env python
"""Compare the files of a source distribution with the checked-in list tools/sdist-files.txt.

    python tools/check_sdist_files.py dist/grid_rbd-X.Y.Z.tar.gz            # exit 1 on any difference
    python tools/check_sdist_files.py --write dist/grid_rbd-X.Y.Z.tar.gz    # record a reviewed change

MANIFEST.in says what goes in. The list says what came out when somebody last looked, so a file that
is missing or that nobody meant to publish shows up as a difference. Standard library only.
"""
import argparse
import sys
import tarfile
from pathlib import Path

LIST = Path(__file__).resolve().with_name("sdist-files.txt")


def members(archive):
    """Every member that is not a directory, without the name-version folder, in order."""
    with tarfile.open(archive) as tar:
        return sorted(m.name.partition("/")[2] or m.name for m in tar if not m.isdir())


def differences(found, expected):
    lines = [f"missing: {n}" for n in sorted(set(expected) - set(found))]
    lines += [f"unexpected: {n}" for n in sorted(set(found) - set(expected))]
    return lines + [f"twice: {n}" for n in sorted({n for n in found if found.count(n) > 1})]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("archive", type=Path)
    parser.add_argument("--write", action="store_true", help="replace the list with the files of this archive")
    args = parser.parse_args(argv)
    found = members(args.archive)
    if args.write:
        LIST.write_text("\n".join(found) + "\n")
        print(f"{LIST}: {len(found)} files")
        return 0
    wrong = differences(found, LIST.read_text().split("\n")[:-1])
    for line in wrong:
        print(line)
    print(f"SDIST FILES: {'FAIL' if wrong else 'PASS'} ({len(found)} files in {args.archive.name})")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
