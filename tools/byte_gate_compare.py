#!/usr/bin/env python3
"""Compare two tools/byte_gate.py output directories cell by cell.

For a change that is meant to touch only comments in the generated header:
each cell is reported as identical, as differing in comments only (the two
files are equal once comments are removed), or as differing in code. The exit
status is 1 if any cell differs in code or is missing.

Usage: .venv/bin/python tools/byte_gate_compare.py <before_dir> <after_dir>
"""
import hashlib
import sys
from pathlib import Path


def strip_comments(text):
    """The text without // and /* */ comments; string and character literals are kept."""
    out, index, count = [], 0, len(text)
    while index < count:
        character = text[index]
        if character in '"\'':
            end = index + 1
            while end < count and text[end] != character:
                end += 2 if text[end] == '\\' else 1
            out.append(text[index:end + 1])
            index = end + 1
        elif text.startswith('//', index):
            end = text.find('\n', index)
            index = count if end < 0 else end
        elif text.startswith('/*', index):
            end = text.find('*/', index + 2)
            index = count if end < 0 else end + 2
        else:
            out.append(character)
            index += 1
    return ''.join(out)


def code_only(text):
    """Comment-free text with trailing blanks and empty lines dropped."""
    return '\n'.join(line.rstrip() for line in strip_comments(text).split('\n') if line.strip())


def main(before, after):
    before, after = Path(before), Path(after)
    cells = sorted({p.name for p in before.glob('*.cuh')} | {p.name for p in after.glob('*.cuh')})
    worst = 0
    for cell in cells:
        if not (before / cell).exists() or not (after / cell).exists():
            print(f'{cell}: MISSING on one side')
            worst = 1
            continue
        old, new = (before / cell).read_text(), (after / cell).read_text()
        if old == new:
            verdict = 'identical'
        elif code_only(old) == code_only(new):
            verdict = 'comments only'
        else:
            verdict = 'CODE DIFFERS'
            worst = 1
        digest = hashlib.sha256(code_only(new).encode()).hexdigest()[:16]
        print(f'{cell}: {verdict} (code-only sha256 {digest})')
    return worst if cells else 1


if __name__ == '__main__':
    sys.exit(main(*sys.argv[1:3]))
