#!/usr/bin/env bash
# Normalize a locally built sdist for reproducible PyPI uploads on Ubuntu.
set -euo pipefail
: "${SOURCE_DATE_EPOCH:?set SOURCE_DATE_EPOCH to the commit timestamp}"
archive=${1:?expected an sdist path}
tmp=$(mktemp -d "$(dirname "$archive")/.repack.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
mkdir "$tmp/tree"
tar -xzf "$archive" -C "$tmp/tree"

# GNU tar otherwise includes the PID in extended header names and records
# access and change times even when --mtime fixes modification times.
(
    cd "$tmp/tree"
    tar --format=pax --sort=name --mtime="@$SOURCE_DATE_EPOCH" \
        --pax-option='exthdr.name=%d/PaxHeaders/%f,delete=atime,delete=ctime' \
        --owner=0 --group=0 --numeric-owner -cf - -- *
) | gzip -n > "$tmp/sdist.tar.gz"
mv -- "$tmp/sdist.tar.gz" "$archive"
