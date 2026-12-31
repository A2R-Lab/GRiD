"""Content-qualified resource predictions, separate from test/receipt evidence.

No result is reused here. Cold-build floors keep cache-hit samples from promising
unsafe concurrency; a source/toolchain/options change gives a new ledger key.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import sys
import tempfile
import threading
from pathlib import Path

GIB_KB = 1024 * 1024


def content_digest(root: Path, paths: list[str]) -> str:
    """Hash actual bytes (including dirty/new sources), not a checkout path/SHA."""
    h = hashlib.sha256()
    for rel in sorted(set(paths)):
        path = root / rel
        files = sorted(p for p in path.rglob('*') if p.is_file()
                       and '__pycache__' not in p.parts and p.suffix != '.pyc') if path.is_dir() else [path]
        for p in files:
            h.update(str(p.relative_to(root)).encode() + b'\0')
            h.update(p.read_bytes() if p.is_file() else b'<missing>')
    return h.hexdigest()


def identity(root: Path, paths: list[str], recipe: object, environment: dict) -> str:
    material = dict(source=content_digest(root, paths), recipe=recipe, environment=environment)
    return 'resource-v1:' + hashlib.sha256(json.dumps(material, sort_keys=True).encode()).hexdigest()


def build_environment(nvcc_version: str, arch: str) -> dict:
    # Explicit values distinguish historical four/eight-unit builds from two-unit
    # receipts and include toolchain flags that can change compiler memory.
    keys = ('GRID_RBD_BUILD_JOBS', 'GRID_ENABLE_MUJOCO_KERNELS',
            'GRID_CUDA_FLOATING_SECOND_ORDER_ENABLE_FDSVA',
            'CXX', 'CC', 'CXXFLAGS', 'CFLAGS', 'NVCC_PREPEND_FLAGS', 'NVCC_APPEND_FLAGS')
    defaults = {'GRID_RBD_BUILD_JOBS': '2', 'GRID_ENABLE_MUJOCO_KERNELS': '0',
                'GRID_CUDA_FLOATING_SECOND_ORDER_ENABLE_FDSVA': '0'}
    return dict(nvcc=nvcc_version, arch=arch,
                **{k: os.environ.get(k, defaults.get(k, '')) for k in keys})


def compile_floor_kb(kind: str, robot: str, units: int, recipe: dict | None = None) -> int:
    # November10 sampled process trees, units=2: pool max4.73GiB, wrappers4.19.
    # Preserve the historical large-wrapper allowance for unpiloted humanoids;
    # do not extrapolate two-unit measurements to wider compiler parallelism.
    measured_robots = {'iiwa14', 'go2', 'g1', 'h1_2', 'fr3', 'rizon4', 'gen3', 'fetch', 'baxter'}
    if units > 2 or robot not in measured_robots or robot in {'g1', 'h1_2'} and kind == 'wrapper':
        return 16 * GIB_KB
    if kind == 'wrapper':
        recipe = recipe or {}
        if recipe.get('floating_base') and recipe.get('enable_mujoco_kernels', True) and not recipe.get('algorithm_list'):
            return 12 * GIB_KB  # Go2 default/MJX shard measured9.66GiB.
        return 8 * GIB_KB
    if kind == 'native':
        return 6 * GIB_KB
    return 16 * GIB_KB


def shard_floor_kb(targets: list[str]) -> int:
    # Whole shard trees include inline compiles. Default-registration measured
    # 9.66GiB; all other measured shards <=5.13GiB. Unpiloted large builds keep16.
    text = ' '.join(targets)
    if 'h1_2' in text or 'h2_plus' in text:
        return 16 * GIB_KB
    if 'test_armature_default_registration' in text:
        return 12 * GIB_KB
    return 8 * GIB_KB


# --- Measured classes (adaptive profile) ------------------------------------
# The identity above changes with every source edit, so its history is lost at
# each commit. A class names what is built (kind, robot, recipe) and how wide
# (compiler units), not the bytes, so a measurement survives a code change.
# Only complete compiles qualify a class. Partial peaks can raise the charge.
CLASS_SCHEMA = 1
BUILD_MARKERS = ('cache miss', 'compiling runner', 'compiling the dynamics', 'BUILT ')


def log_shows_build(text: str) -> bool:
    return any(marker in text for marker in BUILD_MARKERS)


def _build_sample(kind: str, text: str) -> str | None:
    """Distinguish full compiles from partial peaks without a duration or RSS heuristic."""
    if kind != "wrapper":
        return "full" if log_shows_build(text) else None
    prefix = "GRID_WRAPPER_UNITS "
    rows = [line[len(prefix):] for line in text.splitlines() if line.startswith(prefix)]
    if len(rows) != 1:
        return None
    try:
        row = json.loads(rows[0])
    except ValueError:
        return None
    if not isinstance(row, dict) or any(type(row.get(k)) is not int for k in ("compiled", "reused", "total")):
        return None
    compiled, reused = row["compiled"], row["reused"]
    if compiled <= 0 or reused < 0 or compiled + reused != row["total"]:
        return None
    if reused:
        return "partial" if row.get("status") == "PARTIAL" else None
    return "full" if row.get("status") == "BUILT" else None


def confirmed_build(kind: str, text: str) -> bool:
    return _build_sample(kind, text) == "full"


def recipe_name(recipe: object) -> str:
    return hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()[:16]


def adaptive_reserve_kb(total_kb: int) -> int:
    """Memory left to the rest of the machine: 15% of RAM, at least 4 GiB."""
    return max(4 * GIB_KB, int(0.15 * total_kb))


def _valid_classes(raw: object, source: Path) -> dict[str, dict[str, dict]]:
    """The well-formed part of a stored history. A malformed class is dropped
    whole, so it is charged as an unmeasured class, never as a small one."""
    if not isinstance(raw, dict) or raw.get('schema') != CLASS_SCHEMA:
        return {}
    classes = raw.get('classes') or {}
    if not isinstance(classes, dict):
        print(f'[resource-history] {source}: classes is not a mapping; ignoring the file',
              file=sys.stderr)
        return {}

    def number(value, least):
        # The bound (2**63 KiB) also keeps an integer too large for a float
        # out of isfinite, which would raise on it.
        return (isinstance(value, (int, float)) and not isinstance(value, bool)
                and least <= value < 2 ** 63 and math.isfinite(value))

    def width(text):
        # One spelling per width: ASCII digits, no sign, no leading zero.
        return isinstance(text, str) and text.isascii() and text.isdigit() and text[0] != '0'

    rows = {}
    for key, row in classes.items():
        ok = isinstance(key, str) and isinstance(row, dict) and bool(row) and all(
            width(u) and isinstance(v, dict)
            and number(v.get('tree_kb'), 1) and number(v.get('proc_kb', 0), 0)
            and number(v.get('secs', 0.0), 0) for u, v in row.items())
        if not ok:
            print(f'[resource-history] {source}: dropping malformed class {key!r}', file=sys.stderr)
            continue
        rows[key] = {u: dict(tree_kb=int(v['tree_kb']), proc_kb=int(v.get('proc_kb', 0)),
                             secs=float(v.get('secs', 0.0))) for u, v in row.items()}
        if key.startswith('wrapper|'):
            for u, sample in rows[key].items():
                if row[u].get('full') is True:
                    sample['full'] = True
    return rows


class ClassHistory:
    """Max-over-history cold peaks: {kind|robot|name: {units: {tree_kb, proc_kb, secs}}}.

    tree_kb is the peak of the whole process tree, proc_kb the largest single
    process in it. A build at u units runs one driver and at most u compilers,
    so (u + 1) * proc_kb bounds its tree and gives a figure for a width that
    was never measured.

    The pool thread and the shard loop share one object, and a second launcher
    may hold another: reads and writes take a thread lock, and a write merges
    the stored maxima under a file lock before it replaces the file."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.RLock()
        self.rows: dict[str, dict[str, dict]] = self._stored()

    def _stored(self) -> dict[str, dict[str, dict]]:
        try:
            raw = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return {}
        return _valid_classes(raw, self.path)

    @staticmethod
    def key(kind: str, robot: str, name: str) -> str:
        return f'{kind}|{robot}|{name}'

    @staticmethod
    def _merge(rows: dict, key: str, units: str, sample: dict) -> None:
        cur = rows.setdefault(key, {}).get(units, dict(tree_kb=0, proc_kb=0, secs=0.0))
        rows[key][units] = {f: max(cur[f], sample[f]) for f in ('tree_kb', 'proc_kb', 'secs')}
        if cur.get('full') or sample.get('full'):
            rows[key][units]['full'] = True

    def record_build(self, klass, text, tree_kb, proc_kb, secs) -> bool:
        """Return whether this was a complete build. A partial only raises the
        observed tree peak, never supplying a process bound for other widths."""
        sample = _build_sample(klass[0], text)
        if sample == "full":
            self.record(*klass, tree_kb, proc_kb, secs)
            return True
        if sample == "partial":
            self.record(*klass, tree_kb, full=False)
        return False

    def record(self, kind, robot, name, units, tree_kb, proc_kb=0, secs=0.0, *, full=True) -> None:
        if tree_kb <= 0:
            return
        sample = dict(tree_kb=int(tree_kb), proc_kb=max(0, int(proc_kb)), secs=max(0.0, float(secs)))
        if kind == 'wrapper' and full:
            sample['full'] = True
        with self._lock:
            self._merge(self.rows, self.key(kind, robot, name), str(int(units)), sample)
            try:
                self._publish()
            except OSError as exc:
                # A hint that cannot be stored must not fail the job it describes.
                print(f'[resource-history] {self.path}: not stored ({exc})', file=sys.stderr)

    def _publish(self) -> None:
        """Fold what other writers stored into this object, then replace the
        file when it would change. Caller holds the thread lock."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path.with_name(self.path.name + '.lock'), 'a') as guard:
            fcntl.flock(guard, fcntl.LOCK_EX)
            stored = self._stored()
            for key, row in stored.items():
                for units, sample in row.items():
                    self._merge(self.rows, key, units, sample)
            if self.rows == stored:
                return
            fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=self.path.name + '.',
                                       suffix='.tmp')
            try:
                with os.fdopen(fd, 'w') as out:
                    json.dump(dict(schema=CLASS_SCHEMA, classes=self.rows), out,
                              indent=0, sort_keys=True)
                os.replace(tmp, self.path)
            except BaseException:
                Path(tmp).unlink(missing_ok=True)
                raise

    @staticmethod
    def _at(row: dict, units: int):
        """Peak of one class at this width, or None when nothing bounds it."""
        if str(units) in row:
            return row[str(units)]['tree_kb']
        wider = [v['tree_kb'] for u, v in row.items() if int(u) > units]
        if wider:
            return min(wider)   # fewer compilers at once cannot need more
        bounds = [max(v['tree_kb'], (units + 1) * v['proc_kb'])
                  for v in row.values() if v['proc_kb'] > 0]
        return min(bounds) if bounds else None

    @classmethod
    def _charge(cls, kind: str, row: dict, units: int, floor_kb: int):
        """What admission charges a recorded class before margin, or None when
        nothing bounds it. A measurement at this width is charged in full; a
        bound from another width never exceeds the floor it replaces."""
        # Legacy and partial wrapper observations only raise the charge at
        # their width. Only full builds supply cold or cross-width bounds.
        observed = row.get(str(units), {}).get('tree_kb', 0)
        if kind == 'wrapper':
            row = {u: sample for u, sample in row.items() if sample.get('full')}
        peak = cls._at(row, units)
        if peak is None:
            return max(floor_kb, observed) if observed else None
        # Small jobs vary by more than the margin: never charge under 1 GiB.
        return max(GIB_KB, observed, peak if str(units) in row else min(peak, floor_kb))

    def predict_kb(self, kind, robot, name, units, floor_kb: int) -> int:
        """Use the measured recipe or its cold allowance, never a different
        recipe's smaller peak. A robot can have both tiny and large builds."""
        with self._lock:
            row = self.rows.get(self.key(kind, robot, name))
            charge = self._charge(kind, row, units, floor_kb) if row else None
            return floor_kb if charge is None else charge

    def largest_kb(self, units: int, floor_kb: int) -> int:
        """Largest single charge at this width over every recorded class, by
        the rule predict_kb applies: a class with no bound is charged the floor."""
        with self._lock:
            charges = [self._charge(key.partition('|')[0], row, units, floor_kb)
                       for key, row in self.rows.items()]
        if not charges:
            return floor_kb
        return max(floor_kb if c is None else c for c in charges)


def plan_width(*, budget_kb: int, cores: int, history: 'ClassHistory', margin: float,
               units: int | None = None, slots: int | None = None) -> tuple[int, int, int]:
    """(slots, units, largest allowance) for a budget. Units halve until the
    largest recorded build fits. Slots default to one per core: admission against
    live memory and free cores decides how many are in use at any moment."""
    floor = 16 * GIB_KB
    units = units or max(1, min(4, cores))
    while units > 1 and int(history.largest_kb(units, floor) * margin) > budget_kb:
        units //= 2
    largest = int(history.largest_kb(units, floor) * margin)
    return slots or max(1, cores), units, largest


def import_run(history: 'ClassHistory', compile_dir: Path, ledger: dict) -> int:
    """Seed class history from a finished serial or bounded-overlap run: its
    resource-identities.json, the identity ledger and the per-job logs."""
    import re
    identities = json.loads((compile_dir / 'resource-identities.json').read_text())
    count = 0
    for name, ident in identities.items():
        log = compile_dir / f'{name}.log'
        entry = ledger.get(ident['key'])
        if not entry or not log.exists():
            continue
        time_file = compile_dir / f'{name}.time'
        m = re.search(r'Maximum resident set size \(kbytes\):\s*(\d+)',
                      time_file.read_text() if time_file.exists() else '')
        recipe = ident['recipe']
        units = 1 if ident['kind'] == 'native' else int(ident['environment'].get('GRID_RBD_BUILD_JOBS', 2))
        klass = (ident['kind'], recipe.get('robot', ''), recipe_name(recipe), units)
        count += history.record_build(klass, log.read_text(errors='replace'),
                                      entry['peak_kb'], int(m.group(1)) if m else 0, entry.get('secs', 0.0))
    return count


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='Seed or print the measured class history.')
    ap.add_argument('--history', type=Path,
                    default=Path(__file__).parent / '.split_suite' / 'compile_class.json')
    ap.add_argument('--import-run', type=Path, metavar='COMPILE_DIR', action='append', default=[])
    ap.add_argument('--ledger', type=Path,
                    default=Path(__file__).parent / '.split_suite' / 'compile_rss.json')
    args = ap.parse_args()
    hist = ClassHistory(args.history)
    for run in args.import_run:
        jobs = json.loads(args.ledger.read_text()).get('jobs', {})
        print(f'{run}: {import_run(hist, run, jobs)} cold builds imported')
    for u in (1, 2, 4, 8):
        print(f'units {u}: largest charge {hist.largest_kb(u, 16 * GIB_KB) / GIB_KB:.1f} GiB '
              f'({len(hist.rows)} classes)')
