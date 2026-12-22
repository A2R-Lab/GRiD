"""Check the optional benchmark environments against environments.lock.json. Nothing is installed, built or timed.

    python test/benchmarks/campaign/environments.py --wheel grid_rbd-0.7.7-....whl \\
        --python main=<python> --python cusadi2=<python> --python pin_casadi=<python>

The wheel, its extras and install/requirements-dev.txt do not install any comparator except MuJoCo, and
developer_install.sh adds an unpinned frax. The rest are optional; README.md beside this file says how to
add them. Every difference is printed; the exit code is 1.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import zipfile

HERE = Path(__file__).resolve().parent
# Runs inside the environment under test, isolated from this process and from PYTHONPATH.
PROBE = '''
import hashlib, importlib.metadata as m, json, sys
from pathlib import Path
names = json.loads(sys.argv[1])
out = dict(python=sys.version.split()[0], packages={}, sources={}, files={})
for name in names['packages']:
    try:
        d = m.distribution(name)
    except m.PackageNotFoundError:
        continue
    out['packages'][name] = d.version
    out['sources'][name] = json.loads(d.read_text('direct_url.json') or '{}')
for name, file in names['files']:
    path = Path(m.distribution(name).locate_file(file)) if name in out['packages'] else Path('missing')
    out['files'][file] = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else 'missing'
print(json.dumps(out))
'''


def run(*command):
    return subprocess.run([str(c) for c in command], capture_output=True, text=True, check=True).stdout


def git(folder, *args):
    # Reading another checkout must not refresh its index.
    return run('git', '--no-optional-locks', '-C', folder, *args)


def check_checkout(name, folder, commit):
    """A source build is only as good as its checkout: right commit, nothing modified, nothing untracked."""
    try:
        head, dirty = git(folder, 'rev-parse', 'HEAD').strip(), git(folder, 'status', '--porcelain').strip()
    except (OSError, subprocess.CalledProcessError) as error:
        return [f'{name}: {folder} is not a readable checkout ({type(error).__name__})']
    return ([f'{name}: source is at {head}, the lock names {commit}'] if head != commit else []) + \
           ([f'{name}: source has local changes: {dirty.splitlines()[0]}'] if dirty else [])


def check_environment(name, python, lock):
    files = [(f['package'], f['path']) for f in lock.get('files', [])]
    try:
        seen = json.loads(run(python, '-I', '-c', PROBE, json.dumps(dict(packages=list(lock['packages']), files=files))))
    except (OSError, subprocess.CalledProcessError, ValueError) as error:
        return [f'{name}: {python} did not run ({type(error).__name__})']
    out = [f"{name}: Python {seen['python']}, the lock names {lock['python']}"] if seen['python'] != lock['python'] else []
    for package, version in lock['packages'].items():
        if (have := seen['packages'].get(package)) != version:
            out.append(f"{name}: {package} is {have or 'missing'}, the lock names {version}")
    for f in lock.get('files', []):
        if seen['files'][f['path']] != f['sha256']:
            out.append(f"{name}: {f['path']} is {seen['files'][f['path']]}, the lock names {f['sha256']}")
    for package, commit in lock.get('commits', {}).items():
        source = seen['sources'].get(package, {})
        if source.get('dir_info', {}).get('editable'):
            out += check_checkout(f'{name}: {package}', source['url'].removeprefix('file://'), commit)
        elif (have := source.get('vcs_info', {}).get('commit_id')) != commit:
            out.append(f'{name}: {package} was built from {have or "an unknown source"}, the lock names {commit}')
    return out


def check_wheel(wheel, lock, installed=None):
    if not wheel.is_file():
        return [f'{wheel} is missing']
    with wheel.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if digest != lock['sha256']:
        return [f"{wheel.name} is {digest}, the lock names {lock['sha256']}"]
    if installed is None:
        return []
    with zipfile.ZipFile(wheel) as z:
        changed = [n for n in z.namelist() if not n.endswith('/') and not n.endswith('/RECORD')
                   and (not (installed / n).is_file() or (installed / n).read_bytes() != z.read(n))]
    return [f'{installed / n} differs from the wheel' for n in changed]


def main():
    lock = json.loads((HERE / 'environments.lock.json').read_text())
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--python', action='append', default=[], metavar='NAME=PATH', help=f"one of {', '.join(lock['environments'])}")
    parser.add_argument('--wheel', type=Path, required=True)
    parser.add_argument('--installed', type=Path, help='folder that holds the installed wheel; compared file by file')
    args = parser.parse_args()
    given = dict(re.split('=', item, maxsplit=1) for item in args.python)
    if unknown := set(given) - set(lock['environments']):
        parser.error(f'unknown environment {sorted(unknown)}')
    out = check_wheel(args.wheel, lock['grid_rbd'], args.installed)
    for name, wanted in lock['environments'].items():
        found = check_environment(name, given[name], wanted) if name in given else [f'{name}: not given']
        print(f'{name}: ' + ('matches the lock' if not found else f'{len(found)} differences'))
        out += found
    for line in out:
        print('DIFFERENT', line)
    sys.exit(1 if out else 0)


if __name__ == '__main__':
    main()
