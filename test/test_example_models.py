"""The example models shipped inside grid_rbd, their accessor, notices and packaging. CPU-only.

`grid_rbd.example_urdf` lets the documented first run work from an installed
wheel with no checkout and no network. The shipped files are copies: these
checks keep them byte-identical to grid_assets/robots, keep the upstream
notices with them, and keep both in the wheel and in the sdist. The installed
run itself is tools/check_first_result_wheel.sh.
"""
import hashlib
import re
from pathlib import Path

import pytest

import grid_rbd

ROOT = Path(__file__).resolve().parents[1]
SHIPPED = ROOT / 'bindings/grid_rbd/example_models'
MODELS = ('iiwa14', 'go2')
EXAMPLES = ('examples/first_result_iiwa14.py', 'examples/first_result_go2.py')


@pytest.mark.parametrize('name', MODELS)
def test_shipped_model_is_the_checkout_model(name):
    assert (SHIPPED / f'{name}.urdf').read_bytes() == (ROOT / f'grid_assets/robots/{name}.urdf').read_bytes()


def test_only_the_models_and_their_notices_are_shipped():
    assert sorted(p.name for p in SHIPPED.iterdir() if p.name != '__pycache__') == [
        'THIRD_PARTY_LICENSES', 'go2.urdf', 'iiwa14.urdf']


@pytest.mark.parametrize('name', MODELS)
def test_accessor_returns_the_shipped_file(name):
    path = grid_rbd.example_urdf(name)
    assert isinstance(path, str)
    assert Path(path).resolve() == (Path(grid_rbd.__file__).resolve().parent / 'example_models' / f'{name}.urdf')
    assert Path(path).read_bytes() == (SHIPPED / f'{name}.urdf').read_bytes()


def test_accessor_is_public_and_names_the_valid_models():
    assert 'example_urdf' in grid_rbd.__all__
    for wrong in ('g1', 'iiwa14.urdf', '', '../iiwa14'):
        with pytest.raises(ValueError, match=r"'iiwa14', 'go2'") as raised:
            grid_rbd.example_urdf(wrong)
        assert repr(wrong) in str(raised.value)


def test_notices_carry_every_upstream_license_and_the_shipped_hashes():
    notices = (SHIPPED / 'THIRD_PARTY_LICENSES').read_text(encoding='utf-8')
    flat = ' '.join(notices.split())
    for line in (
            'Copyright (c) 2016-2022 HangZhou YuShu TECHNOLOGY CO.,LTD. ("Unitree Robotics")',
            'Copyright (c) 2015, Robert Krug & Todor Stoyanov, AASS Research Center, Orebro University, Sweden',
            'Copyright (c) 2016, Salvatore Virga - salvo.virga@tum.de, Marco Esposito - marco.esposito@tum.de '
            'Technische Universität München',
            'Robot Locomotion Group @ CSAIL',
            'https://github.com/unitreerobotics/unitree_ros', 'https://github.com/RobotLocomotion/drake',
            'https://github.com/SalvoVirga/iiwa_stack'):
        assert line in flat, line
    # the three notices the checkout keeps beside the iiwa meshes, verbatim
    drake = ROOT / 'grid_assets/robots/drake'
    for upstream in ('LICENSE.TXT', 'manipulation/models/iiwa_description/LICENSE.TXT',
                     'manipulation/models/iiwa_description/iiwa_stack.LICENSE.txt'):
        assert (drake / upstream).read_text(encoding='utf-8') in notices, upstream
    # two BSD-3-Clause texts with the non-endorsement clause, one BSD-2-Clause without it
    assert len(re.findall(r'Redistribution and use in source and binary forms', notices)) == 4
    assert len(re.findall(r'may\s+be\s+used\s+to\s+endorse\s+or\s+promote', notices)) == 3
    for name in MODELS:
        digest = hashlib.sha256((SHIPPED / f'{name}.urdf').read_bytes()).hexdigest()[:12]
        assert digest in notices, f'{name}.urdf changed; the notices state the hash of the upstream file'
        assert digest in (ROOT / 'grid_assets/robots/URDF_SOURCES.md').read_text()


def test_models_and_notices_are_packaged():
    pyproject = (ROOT / 'pyproject.toml').read_text()
    assert '"example_models/*.urdf", "example_models/THIRD_PARTY_LICENSES"' in pyproject
    assert 'bindings/grid_rbd/example_models/THIRD_PARTY_LICENSES' in next(
        line for line in pyproject.splitlines() if line.startswith('license-files'))
    manifest = (ROOT / 'MANIFEST.in').read_text()
    assert ('include bindings/grid_rbd/example_models/*.urdf '
            'bindings/grid_rbd/example_models/THIRD_PARTY_LICENSES') in manifest
    gate = (ROOT / 'tools/check_first_result_wheel.sh').read_text()
    for member in ('iiwa14.urdf', 'go2.urdf', 'THIRD_PARTY_LICENSES', *(Path(e).name for e in EXAMPLES)):
        assert member in gate, member


@pytest.mark.parametrize('example', EXAMPLES)
def test_first_result_scripts_are_short_and_use_the_accessor(example):
    text = (ROOT / example).read_text()
    assert len(text.splitlines()) < 25
    name = 'go2' if 'go2' in example else 'iiwa14'
    assert f'grid_rbd.load_robot(grid_rbd.example_urdf("{name}")' in text
    assert ('floating_base=True' in text) == (name == 'go2')
    assert 'forward_dynamics(q, qd, u)' in text and 'crba(q)' in text and 'nonlinear_effects(q, qd)' in text
    assert 'grid_assets' not in text and 'robot_urdf' not in text
    compile(text, example, 'exec')
