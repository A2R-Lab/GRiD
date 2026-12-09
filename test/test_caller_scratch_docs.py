"""The sizes a generated header documents for caller-owned buffers are the sizes its own wrappers carve.

CPU-only, on generated text. A native caller that composes a device function
or an inner allocates what the parameter documentation states. The checks read
that documentation back from the header and compare it with three things the
same header contains: its constants, the shared-arena layouts of the functions
that call the documented one, and the size helpers the documentation names.

The follower chain has four bodies on one coordinate (five on seven with a
floating base), so a size printed per coordinate where the code indexes per
body cannot agree with the carve. test_inner_scratch_covers_callee.py checks
the carves against what the callee writes; this file checks the documentation
against the carves.
"""
import collections
import contextlib
import io
import re

import pytest

from URDFParser import URDFParser
from grid_assets import robot_urdf
from grid_codegen import GRiDCodeGenerator
from grid_codegen._interface_index import PLACEHOLDER, interface_index
from test.cuda_equivalents.mimic_scratch_model import write_follower_chain

FIXTURES = [('follower_chain', False), ('follower_chain', True), ('iiwa14', False), ('go2', True)]

_CONSTANT = re.compile(r'^\s*const int (NUM_\w+) = (\d+);')
_DEFINITION = re.compile(r'^\s*(?:(?:__host__|__device__|__global__|inline|static|__forceinline__)\s+)*'
                         r'(?:void|T|int|bool|size_t)\s+\*?(\w+)\s*\((.*)\)\s*\{\s*$')
_PARAM = re.compile(r'^\s*\* @param (\w+)\s+(.*)$')
_ARENA_REGION = re.compile(r'^\s*//\s+\w+ (\w+)\[([^\]]*)\]')
_CALL = re.compile(r'\b(\w+)\s*(?:<([^;()]*)>)?\(')
_TEMPLATE = re.compile(r'^\s*template\s*<(.*)>\s*$')
_SIZE = re.compile(r'(?:of size:?|size:?|length)\s+([^;()]*?)(?:\s+where\b|\s+when\b|\s*[;(]|$)')
_HELPER_DOC = re.compile(r'size (\w+_BYTES)<T, (\w+)>\(\)(?: bytes)? \(= (\d+)(?: elements of T|\*sizeof\(T\))? '
                         r'when (!?)(\w+), else (\d+)\)')
_HELPER_NAMED = re.compile(r'(\w+_BYTES)<T, (\w+)>\(\)')
_HELPER = re.compile(r'template <typename T, bool (\w+) = \w+> __host__ __device__ constexpr size_t (\w+)\(\) '
                     r'\{ return (.*); \}')
_TIER_DOC = re.compile(r'size (\w+_BYTES)<T, RESOURCE_TIER>\(\) bytes \(= 0 at TIER_SHARED, (\d+)\*sizeof\(T\) at TIER_LITE\+\)')
_TIER_HELPER = re.compile(r'constexpr size_t (\w+)\(\) \{ return \(TIER == TIER_SHARED\) \? static_cast<size_t>\(0\) : '
                          r'sizeof\(T\) \* static_cast<size_t>\((\d+)\); \}')
_ALTERNATIVES = re.compile(r'size (\d+) when (\w+), (\d+) when !(\w+)')


def _generate(name, floating, directory):
    path = write_follower_chain(directory) if name == 'follower_chain' else robot_urdf(name)
    with contextlib.redirect_stdout(io.StringIO()):
        robot = URDFParser().parse(str(path), floating_base=floating)
        generator = GRiDCodeGenerator(robot)
        generator.gen_all_code(emit_plant=True, output_path=str(directory / 'grid.cuh'))
    return robot, generator, (directory / 'grid.cuh').read_text()


@pytest.fixture(scope='module', params=FIXTURES, ids=lambda f: f[0] + ('_floating' if f[1] else '_fixed'))
def generated(request, tmp_path_factory):
    name, floating = request.param
    robot, generator, header = _generate(name, floating, tmp_path_factory.mktemp(name))
    return collections.namedtuple('Generated', 'name floating robot generator header functions constants')(
        name, floating, robot, generator, header, _functions(header), _constants(header))


def _split_arguments(text):
    parts, depth, current = [], 0, ''
    for character in text:
        depth += character in '(<['
        depth -= character in ')>]'
        if character == ',' and depth == 0:
            parts.append(current.strip())
            current = ''
        else:
            current += character
    if current.strip():
        parts.append(current.strip())
    return parts


def _constants(header):
    values = {}
    for line in header.split('\n'):
        match = _CONSTANT.match(line)
        if match:
            values.setdefault(match.group(1), int(match.group(2)))
    values.update(NUM_EE=values['NUM_EES'], NV=values['NUM_VEL'], NB=values['NUM_BODIES'], nv=values['NUM_VEL'])
    return values


class _Function:
    def __init__(self, name, parameters, documentation, line):
        self.name, self.parameters, self.documentation, self.line = name, parameters, documentation, line
        self.carves = collections.defaultdict(set)
        self.body = []


def _functions(header):
    """GRiD's own definitions: documented parameters, arena carves and body lines.

    The vendored linear-algebra block has its own documentation conventions
    and no arenas; it is skipped."""
    lines = header[max(header.find('} // namespace glass'), 0):].split('\n')
    functions, pending, template, index = [], {}, {}, 0
    while index < len(lines):
        line = lines[index]
        templated = _TEMPLATE.match(line)
        if templated:
            # {parameter name: (position, default or None)}
            template = {}
            for position, parameter in enumerate(_split_arguments(templated.group(1))):
                declared, _, default = parameter.partition('=')
                template[declared.split()[-1]] = (position, default.strip() or None)
        if line.strip().startswith('/**'):
            pending = {}
            while '*/' not in lines[index]:
                match = _PARAM.match(lines[index])
                if match:
                    pending[match.group(1)] = match.group(2)
                index += 1
            index += 1
            continue
        match = _DEFINITION.match(line)
        if not match:
            index += 1
            continue
        parameters = [re.sub(r'\s*=.*$', '', argument).split()[-1].lstrip('*&')
                      for argument in _split_arguments(match.group(2))]
        function = _Function(match.group(1), parameters, pending, index + 1)
        function.template = template
        functions.append(function)
        pending, template, depth, arena = {}, {}, line.count('{') - line.count('}'), {}
        index += 1
        while index < len(lines) and depth > 0:
            body = lines[index]
            if '// GRID shared arena layout' in body:
                arena = {}
            region = _ARENA_REGION.match(body)
            if region and region.group(2).isdigit():
                function.carves[region.group(1)].add(int(region.group(2)))
                arena[region.group(1)] = int(region.group(2))
            if not body.strip().startswith('//'):
                function.body.append((body.strip(), arena))
                depth += body.count('{') - body.count('}')
            index += 1
    assert len(functions) > 150, 'the definition scan found too little; the emitter changed'
    return functions


def _documented_size(text, constants):
    """(symbolic value or None, stated number or None) of one parameter description."""
    match = _SIZE.search(text)
    if not match:
        return None, None
    expression = match.group(1).strip()
    symbolic, _, number = expression.rpartition('=') if '=' in expression else (expression, '', '')
    symbolic, number = symbolic.strip(), number.strip()
    stated = int(number) if number.isdigit() else None
    if symbolic.isdigit():
        return None, int(symbolic)
    value = None
    if symbolic and re.fullmatch(r'[\w\s*+()-]+', symbolic):
        try:
            value = eval(symbolic, {'__builtins__': {}}, dict(constants))  # noqa: S307 (generated text, names only)
        except (NameError, SyntaxError, TypeError):
            value = None
    return value, stated


def _sizes(generated):
    """{(function line, parameter): documented element count} for pointer parameters."""
    sizes = {}
    for function in generated.functions:
        for parameter, text in function.documentation.items():
            if not parameter.startswith(('s_', 'd_')):
                continue
            symbolic, stated = _documented_size(text, generated.constants)
            value = stated if stated is not None else symbolic
            if value is not None:
                sizes[(function.line, parameter)] = value
    return sizes


def _pool_sizes(text):
    """(placement flag, {True: count, False: count}) of a scratch-pool description
    that depends on a placement, or None."""
    match = _HELPER_DOC.search(text)
    if match:
        first, other = int(match.group(3)), int(match.group(6))
        return match.group(5), ({True: other, False: first} if match.group(4) else {True: first, False: other})
    match = _ALTERNATIVES.search(text)
    if match:
        return match.group(2), {True: int(match.group(1)), False: int(match.group(3))}
    return None


def _required_pool(callee, pool, template_arguments):
    """The count ``callee`` needs for the placement a call selects, or the smaller
    of the two when the call computes the placement."""
    flag, counts = pool
    if flag is None:
        return counts[True]
    position, default = callee.template.get(flag, (None, None))
    chosen = template_arguments[position] if position is not None and position < len(template_arguments) else default
    return counts[chosen == 'true'] if chosen in ('true', 'false') else min(counts.values())


def _calls(generated):
    """Yield (caller, callee, callee parameter, argument, arena, template arguments)
    for each call between scanned functions.

    arena is the layout in force at the call: the last one the caller carved
    before it. A function with one arena per resource tier is compared tier by tier."""
    by_name = collections.defaultdict(list)
    for function in generated.functions:
        by_name[function.name].append(function)
    for caller in generated.functions:
        for statement, arena in caller.body:
            for match in _CALL.finditer(statement):
                if match.group(1) not in by_name:
                    continue
                end, depth = match.end(), 1
                while end < len(statement) and depth:
                    depth += (statement[end] == '(') - (statement[end] == ')')
                    end += 1
                arguments = _split_arguments(statement[match.end():end - 1])
                chosen = [re.sub(r'/\*.*?\*/', '', a).strip() for a in _split_arguments(match.group(2) or '')]
                for callee in by_name[match.group(1)]:
                    if len(callee.parameters) == len(arguments):
                        for parameter, argument in zip(callee.parameters, arguments):
                            yield caller, callee, parameter, argument, arena, chosen


def test_symbolic_sizes_agree_with_the_headers_constants(generated):
    """`size 18*NUM_BODIES = 72` must hold with the NUM_BODIES the header defines.

    The header's NUM_JOINTS is its coordinate count, so a per-body size
    labelled with it is wrong on any robot with followers."""
    checked, wrong = 0, []
    for function in generated.functions:
        for parameter, text in function.documentation.items():
            if not parameter.startswith(('s_', 'd_')):
                continue
            symbolic, stated = _documented_size(text, generated.constants)
            if symbolic is not None and stated is not None:
                checked += 1
                if symbolic != stated:
                    wrong.append(f'{function.name}.{parameter}: "{text}" evaluates to {symbolic}')
    assert checked > 20, 'too few symbolic sizes parsed; the documentation format changed'
    assert not wrong, '\n'.join(wrong)


def test_documented_bands_equal_the_callers_carves(generated):
    """A named band a wrapper carves and hands over has the size the callee documents.

    Fixed base: equal, for every caller. Floating base: a device function's
    documentation equals its kernel's carve; an inner states what it indexes
    (per body) and the wrappers, which carry a per-coordinate band there, must
    not carve less."""
    sizes, checked, wrong = _sizes(generated), collections.Counter(), []
    for caller, callee, parameter, argument, arena, _ in _calls(generated):
        documented = sizes.get((callee.line, parameter))
        if documented is None or parameter == 's_temp' or argument == 's_temp':
            continue
        exact = not generated.floating or '_device' in callee.name
        if argument in arena:
            carved = arena[argument]
            checked[(callee.name, parameter)] += 1
            if carved != documented if exact else carved < documented:
                wrong.append(f'{caller.name} carves {argument}[{carved}] for {callee.name}.{parameter}, '
                             f'documented {documented}')
        elif (caller.line, argument) in sizes:
            checked[(callee.name, parameter)] += 1
            if sizes[(caller.line, argument)] < documented:
                wrong.append(f'{caller.name}.{argument} documents {sizes[(caller.line, argument)]} and passes it to '
                             f'{callee.name}.{parameter}, documented {documented}')
    for function in ('forward_dynamics_gradient_device', 'forward_dynamics_gradient_device_qdd',
                     'inverse_dynamics_gradient_device', 'inverse_dynamics_gradient_device_qdd',
                     'inverse_dynamics_inner', 'inverse_dynamics_inner_vaf'):
        assert checked[(function, 's_vaf')], f'no caller carve was compared with {function}.s_vaf'
    assert not wrong, '\n'.join(sorted(set(wrong)))


@pytest.mark.parametrize('floating', [False, True], ids=['fixed', 'floating'])
def test_gradient_device_vaf_band_is_documented_per_body(tmp_path, floating):
    """The reviewed case: one coordinate, four bodies, 72 scalars carved and 18 documented."""
    robot, generator, header = _generate('follower_chain', floating, tmp_path)
    generated = collections.namedtuple('Generated', 'floating functions constants')(
        floating, _functions(header), _constants(header))
    bodies = robot.get_num_bodies()
    assert generator.robot_has_mimic_joints() and (floating or bodies > robot.get_num_vel())
    assert floating or 18 * bodies == 72
    sizes, seen = _sizes(generated), 0
    for function in generated.functions:
        if re.fullmatch(r'(forward|inverse)_dynamics_gradient_device(_qdd)?', function.name):
            seen += 1
            assert sizes[(function.line, 's_vaf')] == 18 * bodies, function.name
            assert 'NUM_JOINTS' not in function.documentation['s_vaf']
    assert seen == 4
    for function in generated.functions:
        if re.fullmatch(r'(forward|inverse)_dynamics_gradient_kernel', function.name):
            assert function.carves['s_vaf'] == {18 * bodies}, function.name


def test_documented_scratch_pools_match_the_carves(generated):
    """A caller never carves a scratch pool smaller than the callee documents, and the
    pool one of an algorithm's own wrappers carves is exactly a documented size."""
    sizes, wrong, exact = _sizes(generated), [], collections.defaultdict(set)
    documented_pools = {}
    for function in generated.functions:
        text = function.documentation.get('s_temp')
        if text is None:
            continue
        pool = _pool_sizes(text)
        if pool is None and (function.line, 's_temp') in sizes:
            pool = (None, {True: sizes[(function.line, 's_temp')]})
        if pool:
            documented_pools[function.line] = pool
    assert len(documented_pools) > 15, 'too few scratch-pool sizes parsed; the documentation format changed'
    for caller, callee, parameter, argument, arena, chosen in _calls(generated):
        if parameter != 's_temp' or argument != 's_temp' or callee.line not in documented_pools:
            continue
        pool = documented_pools[callee.line]
        required = _required_pool(callee, pool, chosen)
        if 's_temp' in arena:
            carved = arena['s_temp']
            if carved < required:
                wrong.append(f'{caller.name} carves s_temp[{carved}] for {callee.name}<{", ".join(chosen)}>, '
                             f'documented {required}')
            stem = re.sub(r'_inner(_\w+)?$', '', callee.name)
            if re.fullmatch(re.escape(stem) + r'_(device|kernel)', caller.name):
                exact[(callee.name, callee.line)].add(carved)
        elif caller.line in documented_pools and max(documented_pools[caller.line][1].values()) < required:
            wrong.append(f'{caller.name} documents s_temp {documented_pools[caller.line][1]} and passes it to '
                         f'{callee.name}<{", ".join(chosen)}>, documented {required}')
    assert len(exact) > 8, 'too few algorithms were matched with their own wrappers'
    for (name, line), carved in exact.items():
        documented = set(documented_pools[line][1].values())
        if not carved & documented:
            wrong.append(f'{name} documents s_temp {sorted(documented)}; its own wrappers carve {sorted(carved)}')
    assert not wrong, '\n'.join(sorted(set(wrong)))


def test_sizes_quoted_beside_a_size_helper_are_the_helpers_values(generated):
    """`size X_BYTES<T, FLAG>() (= A elements of T when FLAG, else B)` is what X_BYTES returns."""
    helpers = {}
    for line in generated.header.split('\n'):
        match = _HELPER.search(line)
        if match:
            flag, name, body = match.groups()
            body = body.replace('sizeof(T)', '1').replace('static_cast<size_t>', '')
            body = re.sub(r'\((\w+) \? (\d+) : (\d+)\)', r'(\2 if \1 else \3)', body)
            ternary = re.fullmatch(r'(\w+) \? (.+) : (.+)', body)
            if ternary:
                body = f'(({ternary.group(2)}) if {ternary.group(1)} else ({ternary.group(3)}))'
            helpers[name] = (flag, body)
    tiered = dict(_TIER_HELPER.findall(generated.header))
    checked = 0
    for function in generated.functions:
        for parameter, text in function.documentation.items():
            named = _HELPER_NAMED.search(text)
            if not named or '(=' not in text:
                continue
            tier = _TIER_DOC.search(text)
            if tier:
                assert tiered.get(tier.group(1)) == tier.group(2), (function.name, parameter, text)
                checked += 1
                continue
            match = _HELPER_DOC.search(text)
            assert match, f'{function.name}.{parameter}: "{text}" quotes a size beside a helper in an unknown form'
            name, flag, first, negated, when, other = match.groups()
            assert name in helpers, f'{function.name}.{parameter} names {name}, which the header does not define'
            helper_flag, body = helpers[name]
            assert flag == when == helper_flag, (function.name, parameter, flag, when, helper_flag)
            when_true, when_false = (int(other), int(first)) if negated else (int(first), int(other))
            assert eval(body, {'__builtins__': {}}, {flag: True}) == when_true, (function.name, parameter)  # noqa: S307
            assert eval(body, {'__builtins__': {}}, {flag: False}) == when_false, (function.name, parameter)  # noqa: S307
            checked += 1
    assert checked >= 6, 'too few helper-backed sizes parsed; the documentation format changed'


def test_interface_index_lists_the_emitted_definitions(generated):
    """The index at the top of the header is built from the definitions below it."""
    header = generated.header
    assert PLACEHOLDER not in header
    preamble = header[:header.index('*/')]
    entries = interface_index(header)
    assert len(entries) > 100
    # Text tools find a definition by `void name(` under a `template <` line
    # (grid_rbd._compile.mjx_signature_flags); the index must not look like one.
    assert not re.search(r'\bvoid \w+\(', preamble) and 'template <' not in preamble
    flattened = ''.join(header[header.index('*/'):].split())
    for entry in entries:
        assert entry in preamble, entry
        call, returned = entry.split(None, 1)[1].split('  [<')[0].rsplit(' -> ', 1)
        definition = ''.join((returned + call).split())
        assert definition in flattened, f'the index lists a signature the header does not define: {entry}'
    minv = [entry for entry in entries if ' minv_inner(' in entry]
    assert len(minv) == 1 and 's_F' not in minv[0]
    assert minv[0].split(' -> ')[0].endswith('T *s_temp, T *d_workspace)')
    kernels = {function.name for function in generated.functions if function.name.endswith('_kernel')}
    listed = set(re.findall(r'(\w+_kernel)\(', preamble))
    assert kernels and kernels <= listed, sorted(kernels - listed)
