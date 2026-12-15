"""Resolve the emitter's local C++ variable names at a device-call site."""


def call_arguments(overrides, *names, **defaults):
    """Map each existing <slot>_name key to its default C++ expression.

    Most slots use the slot name itself. An alias, null buffer or template
    flag supplies its expression explicitly. Keep extra overrides available
    for the composition's downstream helper.
    """
    result = {name + "_name": name for name in names}
    result.update((name + "_name", expr) for name, expr in defaults.items())
    if overrides is not None:
        result.update(overrides)
    return result


def ordered_arguments(values, *slots):
    """Render one ordered span of a CUDA call, preserving the caller's aliases."""
    return ", ".join(values[slot + "_name"] for slot in slots)
