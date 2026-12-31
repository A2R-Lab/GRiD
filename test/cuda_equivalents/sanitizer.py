"""Compute Sanitizer command line and verdict shared by the CUDA tests.

Memcheck pads every allocation by 4 KiB. Without padding, a short overrun that lands in a neighbouring
allocation is a valid access and is not reported. A log without the tool's own clean summary is a failure.
Padding cannot see an overrun that stays inside one pooled allocation, so callers compare values as well."""
import shutil

ERROR_EXIT_CODE = 86
MEMCHECK_PADDING = 4096


def sanitizer_command(tool="memcheck"):
    sanitizer = shutil.which("compute-sanitizer")
    assert sanitizer, "CUDA acceptance requires compute-sanitizer on the capable box"
    padding = ["--padding", str(MEMCHECK_PADDING)] if tool == "memcheck" else []
    return [sanitizer, "--tool", tool, *padding, "--error-exitcode", str(ERROR_EXIT_CODE)]


def clean_summary(tool="memcheck"):
    return ("RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)" if tool == "racecheck"
            else "ERROR SUMMARY: 0 errors")
