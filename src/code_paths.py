"""Opt-in, current-thread Python execution-path identifiers.

Identifiers describe observed Python opcode order, not symbolic KLEE paths.
They are comparable only for unchanged code on the same Python implementation
and version. Native-library internals and other threads are not observed.
"""

import functools
import hashlib
import inspect
import sys


def run_with_code_path(function, *args, **kwargs):
    """Return ``(function(*args, **kwargs), path_id)`` without recording values.

    Trace the function and Python helpers in its source file. Use a streaming
    digest so memory does not grow with loops. Refuse an existing debugger or
    coverage trace rather than silently replacing its instrumentation. Exceptions
    propagate unchanged, with tracing restored in all cases. SHA-256 is used as
    an identifier, not as a proof that two execution paths are identical.
    """
    if not inspect.isfunction(function) or (
        inspect.isgeneratorfunction(function)
        or inspect.iscoroutinefunction(function)
        or inspect.isasyncgenfunction(function)
    ):
        raise TypeError("Path tracing requires a synchronous Python function")
    previous = sys.gettrace()
    if previous is not None:
        raise RuntimeError("Automatic code paths cannot replace an active trace")

    source_file = function.__code__.co_filename
    digest = hashlib.sha256()
    digest.update(b"metaease-python-path-v1\0")
    digest.update(sys.implementation.name.encode("ascii"))
    digest.update(str(sys.version_info[:3]).encode("ascii"))
    identities = {}

    def trace(frame, event, arg):
        code = frame.f_code
        if code.co_filename != source_file:
            return None
        if event == "call":
            identity = identities.get(code)
            if identity is None:
                identity = hashlib.sha256(
                    code.co_code
                    + repr((code.co_name, code.co_firstlineno)).encode("utf-8")
                ).digest()
                identities[code] = identity
            digest.update(b"C" + identity)
            frame.f_trace_lines = False
            frame.f_trace_opcodes = True
        elif event == "opcode":
            digest.update(b"O" + frame.f_lasti.to_bytes(8, "big"))
        elif event == "return":
            digest.update(b"R")
        elif event == "exception":
            digest.update(b"E")
        return trace

    try:
        sys.settrace(trace)
        result = function(*args, **kwargs)
    finally:
        sys.settrace(previous)
    return result, "python-path-v1:" + digest.hexdigest()


def automatic_code_path(function):
    """Decorate a dict-returning heuristic, replacing its ``code_path_num``."""
    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        result, path_id = run_with_code_path(function, *args, **kwargs)
        if not isinstance(result, dict):
            raise TypeError("A decorated heuristic must return a dictionary")
        return {**result, "code_path_num": path_id}
    return wrapped
