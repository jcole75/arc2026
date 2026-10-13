#!/usr/bin/env python3
"""CPU-only, fail-closed Linux sandbox worker for program_arm.

The parent supplies only a program and one input, never expected outputs. All
imports are preloaded before a seccomp syscall allowlist closes file, network,
and process creation access. This file is executed in a fresh interpreter for
every input; it is not imported into inference workers.
"""

import ast
import builtins
import ctypes
import errno
import importlib
import json
import math
import os
import resource
import sys
import types


MODULES = (
    "math",
    "cmath",
    "collections",
    "collections.abc",
    "itertools",
    "functools",
    "operator",
    "copy",
    "heapq",
    "bisect",
    "statistics",
    "fractions",
    "decimal",
    "re",
    "string",
    "typing",
    "enum",
    "dataclasses",
    "array",
    "numbers",
    "__future__",
)
SAFE_BUILTINS = (  # noqa: SIM905
    "abs all any ascii bin bool bytearray bytes callable chr classmethod complex "
    "dict divmod enumerate filter float format frozenset hash hex int isinstance "
    "issubclass iter len list map max memoryview min next object oct ord pow property "
    "range repr reversed round set slice sorted staticmethod str sum super tuple type zip "
    "__build_class__ BaseException Exception ArithmeticError AssertionError IndexError "
    "KeyError LookupError MemoryError NotImplementedError OverflowError RuntimeError "
    "StopIteration TypeError ValueError ZeroDivisionError"
).split()


def check_program(program):
    if not isinstance(program, str) or len(program) > 200_000:
        raise ValueError("Missing program or program exceeds 200,000 characters")
    tree = ast.parse(program)
    transforms = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "transform"]
    if len(transforms) != 1:
        raise ValueError("Require exactly one top-level synchronous transform(grid)")
    fn = transforms[0]
    if (
        len(fn.args.posonlyargs) + len(fn.args.args) != 1
        or fn.args.vararg
        or fn.args.kwarg
        or fn.args.kwonlyargs
        or fn.decorator_list
    ):
        raise ValueError("transform must accept exactly one argument, without decorators")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module]
            if getattr(node, "level", 0) or any(name not in MODULES for name in names):
                raise ValueError("Only the documented computation-only standard library imports are allowed")
            if isinstance(node, ast.ImportFrom) and any(a.name.startswith("_") for a in node.names):
                raise ValueError("Private imports are unavailable")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ValueError("Private attribute access is unavailable")
    return compile(tree, "<generated-transform>", "exec")


def restrict_syscalls():
    """Allow computation and writes to the two result pipes; deny all else."""
    # libseccomp resolves names for both x86_64 (workstation) and aarch64 (GH200).
    sec = ctypes.CDLL("libseccomp.so.2", use_errno=True)
    libc = ctypes.CDLL(None, use_errno=True)
    sec.seccomp_init.argtypes = [ctypes.c_uint32]
    sec.seccomp_init.restype = ctypes.c_void_p
    sec.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    sec.seccomp_syscall_resolve_name.restype = ctypes.c_int
    sec.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    sec.seccomp_rule_add.restype = ctypes.c_int
    sec.seccomp_load.argtypes = [ctypes.c_void_p]
    sec.seccomp_load.restype = ctypes.c_int
    sec.seccomp_release.argtypes = [ctypes.c_void_p]

    class ArgCompare(ctypes.Structure):
        _fields_ = [  # noqa: RUF012
            ("arg", ctypes.c_uint),
            ("op", ctypes.c_int),
            ("datum_a", ctypes.c_uint64),
            ("datum_b", ctypes.c_uint64),
        ]

    sec.seccomp_rule_add_array.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_uint,
        ctypes.POINTER(ArgCompare),
    ]
    sec.seccomp_rule_add_array.restype = ctypes.c_int
    allow = 0x7FFF0000
    ctx = sec.seccomp_init(0x00050000 | errno.EPERM)
    if not ctx:
        raise RuntimeError("seccomp_init failed")
    try:
        for name in (
            "exit",
            "exit_group",
            "brk",
            "mmap",
            "mmap2",
            "munmap",
            "mremap",
            "mprotect",
            "madvise",
            "futex",
            "futex_time64",
            "rt_sigaction",
            "rt_sigprocmask",
            "rt_sigreturn",
            "sigaltstack",
            "sched_yield",
            "clock_gettime",
            "clock_gettime64",
            "getpid",
            "gettid",
            "getuid",
            "geteuid",
            "getgid",
            "getegid",
            "restart_syscall",
            "close",
            "fstat",
            "fstat64",
            "newfstatat",
            "getrusage",
        ):
            number = sec.seccomp_syscall_resolve_name(name.encode())
            if number >= 0 and sec.seccomp_rule_add(ctx, allow, number, 0) != 0:
                raise RuntimeError("Cannot allow syscall " + name)
        for name in ("write", "writev"):
            number = sec.seccomp_syscall_resolve_name(name.encode())
            for fd in (1, 2):
                compare = ArgCompare(0, 4, fd, 0)  # SCMP_CMP_EQ on argument 0.
                if sec.seccomp_rule_add_array(ctx, allow, number, 1, ctypes.byref(compare)) != 0:
                    raise RuntimeError("Cannot constrain output pipe writes")
        if libc.prctl(38, 1, 0, 0, 0) != 0:  # PR_SET_NO_NEW_PRIVS
            raise RuntimeError("PR_SET_NO_NEW_PRIVS failed")
        if sec.seccomp_load(ctx) != 0:
            raise RuntimeError("seccomp_load failed")
    finally:
        sec.seccomp_release(ctx)


def probe_policy():
    """Exercise the OS policy with trusted references, independently of AST checks."""
    import socket

    tests = {
        "file_read": lambda: os.open("/etc/passwd", os.O_RDONLY),
        "file_write": lambda: os.open("/tmp/program-arm-policy-probe", os.O_CREAT | os.O_WRONLY, 0o600),
        "network": socket.socket,
        "fork": os.fork,
    }
    restrict_syscalls()
    results = {}
    for name, operation in tests.items():
        try:
            operation()
        except OSError as exc:
            results[name] = exc.errno == errno.EPERM
        else:
            results[name] = False
    return results


def main():
    # This subprocess has a minimal environment and no inherited non-stdio FDs.
    payload = json.load(sys.stdin)
    sys.stdin.close()
    memory = int(payload.get("memory_mb", 512)) * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
    cpu = max(1, math.ceil(float(payload.get("timeout", 10))))
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 1))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
    if payload.get("probe"):
        print(json.dumps({"probe": probe_policy()}), flush=True)
        return
    try:
        code = check_program(payload.get("program"))
        for name in MODULES:
            importlib.import_module(name)
    except BaseException as exc:
        print(
            json.dumps({"exception": type(exc).__name__ + ": " + str(exc)[:1000], "error_kind": "program_rejected"}),
            flush=True,
        )
        return

    real_import = builtins.__import__

    def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name not in MODULES or level or any(n.startswith("_") for n in (fromlist or ())):
            raise ImportError("Unavailable import: " + name)
        return real_import(name, globals, locals, fromlist, 0)

    module = types.ModuleType("generated_transform")
    sys.modules[module.__name__] = module
    scope = module.__dict__
    scope["__builtins__"] = {name: getattr(builtins, name) for name in SAFE_BUILTINS}
    scope["__builtins__"]["__import__"] = safe_import
    try:
        restrict_syscalls()
    except BaseException as exc:
        print(
            json.dumps({"exception": "SandboxUnavailable: " + str(exc)[:1000], "error_kind": "sandbox_unavailable"}),
            flush=True,
        )
        return
    try:
        exec(code, scope)
        result = scope["transform"](payload["input"])
        if (
            not isinstance(result, list)
            or not 1 <= len(result) <= 30
            or any(not isinstance(row, list) or not 1 <= len(row) <= 30 for row in result)
            or len({len(row) for row in result}) != 1
            or any(type(cell) is not int or not 0 <= cell <= 9 for row in result for cell in row)
        ):
            raise ValueError("transform must return a rectangular 1..30 grid of integer colors 0..9")
        response = {"grid": result, "sandbox": "linux-seccomp-allowlist"}
    except BaseException as exc:
        response = {
            "exception": type(exc).__name__ + ": " + str(exc)[:1000],
            "error_kind": "execution",
            "sandbox": "linux-seccomp-allowlist",
        }
    print(json.dumps(response), flush=True)


if __name__ == "__main__":
    main()
