"""TAC interpreter (Phase 3d): `aql run`.

It executes three-address code, not the AST, including the compiled runtime.aql. It is a
small machine like the native back end: a flat heap of cells (vectors/matrices are addresses),
an explicit stack of call frames (no Python recursion), and output produced only by `putc`.
"""
from __future__ import annotations

import subprocess

from .arith import BINARY, UNARY, wrap
from .ir import TacProgram

HEAP_CELLS = 4 * 1024 * 1024 * 1024 // 8    # SPEC §7a: 4 GB heap of 8-byte cells (the .exe commits it in chunks)
HEAP_START = 16                             # small addresses are never valid (0 is "null")
MAX_DEPTH = 100000                          # SPEC "Recursion limit": nested calls below main


class Frame:
    def __init__(self, fn_name: str, code: list, labels: dict[str, int], variables: dict, ret_to: object) -> None:
        self.fn_name = fn_name
        self.code = code
        self.labels = labels
        self.vars = variables
        self.ret_to = ret_to
        self.pc = 0


FLOAT_IN = {"fneg", "ftoi", "sqrt"}
INT_IN = {"ineg", "not", "itof"}


def check_operands(op: str, a1: object, a2: object, fn_name: str) -> None:
    """Debug check (tests): typed TAC ops must get exactly the right Python type, because the
    native back end will not convert silently like Python does."""
    if op in BINARY:
        want = float if op[0] == "f" else int
        ok = type(a1) is want and type(a2) is want
    elif op in UNARY:
        ok = type(a1) is (float if op in FLOAT_IN else int)
    elif op == "store":
        ok = type(a2) is float
    elif op == "storei":
        ok = type(a2) is int
    else:
        return
    assert ok, f"TAC type error in {fn_name}: {op} {a1!r} {a2!r}"


def heap_bytes(heap: list, s: int) -> bytes:
    """An Aql string (s+0 length, then 8 bytes per cell, little-endian) as Python bytes."""
    n = heap[s]
    cells = heap[s + 1:s + 1 + (n + 7) // 8]
    return b"".join(int(c).to_bytes(8, "little", signed=True) for c in cells)[:n]


def string_cells(data: bytes) -> list[int]:
    """The heap cells of a new string: its length, then 8 bytes per cell."""
    return [len(data)] + [int.from_bytes(data[w:w + 8].ljust(8, b"\0"), "little", signed=True)
                          for w in range(0, len(data), 8)]


def matmul_kernel(heap: list, a: int, b: int, q: int, r: int, k: int, c: int) -> None:
    """`call __mmk`: q[r,c] = a[r,k] @ b[k,c], each element summed in t order from 0.0, exactly like
    the triple loop it replaces (the .exe's rt_mmk computes the same bits)."""
    for i in range(r):
        for j in range(c):
            s = 0.0
            for t in range(k):
                s = s + float(heap[a + 2 + i * k + t]) * float(heap[b + 2 + t * c + j])
            heap[q + 2 + i * c + j] = s


def elementwise_kernel(heap: list, x: int, y: int, q: int, n: int, kind: int) -> None:
    """`call __ewk`: q[i] = x[i] (op) y[i] for kind = op, x[i] (op) y[0] for op + 4, y[0] (op) x[i]
    for op + 8 (op 0 + 1 - 2 * 3 /; cell addresses of the first elements). Each element is the same
    float operation as the TAC, so the .exe's rt_ewk (AVX) gives the same bits."""
    f = BINARY["f" + "+-*/"[kind % 4]]
    mode = kind // 4
    for i in range(n):
        a = float(heap[x + i])
        b = float(heap[y + (i if mode == 0 else 0)])
        heap[q + i] = f(b, a) if mode == 2 else f(a, b)


def run(prog: TacProgram, check_types: bool = False, argv: list[str] | None = None,
        program: str = "prog") -> tuple[bytes, int]:
    """Run `main`. Returns (everything printed, exit code). `argv` are the program's arguments;
    like a Windows process, the program sees them as one command line (parsed by args())."""
    cmdline = subprocess.list2cmdline([program] + list(argv or [])).encode("utf-8")
    labels: dict[str, dict[str, int]] = {}
    for name, fn in prog.functions.items():
        table: dict[str, int] = {}
        for i, ins in enumerate(fn.code):
            if ins.op == "label":
                table[ins.res] = i
        labels[name] = table

    out = bytearray()
    heap: list = [0] * HEAP_START
    main = prog.functions["main"]
    globals_: dict = {}
    frames = [Frame("main", main.code, labels["main"], globals_, None)]
    params: list = []

    while True:
        f = frames[-1]
        ins = f.code[f.pc]
        f.pc += 1
        op = ins.op
        a1 = ins.a1
        if isinstance(a1, str) and op != "call":
            a1 = globals_[a1[1:]] if a1[0] == "@" else f.vars[a1]
        a2 = ins.a2
        if isinstance(a2, str):
            a2 = globals_[a2[1:]] if a2[0] == "@" else f.vars[a2]
        if check_types:
            check_operands(op, a1, a2, f.fn_name)

        if op in BINARY:
            f.vars[ins.res] = BINARY[op](a1, a2)
        elif op == "=":
            f.vars[ins.res] = a1
        elif op == "iffalse":
            if a1 == 0:
                f.pc = f.labels[ins.res]
        elif op == "goto":
            f.pc = f.labels[ins.res]
        elif op == "label":
            pass
        elif op == "load":
            f.vars[ins.res] = float(heap[a1])
        elif op == "loadi":
            f.vars[ins.res] = int(heap[a1])
        elif op == "loadb":                               # one byte; byte address = cell * 8 + offset
            f.vars[ins.res] = (int(heap[a1 >> 3]) >> (8 * (a1 & 7))) & 255
        elif op == "storeb":
            shift = 8 * (a1 & 7)
            cell = int(heap[a1 >> 3]) & ~(255 << shift) | (a2 & 255) << shift
            heap[a1 >> 3] = wrap(cell)
        elif op == "store":
            heap[a1] = float(a2)
        elif op == "storei":
            heap[a1] = int(a2)
        elif op in UNARY:
            f.vars[ins.res] = UNARY[op](a1)
        elif op == "param":
            params.append(a1)
        elif op == "call" and ins.a1 == "__mmk":
            args = params[len(params) - 6:]
            del params[len(params) - 6:]
            matmul_kernel(heap, *args)
        elif op == "call" and ins.a1 == "__ewk":
            args = params[len(params) - 5:]
            del params[len(params) - 5:]
            elementwise_kernel(heap, *args)
        elif op == "call":
            if len(frames) > MAX_DEPTH:              # main + MAX_DEPTH calls already active
                out += b"runtime error: stack overflow\n"
                return bytes(out), 1
            fn = prog.functions[ins.a1]
            n = ins.a2
            args = params[len(params) - n:]
            del params[len(params) - n:]
            frames.append(Frame(fn.name, fn.code, labels[fn.name], dict(zip(fn.params, args)), ins.res))
        elif op == "return":
            frames.pop()
            if not frames:
                return bytes(out), 0
            if f.ret_to is not None:
                frames[-1].vars[f.ret_to] = a1
        elif op == "putc":
            out.append(a1 & 255)
        elif op == "alloc":
            addr = len(heap)
            if addr + a1 > HEAP_CELLS:
                out += b"runtime error: out of memory\n"
                return bytes(out), 1
            heap.extend([0] * a1)
            f.vars[ins.res] = addr
        elif op == "exit":
            return bytes(out), a1
        elif op in ("readf", "cmdline"):                 # a new string from a file / the command line
            data: bytes | None = cmdline
            if op == "readf":
                try:
                    with open(heap_bytes(heap, a1).decode("utf-8", "replace"), "rb") as fh:
                        data = fh.read()
                except OSError:
                    data = None
            if data is None:
                f.vars[ins.res] = -1
            elif len(heap) + 1 + (len(data) + 7) // 8 > HEAP_CELLS:
                out += b"runtime error: out of memory\n"
                return bytes(out), 1
            else:
                f.vars[ins.res] = len(heap)
                heap.extend(string_cells(data))
        elif op == "writef":
            try:
                with open(heap_bytes(heap, a1).decode("utf-8", "replace"), "wb") as fh:
                    fh.write(heap_bytes(heap, a2))
                f.vars[ins.res] = 0
            except OSError:
                f.vars[ins.res] = -1
        else:
            raise AssertionError(f"unknown TAC op {op} in {f.fn_name}")
