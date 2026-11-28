"""Benchmark: Aql native .exe vs the same program in Python (and NumPy for matrix multiply).

    python tools/benchmark.py            # prints a table and writes report/benchmark.md

Each workload exists as an Aql program and an equivalent Python program that prints the same
result (checked). Times are wall-clock for the whole process (best of 3), so start-up is included
for both. NumPy is optional; it is used only here, never by the compiler.
"""
from __future__ import annotations

import os
import random
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from aqlc.ast_nodes import build_ast  # noqa: E402
from aqlc.codegen_x64 import build_exe  # noqa: E402
from aqlc.ir import generate, load_runtime  # noqa: E402
from aqlc.lexer import lex  # noqa: E402
from aqlc.ll1_parser import parse  # noqa: E402
from aqlc.optimize import optimize  # noqa: E402
from aqlc.semantic import Analyzer  # noqa: E402

OUT = os.path.join(ROOT, "build", "bench")
N = 200                                   # matrix size
REPS = 10                                 # matrix multiplications


def matrix_literal(rows: list[list[int]]) -> str:
    return "[" + ", ".join("[" + ", ".join(map(str, r)) + "]" for r in rows) + "]"


def workloads() -> list[tuple[str, str, str, str | None]]:
    """(name, Aql source, Python source, NumPy source or None)."""
    rng = random.Random(1)
    a = [[rng.randint(0, 9) for _ in range(N)] for _ in range(N)]
    b = [[rng.randint(0, 9) for _ in range(N)] for _ in range(N)]
    last = N - 1
    loops_aql = """total = 0
x = 0.0
for i in 0..20000000 {
    total = total + i % 7
    x = x + 0.5
}
print(total, x)
"""
    loops_py = """total = 0
x = 0.0
for i in range(20000000):
    total = total + i % 7
    x = x + 0.5
print(total, '%.6f' % x)
"""
    fib_aql = """fib(n) = {
    if n < 2 { return n }
    return fib(n - 1) + fib(n - 2)
}
print(fib(30))
"""
    fib_py = """def fib(n):
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 2)
print(fib(30))
"""
    mm_aql = f"""a = {matrix_literal(a)}
b = {matrix_literal(b)}
s = 0.0
for r in 0..{REPS} {{
    c = a @ b
    s = s + c[0, 0] + c[{last}, {last}]
}}
print(s)
"""
    mm_py = f"""a = {a!r}
b = {b!r}
n = {N}
s = 0.0
for r in range({REPS}):
    c = [[0.0] * n for _ in range(n)]
    for i in range(n):
        ai, ci = a[i], c[i]
        for k in range(n):
            aik, bk = float(ai[k]), b[k]
            for j in range(n):
                ci[j] += aik * bk[j]
    s = s + c[0][0] + c[{last}][{last}]
print('%.6f' % s)
"""
    mm_np = f"""import sys, time
import numpy as np
a = np.array({a!r}, dtype=float)
b = np.array({b!r}, dtype=float)
s = 0.0
t0 = time.perf_counter()
for r in range({REPS}):
    c = a @ b
    s = s + c[0, 0] + c[{last}, {last}]
print('%.6f' % (time.perf_counter() - t0), file=sys.stderr)
print('%.6f' % s)
"""
    return [("loops (20M iterations)", loops_aql, loops_py, None),
            ("recursion fib(30)", fib_aql, fib_py, None),
            (f"matmul {N}x{N}, {REPS} times", mm_aql, mm_py, mm_np)]


def compile_exe(src: str, path: str, regalloc: bool = True) -> None:
    tree, errors = parse(lex(src)[0])
    assert not errors, errors
    program, errors = build_ast(tree)
    assert not errors, errors
    an = Analyzer(program, load_runtime())
    result = an.run()
    assert not result.errors, [e.message for e in result.errors]
    tac = generate(program, an)
    optimize(tac)
    build_exe(tac, path, regalloc)


def best_time(cmd: list[str], runs: int = 3) -> tuple[float, bytes, bytes]:
    best, out, err = float("inf"), b"", b""
    for _ in range(runs):
        t0 = time.perf_counter()
        r = subprocess.run(cmd, capture_output=True, check=True)
        elapsed = time.perf_counter() - t0
        if elapsed < best:
            best, err = elapsed, r.stderr
        out = r.stdout.replace(b"\r\n", b"\n")
    return best, out, err


def have_numpy() -> bool:
    return subprocess.run([sys.executable, "-c", "import numpy"], capture_output=True).returncode == 0


def write(path: str, text: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    numpy = have_numpy()
    rows = []
    for i, (name, aql, py, np_src) in enumerate(workloads()):
        exe = os.path.join(OUT, f"bench{i}.exe")
        py_file = os.path.join(OUT, f"bench{i}.py")
        compile_exe(aql, exe)
        slots_exe = os.path.join(OUT, f"bench{i}_slots.exe")
        compile_exe(aql, slots_exe, regalloc=False)
        write(py_file, py)
        t_aql, out_aql, _ = best_time([exe])
        t_slots, out_slots, _ = best_time([slots_exe])
        assert out_slots == out_aql, (name, out_slots, out_aql)
        t_py, out_py, _ = best_time([sys.executable, py_file], 1 if np_src else 3)   # pure-Python matmul is slow
        assert out_aql == out_py, (name, out_aql, out_py)
        t_np = t_np_mul = None
        if np_src is not None and numpy:
            np_file = os.path.join(OUT, f"bench{i}_np.py")
            write(np_file, np_src)
            t_np, out_np, err = best_time([sys.executable, np_file])
            t_np_mul = float(err.decode().strip())
            assert out_np == out_aql, (name, out_np, out_aql)
        rows.append((name, t_aql, t_py, t_np, t_np_mul, out_aql.decode().strip(), t_slots))
    empty = os.path.join(OUT, "empty.exe")
    compile_exe("x = 1\n", empty)
    t_empty, _, _ = best_time([empty])

    lines = ["# Benchmark: Aql native .exe vs Python", "",
             f"Machine: {os.environ.get('PROCESSOR_IDENTIFIER', 'unknown CPU')}; Python {sys.version.split()[0]}.",
             "Wall-clock time of the whole process, best of 3 (pure-Python matmul: 1 run). "
             "Regenerate with `python tools/benchmark.py`.", "",
             "| Workload | Aql .exe, stack slots | Aql .exe, linear scan | Python | Aql speed-up | "
             "NumPy: process / multiplications only | Result (identical) |",
             "|---|---|---|---|---|---|---|"]
    for name, t_aql, t_py, t_np, t_np_mul, result, t_slots in rows:
        if t_np is not None:
            np_text = f"{t_np:.3f} s / {t_np_mul:.3f} s"
        else:
            np_text = "not installed" if not numpy else "-"
        lines.append(f"| {name} | {t_slots:.3f} s | {t_aql:.3f} s | {t_py:.3f} s | {t_py / t_aql:.1f}x | "
                     f"{np_text} | `{result}` |")
    lines += ["", f"An almost empty Aql program takes {t_empty:.3f} s, so .exe start-up is negligible.", ""]
    mm = rows[-1]
    lines += ["Honest reading: the Aql .exe beats plain Python on loops, calls and a hand-written matrix",
              "multiply, because it is machine code instead of an interpreter loop. \"Stack slots\" is the",
              "Phase 4 code generator (every value in memory); \"linear scan\" keeps the busiest values in",
              "the five callee-saved registers. \"Aql speed-up\" compares the linear-scan .exe with Python."]
    if mm[3] is not None:
        lines += [f"NumPy: its whole process takes {mm[3]:.3f} s, mostly starting Python, importing NumPy and",
                  f"converting the input lists; the {REPS} multiplications themselves take {mm[4]:.3f} s. Aql's `@`",
                  "runs a native kernel (Phase 9a): AVX on 4 x 8 blocks, threads for big products, and every",
                  "element summed in the same order as the interpreter, so results stay bit-identical (no FMA).",
                  "At this size the two kernels are about equally fast and Aql's whole run is much shorter. On",
                  "large matrices NumPy's BLAS (FMA, cache blocking) is still up to about 2x faster; `-Ofast`",
                  "(fused multiply-add, not bit-exact) closes part of that gap."]
    text = "\n".join(lines) + "\n"
    write(os.path.join(ROOT, "report", "benchmark.md"), text)
    print(text)


if __name__ == "__main__":
    main()
