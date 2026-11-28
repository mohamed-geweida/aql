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


def compile_exe(src: str, path: str, regalloc: bool = True, fast: bool = False) -> None:
    tree, errors = parse(lex(src)[0])
    assert not errors, errors
    program, errors = build_ast(tree)
    assert not errors, errors
    an = Analyzer(program, load_runtime())
    result = an.run()
    assert not result.errors, [e.message for e in result.errors]
    tac = generate(program, an)
    optimize(tac)
    build_exe(tac, path, regalloc, fast=fast)


def best_time(cmd: list[str], runs: int = 3, cwd: str | None = None) -> tuple[float, bytes, bytes]:
    best, out, err = float("inf"), b"", b""
    for _ in range(runs):
        t0 = time.perf_counter()
        r = subprocess.run(cmd, capture_output=True, check=True, cwd=cwd)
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
                  "At this size the two kernels are about equally fast and Aql's whole run is much shorter;",
                  "larger sizes are in the next table."]
    lines += sweep(numpy)
    text = "\n".join(lines) + "\n"
    write(os.path.join(ROOT, "report", "benchmark.md"), text)
    print(text)


# ---------- Phase 9f: kernel sweep, element-wise chain and model training against NumPy ----------

SIZES = ((200, 20), (500, 8), (1000, 3))   # (n, repetitions)


def square_inputs(n: int) -> tuple[list[int], list[int]]:
    rng = random.Random(n)
    return [rng.randint(0, 9) for _ in range(n)], [rng.randint(0, 9) for _ in range(n)]


def square_program(n: int, reps: int, body: str) -> str:
    """a, b = sums of outer products of two small-int rows (exact in floats, so every kernel must
    give the same result), then `reps` times: e = <body>; s = s + two of its elements."""
    u, v = square_inputs(n)
    return (f"u = {matrix_literal([u])}\nv = {matrix_literal([v])}\n"
            "a = u.T @ v + v.T @ u\nb = v.T @ v + u.T @ u\ns = 0.0\n"
            f"for r in 0..{reps} {{\n    e = {body}\n    s = s + e[0, 0] + e[{n - 1}, {n - 2}]\n}}\nprint(s)\n")


def numpy_square(n: int, reps: int, body: str) -> str:
    u, v = square_inputs(n)
    return f"""import sys, time
import numpy as np
u = np.array({u!r}, dtype=float)
v = np.array({v!r}, dtype=float)
a = np.outer(u, v) + np.outer(v, u)
b = np.outer(v, v) + np.outer(u, u)
s = 0.0
t0 = time.perf_counter()
for r in range({reps}):
    e = {body}
    s = s + e[0, 0] + e[{n - 1}, {n - 2}]
print('%.6f' % ((time.perf_counter() - t0) / {reps}), file=sys.stderr)
print('%.6f' % s)
"""


def per_rep(name: str, n: int, reps: int, body: str, fast: bool = False) -> tuple[float, bytes]:
    """Seconds per repetition of `body` in an Aql .exe: (time with reps - time with 0) / reps, so
    start-up and building the inputs cancel out."""
    times, out = [], b""
    for count in (0, reps):
        exe = os.path.join(OUT, f"{name}_{count}.exe")
        compile_exe(square_program(n, count, body), exe, fast=fast)
        t, out, _ = best_time([exe])
        times.append(t)
    return max(times[1] - times[0], 0.0) / reps, out


def model_programs() -> list[tuple[str, str, str]]:
    """(name, Aql program, argument of tools/bench_models_numpy.py): same layers, split, batch 32,
    epochs and Adam settings as the NumPy reference."""
    head = ('data = shuffle(read_csv("data/digits.csv"), 5)\nx = data[0:1300, 0:64] / 16.0\n'
            "tx = data[1300:, 0:64] / 16.0\n")
    dense = head + ("model net = network(input(64), dense(32), relu, dense(10), softmax)\n"
                    "train net on x, data[0:1300, 64] epochs 30 alpha 0.01 optimizer adam seed 1\n")
    cnn = head + ("model net = network(input(8, 8, 1), conv(16, 3), relu, conv(16, 3), relu, maxpool(2), flatten, "
                  "dense(10), softmax)\ntrain net on x, data[0:1300, 64] epochs 40 alpha 0.002 optimizer adam seed 1\n")
    tail = "print(accuracy(predict net on tx, data[1300:, 64]))\n"
    return [("dense 64-32-10, 30 epochs", dense + tail, "dense"),
            ("CNN conv16-conv16-pool-dense10, 40 epochs", cnn + tail, "cnn")]


def sweep(numpy: bool) -> list[str]:
    lines = ["", "## Matrix multiply kernel against NumPy (Phase 9f)", "",
             "Time of one `a @ b` (n x n, small whole numbers, so all kernels give the same result, "
             "checked). Aql: (whole run with R products - whole run with none) / R, best of 3; NumPy: "
             "`time.perf_counter` around its loop / R (OpenBLAS, all cores).", "",
             "| n | Aql exact (default) | Aql `-Ofast` | NumPy | NumPy / Aql exact |", "|---|---|---|---|---|"]
    for n, reps in SIZES:
        exact, out = per_rep(f"mm{n}", n, reps, "a @ b")
        fast, out_fast = per_rep(f"mm{n}_fast", n, reps, "a @ b", fast=True)
        assert out_fast == out, (n, out_fast, out)
        np_text, ratio = "-", "-"
        if numpy:
            t_np = run_numpy(numpy_square(n, reps, "a @ b"), out, f"mm{n}")
            np_text, ratio = f"{t_np * 1000:.2f} ms", f"{t_np / exact:.2f}"
        lines.append(f"| {n} | {exact * 1000:.2f} ms | {fast * 1000:.2f} ms | {np_text} | {ratio} |")
    n, reps = 1000, 10
    body = "a * b + a - b"
    t_ew, out = per_rep("ew", n, reps, body)
    t_one, out_one = per_rep("ew1", n, reps, "a * b")
    t_num, out_num = per_rep("ew2", n, reps, "a * 2.0")
    lines += ["", "| Element-wise, 1000 x 1000 | Aql | NumPy | NumPy / Aql |", "|---|---|---|---|"]
    for text, t_aql, result in (("`a * b`", t_one, out_one), ("`a * 2.0`", t_num, out_num),
                                (f"`{body}` (Aql: one fused loop, one result array)", t_ew, out)):
        t_np = run_numpy(numpy_square(n, reps, text.split("`")[1]), result, "ew") if numpy else None
        np_text = f"{t_np * 1000:.2f} ms | {t_np / t_aql:.2f}" if t_np else "- | -"
        lines.append(f"| {text} | {t_aql * 1000:.2f} ms | {np_text} |")
    lines += ["", "## Training on digits, whole process (Phase 9f)", "",
              "Read `data/digits.csv`, shuffle, train on 1300 images (batch 32, Adam), test on 497. The NumPy "
              "script ([`tools/bench_models_numpy.py`](../tools/bench_models_numpy.py)) has the same layers and "
              "settings but its own random numbers, so accuracies are close, not equal. Best of 3.", "",
              "| Network | Aql .exe | accuracy | Python + NumPy | accuracy |", "|---|---|---|---|---|"]
    for name, src, arg in model_programs():
        exe = os.path.join(OUT, f"model_{arg}.exe")
        compile_exe(src, exe)
        t, out, _ = best_time([exe], cwd=ROOT)
        np_text = acc_np = "-"
        if numpy:
            t_np, out_np, _ = best_time([sys.executable, os.path.join(ROOT, "tools", "bench_models_numpy.py"), arg],
                                        cwd=ROOT)
            np_text, acc_np = f"{t_np:.2f} s", out_np.decode().strip()
        lines.append(f"| {name} | {t:.2f} s | {out.decode().strip()} | {np_text} | {acc_np} |")
    lines += ["", "Honest reading:",
              "- Kernel: at n = 200 Aql's exact kernel is about as fast as NumPy. From 500 up, NumPy's OpenBLAS",
              "  (fused multiply-add, cache blocking, all cores) is about 2-2.5x faster. Aql's default keeps every",
              "  sum in the interpreter's order with no FMA, so its results are bit-identical; `-Ofast` uses FMA",
              "  (not bit-exact) and gains 10-25%.",
              "- Element-wise: one operation runs a native kernel (AVX, 4 numbers per instruction, and for big",
              "  arrays 8 threads: writing fresh memory is the slow part, since Aql never reuses memory) and",
              "  beats NumPy's single-threaded loop. A chain like `a * b + a - b` compiles to one loop with",
              "  one result array; that loop is scalar and single-threaded, so it is about as fast as three",
              "  kernel calls but uses a third of the memory. All of these give exactly the interpreter's bits.",
              "- Whole programs: the dense network trains faster in Aql than in Python + NumPy, because there is",
              "  no interpreter to start or library to import and its small products have no per-call overhead.",
              "  The CNN does more arithmetic per call, and the two are about even."]
    return lines


def run_numpy(src: str, expected: bytes, name: str) -> float:
    path = os.path.join(OUT, f"{name}_np.py")
    write(path, src)
    best = float("inf")
    for _ in range(3):
        r = subprocess.run([sys.executable, path], capture_output=True, check=True)
        assert r.stdout.replace(b"\r\n", b"\n") == expected, (name, r.stdout, expected)
        best = min(best, float(r.stderr.decode().strip()))
    return best


if __name__ == "__main__":
    main()
