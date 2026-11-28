"""Phase 9a: the native matrix-multiply kernel (rt_mmk) must give exactly the bits of the plain
triple loop, on every path: AVX, SSE2 and the one-element-at-a-time edges, and in the interpreter.

Each test program multiplies matrices, then recomputes every element with an ordinary Aql loop
(s = 0.0, then s = s + a[i,t] * b[t,j] in t order) and counts the elements that differ with exact
`!=`. The values mix very large and very small numbers, so a different summation order would show."""
import os
import random
import subprocess
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_run import ROOT, compile_tac  # noqa: E402

from aqlc.codegen_x64 import build_exe  # noqa: E402
from aqlc.interpreter import run  # noqa: E402

BUILD = os.path.join(ROOT, "build", "kernel_tests")
SHAPES = [(1, 1, 1), (3, 5, 7), (4, 8, 8), (4, 3, 16), (5, 9, 17), (8, 16, 16), (13, 7, 29), (9, 1, 12), (12, 20, 3)]


def value(rng: random.Random, kinds: int = 4) -> str:
    kind = rng.randrange(kinds)
    if kind == 0:
        return str(rng.randint(-9, 9))
    if kind == 1:
        return f"{rng.uniform(-1, 1):.6f}"
    if kind == 2:
        return rng.choice(["", "-"]) + str(rng.randint(1, 9999)) + "0" * rng.randint(10, 14) + ".0"
    return "0." + "0" * rng.randint(5, 12) + str(rng.randint(1, 999))


def matrix(rng: random.Random, r: int, c: int, kinds: int = 4) -> str:
    return "[" + ", ".join("[" + ", ".join(value(rng, kinds) for _ in range(c)) + "]" for _ in range(r)) + "]"


def program(shapes: list[tuple[int, int, int]], seed: int, tolerant: bool = False) -> str:
    """For each shape (r, k, c): a matrix product, a matrix @ vector and a vector @ matrix.
    tolerant: count only elements off by more than 1e-9 relative (for -Ofast; moderate values)."""
    rng = random.Random(seed)
    kinds = 2 if tolerant else 4
    differs = ("{ d = s - c%d[i, j]\n            if d * d > 0.000000000000000001 * (s * s + 1.0) { bad = bad + 1 } }"
               if tolerant else "{ bad = bad + 1 }")
    out = ["bad = 0", "d = 0.0"]
    for n, (r, k, c) in enumerate(shapes):
        out += [f"a{n} = {matrix(rng, r, k, kinds)}", f"b{n} = {matrix(rng, k, c, kinds)}",
                f"v{n} = {matrix(rng, 1, k)[1:-1]}", f"w{n} = {matrix(rng, 1, r)[1:-1]}",
                f"c{n} = a{n} @ b{n}", f"mv{n} = a{n} @ v{n}", f"vm{n} = w{n} @ a{n}",
                f"for i in 0..{r} {{", f"    for j in 0..{c} {{", "        s = 0.0",
                f"        for t in 0..{k} {{ s = s + a{n}[i, t] * b{n}[t, j] }}",
                f"        if s != c{n}[i, j] " + (differs % n if tolerant else differs), "    }",
                "    s = 0.0", f"    for t in 0..{k} {{ s = s + a{n}[i, t] * v{n}[t] }}",
                f"    if s != mv{n}[i] {{ bad = bad + 1 }}", "}",
                f"for j in 0..{k} {{", "    s = 0.0", f"    for t in 0..{r} {{ s = s + w{n}[t] * a{n}[t, j] }}",
                f"    if s != vm{n}[j] {{ bad = bad + 1 }}", "}",
                f"print(c{n}[0, 0], c{n}[{r - 1}, {c - 1}], mv{n}[0], vm{n}[{k - 1}])"]
    out.append('print("mismatches:", bad)')
    return "\n".join(out) + "\n"


@unittest.skipUnless(os.name == "nt", "native .exe files run on Windows only")
class TestKernel(unittest.TestCase):
    def check(self, shapes: list[tuple[int, int, int]], seed: int, interpret: bool = True) -> None:
        os.makedirs(BUILD, exist_ok=True)
        tac = compile_tac(program(shapes, seed))
        outputs = []
        for cpu in (None, 0):                             # detected (AVX here) and forced SSE2
            exe = os.path.join(BUILD, f"kernel_{seed}_{cpu}.exe")
            build_exe(tac, exe, cpu=cpu)
            r = subprocess.run([exe], capture_output=True, timeout=120)
            self.assertEqual(r.returncode, 0, r.stdout[-300:])
            self.assertTrue(r.stdout.endswith(b"mismatches: 0\n"), r.stdout[-300:])
            outputs.append(r.stdout)
        self.assertEqual(outputs[0], outputs[1])
        if interpret:
            self.assertEqual(run(tac), (outputs[0], 0))

    def test_awkward_shapes(self):
        self.check(SHAPES, 1)

    def test_more_random_shapes(self):
        rng = random.Random(5)
        self.check([(rng.randint(1, 13), rng.randint(1, 13), rng.randint(1, 21)) for _ in range(8)], 2)

    def test_ofast_within_tolerance(self):
        """-Ofast uses fused multiply-add (one rounding instead of two): close, not bit-exact."""
        os.makedirs(BUILD, exist_ok=True)
        tac = compile_tac(program([(13, 7, 29), (64, 64, 64), (131, 129, 133)], 4, tolerant=True))
        exe = os.path.join(BUILD, "kernel_fast.exe")
        build_exe(tac, exe, fast=True)
        r = subprocess.run([exe], capture_output=True, timeout=120)
        self.assertTrue(r.stdout.endswith(b"mismatches: 0\n"), r.stdout[-300:])

    def test_larger_exe_only(self):
        """Bigger blocks (several 4 x 8 blocks plus edges), and products big enough to be split over
        threads (r*k*c >= 2,000,000), on the native paths only."""
        self.check([(37, 41, 43), (64, 64, 64), (131, 129, 133), (128, 128, 128)], 3, interpret=False)


if __name__ == "__main__":
    unittest.main()
