"""Phase 6: every program run both ways (interpreter and native .exe); identical output and exit code required (Windows only)."""
import glob
import os
import subprocess
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_run import ROOT, compile_tac  # noqa: E402

from aqlc.codegen_x64 import build_exe  # noqa: E402
from aqlc.interpreter import run  # noqa: E402

BUILD = os.path.join(ROOT, "build", "native_tests")

PROGRAMS = {
    "ints": "print(7 / 2, 7 // 2, -7 // 2, 7 // -2, -7 % 3, 7 % -3, -7 % -3, 2 + 3 * 4 - 1)\n"
            "print(9223372036854775807 + 1, -9223372036854775807 - 1, (-9223372036854775807 - 1) // -1)\n"
            "x = 0 - 9223372036854775807 - 1\nprint(x % -1, x // 1, 5 // -1, -5 % -1)",
    "floats": "print(0.1 + 0.2, 1.0 / 3.0, -2.5 * 4.0, 1.0 / 0.0, -1.0 / 0.0, 0.0 / 0.0, -0.0)\n"
              "z = 0.0\nn = z / z\nprint(n == n, n != n, n < 1.0, n >= 1.0, 1.0 < 2.0, 2.0 <= 2.0, 3.0 > 2.5)\n"
              "print(123456.7891234, 0.0000005, 2.0000015, 1000000000000000.0, 0.1234565)",
    "bools": "a = 3\nprint(a > 2 and a < 5, a > 5 or a == 3, not (a == 3), true == false, true != false)",
    "loops": "s = 0\nfor i in 0..100 { if i % 3 == 0 { s = s + i } }\nk = 0\nwhile k * k < 50 { k = k + 1 }\nprint(s, k)",
    "functions": "even(n) = { if n == 0 { return true }\nreturn odd(n - 1) }\n"
                 "odd(n) = { if n == 0 { return false }\nreturn even(n - 1) }\n"
                 "k = 3\nscale(x) = x * k\nf(n) = { n = n + 0.5\nreturn n }\n"
                 "many(a, b, c, d, e, g, h) = a + b * 2 + c * 3 + d * 4 + e * 5 + g * 6 + h * 7\n"
                 "mixed(a, x, b, y, c) = a + x + b + y + c\n"
                 "print(even(10), odd(7), scale(2), scale(1.5), f(1), many(1, 1, 1, 1, 1, 1, 1), mixed(1, 0.5, 2, 0.25, 3))",
    "arrays": "m = [[1, 2, 3], [4, 5, 6]]\nv = [1, 1]\nw = [1, 2, 3]\n"
              "print(v @ m, m @ w, w @ w, m.T, m[0:2, 1], m[1, 0:2], m[::-1], w[::-1], w[1:], w[-1])\n"
              "m[:, 0] = [9, 9]\nm[1] = [7, 7, 7]\nb = w\nb[0] = 100\n"
              "print(m, -v, 2 - v, v / 2, dot(v, v), w, b, sum(m), mean(w), std(w), normalize([3, 4]), minmax(w))",
    "model": "model m = linear(2)\nx = [[1, 2], [2, 1], [3, 4]]\ntrain m on x, [5, 4, 11] epochs 300 alpha 0.02 seed 9\n"
             "print(m.w, m.b, predict m on [1, 1], predict m on x)",
    "index_error": "v = [1, 2, 3]\ni = -4\nprint(\"before\")\nprint(v[i])\nprint(\"after\")",
    "div_zero": "x = 0\nprint(1)\nprint(10 % x)",
    "stack_overflow": "f(n) = { if n < 0 { return 0 }\nreturn f(n + 1) + 1 }\nprint(\"start\")\nprint(f(0))",
    "deep_ok": "down(n) = { if n == 0 { return 0 }\nreturn 1 + down(n - 1) }\nprint(down(50000))",
    "big_frame": "f(a) = {\n" + "".join(f"x{i} = a + {i}\n" for i in range(700))
                 + "return " + " + ".join(f"x{i}" for i in range(0, 700, 100)) + " }\nprint(f(2))",
    "long_expression": "f(a) = " + " + ".join(["a"] * 700) + "\nprint(f(2))",
    "long_output": "for i in 0..3000 { print(i, i * 0.5) }",
    "strings": 's = "position"\nw = substr(s, 0, 3) + "!"\nprint(s, w, len(s), s[0], s[-1], chr(65) + chr(66))\n'
               'print(s == "position", "abc" < "abd", "b" > "abc", "" < "a", str(-7) + "/" + str(2.5) + "/" + str(true))\n'
               'f(t) = t + t\nprint(f("ha"), f(2))\nacc = ""\nfor i in 0..200 { acc = acc + str(i % 10) }\n'
               'print(len(acc), substr(acc, 190, 200), str(0.1234565), str(-1.0 / 0.0))',
    "records": open(os.path.join(ROOT, "tests", "programs", "records.aql"), encoding="utf-8").read(),
    "lists": open(os.path.join(ROOT, "tests", "programs", "lists.aql"), encoding="utf-8").read(),
    "list_error": "xs = list()\nappend(xs, 2.5)\nk = pop(xs)\nprint(k)\nk = pop(xs)",
    "string_error": 's = "abc"\nprint(substr(s, 2, 1))',
    # the heap has 512 million cells (4 GB); linear(600000000) asks for more
    "out_of_memory": "print(\"start\")\nmodel m = linear(600000000)\nprint(\"never\")",
    # 30 million cells (240 MB): more than the old 64 MB heap, so the .exe commits many 16 MB chunks
    "big_heap": "for i in 0..3 { model m = linear(10000000) }\nprint(\"ok\")",
}


@unittest.skipUnless(os.name == "nt", "native .exe files run on Windows only")
class TestNative(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.makedirs(BUILD, exist_ok=True)

    def compare(self, name: str, src: str) -> None:
        for opt in (False, True):
            tac = compile_tac(src, opt)
            expected = run(tac)
            for regalloc in (False, True):                # stack slots only / linear-scan registers
                exe = os.path.join(BUILD, f"{name}{'_O1' if opt else '_O0'}{'_ra' if regalloc else ''}.exe")
                build_exe(tac, exe, regalloc)
                r = subprocess.run([exe], capture_output=True, timeout=120)
                with self.subTest(program=name, optimized=opt, regalloc=regalloc):
                    self.assertEqual((r.stdout, r.returncode), expected)

    def test_io_program(self):
        """Arguments, files, bits and printing of lists/records (Phase 8d), run from the project folder."""
        argv = ["x y", 'c"d', "e\\", "plain"]
        with open(os.path.join(ROOT, "tests", "programs", "io.aql"), encoding="utf-8") as fh:
            tac = compile_tac(fh.read())
        cwd = os.getcwd()
        os.chdir(ROOT)
        try:
            expected = run(tac, argv=argv)
        finally:
            os.chdir(cwd)
        exe = os.path.join(BUILD, "io.exe")
        build_exe(tac, exe)
        r = subprocess.run([exe] + argv, capture_output=True, timeout=120, cwd=ROOT)
        self.assertEqual((r.stdout, r.returncode), expected)
        self.assertTrue(r.stdout.startswith(b'4 ["x y", "c\\"d", "e\\\\", "plain"]\n'), r.stdout[:60])
        self.assertTrue(r.stdout.endswith(b'true\ntrue false\n'
                                          b'runtime error line 22: cannot read file "build/no_such_file.txt"\n'))

    def test_programs(self):
        for name, src in PROGRAMS.items():
            self.compare(name, src)

    def test_examples(self):
        for path in sorted(glob.glob(os.path.join(ROOT, "examples", "*.aql"))):
            with open(path, encoding="utf-8") as fh:
                self.compare(os.path.basename(path)[:-4], fh.read())

    def test_examples_match_golden_as_exe(self):
        """Phase 5 acceptance: every example's .exe prints exactly its golden output."""
        for path in sorted(glob.glob(os.path.join(ROOT, "examples", "*.aql"))):
            name = os.path.basename(path)[:-4]
            with open(path, encoding="utf-8") as fh:
                tac = compile_tac(fh.read())
            exe = os.path.join(BUILD, f"golden_{name}.exe")
            build_exe(tac, exe)
            r = subprocess.run([exe], capture_output=True, timeout=120)
            with open(os.path.join(ROOT, "tests", "golden", name + ".out"), "rb") as fh:
                with self.subTest(example=name):
                    self.assertEqual((r.returncode, r.stdout), (0, fh.read()))


if __name__ == "__main__":
    unittest.main()
