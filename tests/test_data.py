"""Phase 9b: sizes known only at run time (`?`), read_csv, the math and data built-ins.
Every program runs in the interpreter and as a native .exe; both must print exactly the same."""
import math
import os
import random
import subprocess
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_run import ROOT  # noqa: E402

from aqlc.ast_nodes import build_ast  # noqa: E402
from aqlc.codegen_x64 import build_exe  # noqa: E402
from aqlc.interpreter import run  # noqa: E402
from aqlc.ir import generate, load_runtime  # noqa: E402
from aqlc.lexer import lex  # noqa: E402
from aqlc.ll1_parser import parse  # noqa: E402
from aqlc.optimize import optimize  # noqa: E402
from aqlc.semantic import Analyzer  # noqa: E402

BUILD = os.path.join(ROOT, "build", "data_tests")


def analyze(src: str):
    tokens, errors = lex(src)
    tree, syntax = parse(tokens)
    assert not errors and not syntax, errors + syntax
    program, errors = build_ast(tree)
    assert not errors, errors
    an = Analyzer(program, load_runtime())
    return program, an, an.run()


def errors_of(src: str) -> list[str]:
    return [e.message for e in analyze(src)[2].errors]


def both(test: unittest.TestCase, src: str, name: str) -> tuple[bytes, int]:
    """Run src in the interpreter and as an .exe (from the project folder); they must agree."""
    program, an, result = analyze(src)
    test.assertEqual(result.errors, [], src)
    tac = generate(program, an)
    optimize(tac)
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        expected = run(tac)
    finally:
        os.chdir(cwd)
    exe = os.path.join(BUILD, name + ".exe")
    build_exe(tac, exe)
    r = subprocess.run([exe], capture_output=True, cwd=ROOT, timeout=120)
    test.assertEqual((r.stdout, r.returncode), expected)
    return expected


def write(name: str, text: str) -> str:
    path = os.path.join(BUILD, name)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(text)
    return os.path.relpath(path, ROOT).replace("\\", "/")


@unittest.skipUnless(os.name == "nt", "native .exe files run on Windows only")
class TestData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.makedirs(BUILD, exist_ok=True)

    def test_types_with_unknown_sizes(self):
        an_src = 'x = read_csv("a.csv")\na = x[:, 0:4]\nb = x[2:, 1]\nc = x[0:3, :]\nv = a @ [1, 2, 3, 4]\n'
        program, an, result = analyze(an_src)
        self.assertEqual(result.errors, [])
        table = result.scopes[-1].format()
        for entry in ("x : variable matrix[?,?]", "a : variable matrix[?,4]", "b : variable vector[?]",
                      "c : variable matrix[3,?]", "v : variable vector[?]"):
            self.assertIn(entry, table)
        # known sizes still give compile-time errors; `?` against a known size is left to run time
        self.assertIn("cannot multiply matrix[2,2] @ vector[3] (2 != 3)",
                      errors_of('m = [[1, 2], [3, 4]]\nv = m @ [1, 2, 3]'))
        self.assertEqual(errors_of('x = read_csv("a.csv")\ny = x + [[1, 2], [3, 4]]'), [])
        self.assertIn("a slice of a `?` size needs bounds >= 0 and a step >= 1 (step 1 without an end)",
                      errors_of('x = read_csv("a.csv")\ny = x[-2:, 0]'))
        self.assertIn("the rows of a matrix literal need known sizes (not `?`)",
                      errors_of('x = read_csv("a.csv")\nm = [x[0], x[1]]'))
        self.assertIn("'shuffle' needs an int seed, found float", errors_of("v = shuffle([1, 2], 1.5)"))
        self.assertIn("'rows' needs a matrix, found vector[2]", errors_of("n = rows([1, 2])"))

    def test_read_csv(self):
        rng = random.Random(3)
        values = [rng.choice([f"{rng.uniform(-100, 100):.{rng.randint(0, 9)}f}", str(rng.randint(-99, 99)),
                              f"{rng.uniform(1, 9):.3f}e{rng.randint(-20, 20)}", "0.1", "-0", "+7", ".5", "3."])
                  for _ in range(60)]
        rows = [values[i:i + 6] for i in range(0, 60, 6)]
        text = "a,b,c,d,e,f\r\n" + "\n".join(" , ".join(r) for r in rows[:5]) + "\n\n   \n" + "\n".join(",".join(r) for r in rows[5:]) + "\n"
        path = write("values.csv", text)
        checks = "\n".join(f"if x[{i // 6}, {i % 6}] != {aql_float(float(v))} {{ bad = bad + 1 }}"
                           for i, v in enumerate(values))
        out, code = both(self, f'x = read_csv("{path}")\nbad = 0\n{checks}\nprint(rows(x), cols(x), bad)\n', "csv")
        self.assertEqual((out, code), (b"10 6 0\n", 0))

    def test_read_csv_errors(self):
        ragged = write("ragged.csv", "1,2,3\n4,5\n")
        word = write("word.csv", "h1,h2\n1,2\n3,x7\n")
        for src, message in (
                (f'x = read_csv("{ragged}")', f'runtime error line 1: read_csv: 2 values on line 2 of "{ragged}", expected 3\n'),
                (f'x = read_csv("{word}")', f'runtime error line 1: read_csv: "x7" is not a number on line 3 of "{word}"\n'),
                ('x = read_csv("build/no_such.csv")', 'runtime error line 1: cannot read file "build/no_such.csv"\n')):
            with self.subTest(src=src):
                self.assertEqual(both(self, src + "\nprint(x)\n", "csv_err"), (message.encode(), 1))

    def test_runtime_shape_checks(self):
        path = write("m32.csv", "1,2\n3,4\n5,6\n")
        cases = [
            ("y = x + [[1, 2], [3, 4]]", "cannot add matrix[3,2] + matrix[2,2] (shapes differ)"),
            ("y = x @ [[1, 2, 3], [4, 5, 6], [7, 8, 9]]", "cannot multiply matrix[3,2] @ matrix[3,3] (2 != 3)"),
            ("y = x[:, 1] * [1, 2]", "cannot multiply vector[3] * vector[2] (shapes differ)"),
            ("y = x[0:4, 0]", "slice end 4 is beyond the size 3"),
            ("y = x[5:, 0]", "slice end 5 is beyond the size 3"),
            ("model m = linear(3)\ntrain m on x, x[:, 0] epochs 1 alpha 0.1", "train needs x: matrix[k,3] for this model, found matrix[3,2]"),
            ("model m = linear(2)\ntrain m on x, x[0:2, 0] epochs 1 alpha 0.1", "train needs y: vector[3] (one target per row of x), found vector[2]"),
            ("model m = linear(3)\ny = predict m on x", "predict with this model needs vector[3] or matrix[k,3], found matrix[3,2]"),
            ("y = accuracy(x[:, 0], [1, 2])", "'accuracy' needs two vectors of the same size, found vector[3] and vector[2]"),
            ("m = [[0, 0], [0, 0]]\nm[0:2, :] = x", "cannot store 6 values into 4 places"),
        ]
        for i, (code, message) in enumerate(cases):
            with self.subTest(code=code):
                src = f'x = read_csv("{path}")\n{code}\nprint("never")\n'
                line = 1 + code.count("\n") + 1
                self.assertEqual(both(self, src, f"shape{i}"), (f"runtime error line {line}: {message}\n".encode(), 1))

    def test_runtime_sizes_compute(self):
        path = write("m42.csv", "1,2,3\n4,5,6\n7,8,9\n10,11,12\n")
        src = f'''x = read_csv("{path}")
print(x @ [1, 0, 1], [1, 1, 1, 1] @ x, x[1:3, 1:], x[:, 2] + x[:, 0], len(x[:, 0]), rows(x.T))
m = [[0, 0, 0], [0, 0, 0]]
m[0:2, :] = x[2:, :]
print(m, sum(x), x * 2, -x[0])
'''
        out, code = both(self, src, "compute")
        self.assertEqual(out.decode().splitlines(), [
            "[4.000000, 10.000000, 16.000000, 22.000000] [22.000000, 26.000000, 30.000000] "
            "[[5.000000, 6.000000], [8.000000, 9.000000]] [4.000000, 10.000000, 16.000000, 22.000000] 4 3",
            "[[7.000000, 8.000000, 9.000000], [10.000000, 11.000000, 12.000000]] [22.000000, 26.000000, 30.000000] "
            "[[2.000000, 4.000000, 6.000000], [8.000000, 10.000000, 12.000000], [14.000000, 16.000000, 18.000000], "
            "[20.000000, 22.000000, 24.000000]] [-1.000000, -2.000000, -3.000000]"])

    def test_math_accuracy(self):
        """exp, log, tanh within 2 units in the last place of Python's math (and sqrt, abs exact)."""
        rng = random.Random(9)
        xs = ([rng.uniform(-30, 30) for _ in range(60)] + [rng.uniform(-1, 1) for _ in range(40)]
              + [0.0, 1.0, -1.0, 0.5, 700.0, -700.0, 1e-10, -1e-10, 22.5, -0.3])
        lines = ["bad = 0", "d = 0.0", "e = 0.0"]
        for x in xs:
            for f, ref in (("exp", math.exp), ("tanh", math.tanh), ("log", math.log), ("sqrt", math.sqrt), ("abs", abs)):
                arg = abs(x) + 1e-300 if f in ("log", "sqrt") else x
                want = ref(arg)
                tol = 0.0 if f in ("sqrt", "abs") else 4.5e-16 * abs(want) + 1e-300
                lines.append(f"e = {f}({aql_float(arg)}) - {aql_float(want)}\n"
                             f"if e * e > {aql_float(tol)} * {aql_float(tol)} {{ bad = bad + 1 }}")
        lines.append("print(bad)")
        lines.append("print(exp(1000.0), exp(-1000.0), log(0.0), log(-1.0), tanh(100.0), tanh(-100.0), abs(-0.0))")
        lines.append("print(exp([0, 1]), log([[1, 2]]), tanh([0.5]), abs([-1, 2]), sqrt([4, 9]))")
        out, code = both(self, "\n".join(lines) + "\n", "math")
        self.assertEqual(out.decode().splitlines(), [
            "0", "inf 0.000000 -inf nan 1.000000 -1.000000 0.000000",
            "[1.000000, 2.718282] [[0.000000, 0.693147]] [0.462117] [1.000000, 2.000000] [2.000000, 3.000000]"])

    def test_data_builtins(self):
        src = '''v = [3, 9, 9, 1]
m = [[1, 5, 2], [7, 0, 7]]
print(argmax(v), argmax(m), accuracy([1, 2, 3, 4], [1, 0, 3, 0]), mse([1, 2], [3, 5]))
a = shuffle([1, 2, 3, 4, 5, 6], 42)
b = shuffle([[1, 10], [2, 20], [3, 30], [4, 40], [5, 50], [6, 60]], 42)
print(a, b[:, 0], sum(a), shuffle([1, 2, 3], 1) == shuffle([1, 2, 3], 1))
'''
        src = src.replace("shuffle([1, 2, 3], 1) == shuffle([1, 2, 3], 1)", "mse(shuffle([1, 2, 3], 5), shuffle([1, 2, 3], 5))")
        out, code = both(self, src, "builtins")
        first, second = out.decode().splitlines()
        self.assertEqual(first, "1 [1.000000, 0.000000] 0.500000 6.500000")
        a, rest = second.split("] [")
        self.assertEqual(sorted(float(t) for t in a.strip("[").split(", ")), [1, 2, 3, 4, 5, 6])
        self.assertEqual(rest.split("]")[0], a.strip("["))        # same seed, same order
        self.assertTrue(second.endswith("21.000000 0.000000"))

    def test_iris_example(self):
        """The Iris example reads data/iris.csv; its golden output is in tests/golden/iris.out."""
        with open(os.path.join(ROOT, "examples", "iris.aql"), encoding="utf-8") as fh:
            out, code = both(self, fh.read(), "iris")
        with open(os.path.join(ROOT, "tests", "golden", "iris.out"), "rb") as fh:
            self.assertEqual((out, code), (fh.read().replace(b"\r\n", b"\n"), 0))


def aql_float(x: float) -> str:
    """x as an Aql expression that is exactly x (Aql has no exponent notation)."""
    if x == 0:
        return "0.0" if math.copysign(1, x) > 0 else "(-0.0)"
    r = repr(abs(x))
    if "e" not in r:
        body = r if "." in r else r + ".0"
    else:
        mant, exp = r.split("e")
        digits = mant.replace(".", "")
        point = (mant.index(".") if "." in mant else len(mant)) + int(exp)
        if point <= 0:
            body = "0." + "0" * (-point) + digits
        elif point >= len(digits):
            body = digits + "0" * (point - len(digits)) + ".0"
        else:
            body = digits[:point] + "." + digits[point:]
    return f"(-{body})" if x < 0 else body


if __name__ == "__main__":
    unittest.main()
