"""Phase 3: TAC, basic blocks, optimizer, runtime.aql and the interpreter."""
import glob
import math
import os
import random
import unittest

from aqlc import arith
from aqlc.ast_nodes import build_ast
from aqlc.interpreter import run
from aqlc.ir import basic_blocks, format_tac, generate, load_runtime
from aqlc.lexer import lex
from aqlc.ll1_parser import parse
from aqlc.optimize import optimize
from aqlc.semantic import Analyzer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def compile_tac(src: str, opt: bool = True):
    tree, errors = parse(lex(src)[0])
    assert not errors, errors
    program, errors = build_ast(tree)
    assert not errors, errors
    an = Analyzer(program, load_runtime())
    result = an.run()
    assert not result.errors, [e.message for e in result.errors]
    tac = generate(program, an)
    if opt:
        optimize(tac)
    return tac


def execute(src: str, opt: bool = True) -> tuple[str, int]:
    out, code = run(compile_tac(src, opt), check_types=True)
    return out.decode("utf-8"), code


def main_lines(tac) -> list[str]:
    return [str(i) for i in tac.functions["main"].code]


class TestTAC(unittest.TestCase):
    def test_book_example_unoptimized(self):
        tac = compile_tac("initial = 10.0\nrate = 2.5\nposition = initial + rate * 60", opt=False)
        self.assertEqual(main_lines(tac)[2:6],
                         ["t1 = inttofloat(60)", "t2 = rate * t1", "t3 = initial + t2", "position = t3"])

    def test_folding_and_propagation(self):
        tac = compile_tac("initial = 10.0\nrate = 2.5\nposition = initial + rate * 60")
        self.assertIn("position = 160.0", main_lines(tac))

    def test_copy_merging(self):
        tac = compile_tac("a = 1\nfor i in 0..3 { a = a + i * 2 }\nprint(a)")
        lines = main_lines(tac)
        self.assertNotIn("a = t", " ".join(lines))

    def test_if_false_branch_removed(self):
        tac = compile_tac('if false { print("never") }\nprint(1)')
        self.assertNotIn("putc(110)", main_lines(tac))       # the 'n' of "never" is gone

    def test_division_by_zero_not_folded(self):
        out, code = execute("x = 0\nprint(7 // x)")
        self.assertEqual(code, 1)
        self.assertIn("runtime error line 2: integer division or modulo by zero", out)

    def test_basic_blocks(self):
        tac = compile_tac("x = 1\nwhile x < 3 { x = x + 1 }\nprint(x)", opt=False)
        blocks = basic_blocks(tac.functions["main"].code)
        self.assertEqual(blocks[1][0].op, "label")              # loop header starts a block
        self.assertEqual(blocks[1][-1].op, "iffalse")           # a jump ends one
        self.assertIn("B1:", format_tac(tac))


class TestArith(unittest.TestCase):
    def test_wrap_and_floor(self):
        self.assertEqual(arith.BINARY["i+"](2 ** 63 - 1, 1), -(2 ** 63))
        self.assertEqual(arith.BINARY["i//"](-7, 2), -4)
        self.assertEqual(arith.BINARY["i%"](-7, 3), 2)

    def test_float_edges(self):
        self.assertEqual(arith.fdiv(1.0, 0.0), math.inf)
        self.assertEqual(arith.fdiv(1.0, -0.0), -math.inf)
        self.assertTrue(math.isnan(arith.fdiv(0.0, 0.0)))
        self.assertTrue(math.isnan(arith.fsqrt(-1.0)))
        self.assertEqual(arith.ftoi(math.nan), arith.INT_MIN)
        self.assertEqual(arith.ftoi(-2.7), -2)


class TestRun(unittest.TestCase):
    def test_examples_match_golden_at_both_levels(self):
        for path in sorted(glob.glob(os.path.join(ROOT, "examples", "*.aql"))):
            name = os.path.basename(path)[:-4]
            with open(path, encoding="utf-8") as fh:
                src = fh.read()
            with open(os.path.join(ROOT, "tests", "golden", name + ".out"), encoding="utf-8", newline="") as fh:
                golden = fh.read()
            for opt in (False, True):
                with self.subTest(example=name, optimized=opt):
                    self.assertEqual(execute(src, opt), (golden, 0))

    def test_print_formats(self):
        cases = {
            "print(1, -2, 0.1)": "1 -2 0.100000\n",
            "print(true, false)": "true false\n",
            "print([1, 2])": "[1.000000, 2.000000]\n",
            "print([[1, 2], [3, 4]])": "[[1.000000, 2.000000], [3.000000, 4.000000]]\n",
            "v = [1, 2, 3]\nprint(v[3:3])": "[]\n",
            "print(1.0 / 0.0, -1.0 / 0.0, 0.0 / 0.0)": "inf -inf nan\n",
            "print(-0.0, 0.0000004, 0.0000005, 123456.7891234)": "-0.000000 0.000000 0.000000 123456.789123\n",
            "print(1000000000000000.0)": "1000000000000000.000000\n",
            "print(9223372036854775807 + 1)": "-9223372036854775808\n",
            'print("a", 1, "b")': "a 1 b\n",
        }
        for src, want in cases.items():
            with self.subTest(src=src):
                self.assertEqual(execute(src)[0], want)

    def test_float_printing_matches_python(self):
        rng = random.Random(3)
        vals = [rng.uniform(-1e6, 1e6) for _ in range(150)] + [rng.uniform(1e9, 9e12) for _ in range(50)]
        vals += [k / 2000000 for k in range(-301, 301, 7)] + [2.0000015, 0.1234565, 1.0000005, 123.4567895]
        src = "\n".join(f"print({format(v, '.25f')})" for v in vals)
        self.assertEqual(execute(src)[0].splitlines(), ["%.6f" % v for v in vals])

    def test_arithmetic(self):
        self.assertEqual(execute("print(7 / 2, 7 // 2, -7 // 2, -7 % 3, 2 + 3 * 4)")[0],
                         "3.500000 3 -4 2 14\n")

    def test_copy_semantics(self):
        self.assertEqual(execute("a = [1, 2]\nb = a\nb[0] = 9\nprint(a, b)")[0],
                         "[1.000000, 2.000000] [9.000000, 2.000000]\n")
        src = "g = [1, 2]\nf(v) = { v[0] = 5\nreturn v }\nr = f(g)\nprint(g, r)"
        self.assertEqual(execute(src)[0], "[1.000000, 2.000000] [5.000000, 2.000000]\n")

    def test_statistics(self):
        out = execute("v = [1, 2, 3]\nprint(sum(v), mean(v), std(v))\nprint(normalize([3, 4]), minmax([3, 5, 4]))\n"
                      "print(std([2, 2]), mean(v[3:3]), sum(v[3:3]))")[0]
        self.assertEqual(out, "6.000000 2.000000 0.816497\n[0.600000, 0.800000] [0.000000, 1.000000, 0.500000]\n"
                              "0.000000 nan 0.000000\n")

    def test_shapes_at_run_time(self):
        src = ("m = [[1, 2, 3], [4, 5, 6]]\nv = [1, 1]\nprint(v @ m, m[0:2, 1], m[1, 0:2], m[::-1])\n"
               "m[:, 0] = [9, 9]\nm[1] = [7, 7, 7]\nprint(m, -v, 2 - v, dot(v, v))")
        self.assertEqual(execute(src)[0],
                         "[5.000000, 7.000000, 9.000000] [2.000000, 5.000000] [4.000000, 5.000000] "
                         "[[4.000000, 5.000000, 6.000000], [1.000000, 2.000000, 3.000000]]\n"
                         "[[9.000000, 2.000000, 3.000000], [7.000000, 7.000000, 7.000000]] "
                         "[-1.000000, -1.000000] [1.000000, 1.000000] 2.000000\n")

    def test_functions(self):
        src = ("even(n) = { if n == 0 { return true }\nreturn odd(n - 1) }\n"
               "odd(n) = { if n == 0 { return false }\nreturn even(n - 1) }\n"
               "k = 3\nscale(x) = x * k\nprint(even(10), odd(7), scale(2), scale(1.5))\n"
               "total(v, n) = { if n == 0 { return 0.0 }\ni = 0\nreturn v[i] + total(v[1:], n - 1) }\n"
               "print(total([1, 2, 3], 3))")
        self.assertEqual(execute(src)[0], "true true 6 4.500000\n6.000000\n")

    def test_widened_parameter(self):
        self.assertEqual(execute("f(n) = { n = n + 0.5\nreturn n }\nprint(f(1))")[0], "1.500000\n")

    def test_short_circuit(self):
        src = "x = 0\nok = x != 0 and 10 // x > 1\nalt = x == 0 or 10 // x > 1\nprint(ok, alt)"
        self.assertEqual(execute(src)[0], "false true\n")

    def test_model(self):
        src = ("model m = linear(1)\nprint(m.w, m.b)\nx = [[0], [1], [2]]\ntrain m on x, [1, 3, 5] epochs 500 alpha 0.1\n"
               "print(predict m on [3])")
        out = execute(src)[0].splitlines()
        self.assertEqual(out[0], "[0.000000] 0.000000")
        self.assertEqual(out[1], "7.000000")

    def test_strings(self):
        src = ('s = "position"\nw = substr(s, 0, 3) + "!"\nprint(s, w, len(s), s[0], s[-1], chr(65) + chr(66))\n'
               'print(s == "position", "abc" < "abd", "b" > "abc", "" < "a", str(-7) + "/" + str(2.5) + "/" + str(true))\n'
               'f(t) = t + t\nprint(f("ha"), f(2), len(""), str("x"))\n'
               'x = str(-9223372036854775807 - 1)\nprint(x, len(x), str(1.0 / 0.0), str(0.1234565), str(-0.0))')
        self.assertEqual(execute(src)[0],
                         "position pos! 8 112 110 AB\ntrue true true true -7/2.500000/true\nhaha 4 0 x\n"
                         "-9223372036854775808 20 inf 0.123456 -0.000000\n")

    def test_string_runtime_errors(self):
        cases = {
            's = "abc"\nprint(substr(s, 1, 9))': "runtime error line 2: substr(s, 1, 9) is out of range for length 3\n",
            'n = 300\nprint(chr(n))': "runtime error line 2: chr(300) needs a byte value 0..255\n",
            's = "abc"\ni = 3\nprint(s[i])': "runtime error line 3: index 3 is out of range for size 3\n",
        }
        for src, want in cases.items():
            with self.subTest(src=src):
                self.assertEqual(execute(src), (want, 1))

    def test_lists(self):
        with open(os.path.join(ROOT, "tests", "programs", "lists.aql"), encoding="utf-8") as fh:
            src = fh.read()
        self.assertEqual(execute(src)[0],
                         "10 0 81 81\n81 9 100\n3 cy! adabob\n5.000000 0.333333 5.333333 0\ntrue false\n"
                         "[1.000000, 2.000000] [9.000000, 2.000000] [1.000000, 7.000000]\n0 1 x\n1 true true\n"
                         "2 3 11 3\n")

    def test_records(self):
        with open(os.path.join(ROOT, "tests", "programs", "records.aql"), encoding="utf-8") as fh:
            src = fh.read()
        self.assertEqual(execute(src)[0],
                         "(+ 1 (* 2 rate)) 5 *\n- true false\n(- 1 (/ 2 rate))\n1 2.500000 7.000000\n"
                         "3 2 1.000000\n[1.000000, 2.000000] [9.000000, 2.000000]\n")

    def test_list_runtime_errors(self):
        cases = {
            "xs = list()\nappend(xs, 1)\nk = pop(xs)\nk = pop(xs)": "runtime error line 4: pop from an empty list\n",
            "xs = [\"a\"]\ni = 1\nprint(xs[i])": "runtime error line 3: index 1 is out of range for size 1\n",
            "xs = [\"a\"]\ni = -2\nxs[i] = \"b\"": "runtime error line 3: index -2 is out of range for size 1\n",
        }
        for src, want in cases.items():
            with self.subTest(src=src):
                self.assertEqual(execute(src), (want, 1))

    def test_index_error(self):
        out, code = execute("v = [1, 2, 3]\ni = 5\nprint(\"before\")\nprint(v[i])")
        self.assertEqual(code, 1)
        self.assertEqual(out, "before\nruntime error line 4: index 5 is out of range for size 3\n")


if __name__ == "__main__":
    unittest.main()
