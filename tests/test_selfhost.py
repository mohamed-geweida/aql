"""Phase 8e: the self-hosted compiler (selfhost/aqlc.aql, written in Aql) must print exactly what
the Python compiler prints: --tokens like aqlc/lexer.py, --tree like aqlc/ll1_parser.py, and the
same lexical/syntax errors in the standard format."""
import glob
import math
import os
import random
import shutil
import struct
import subprocess
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_run import ROOT  # noqa: E402
from test_kernel import SHAPES as KERNEL_SHAPES  # noqa: E402
from test_kernel import program as kernel_program  # noqa: E402

from aqlc.codegen_x64 import build_exe  # noqa: E402
from aqlc.interpreter import run  # noqa: E402
from aqlc.ir import format_tac, generate, load_runtime  # noqa: E402
from aqlc.lexer import lex  # noqa: E402
from aqlc.ll1_parser import parse  # noqa: E402
from aqlc.ast_nodes import build_ast, format_ast  # noqa: E402
from aqlc.ast_nodes import build_ast as py_build_ast  # noqa: E402
from aqlc.optimize import optimize  # noqa: E402
from aqlc.semantic import Analyzer  # noqa: E402
from aqlc.sources import load_program  # noqa: E402

BUILD = os.path.join(ROOT, "build", "selfhost_tests")

# Lexical trouble on purpose: bad characters (ASCII, control, non-ASCII), unknown escapes,
# an unterminated string, CRLF line ends, tabs, non-ASCII text in strings and comments, quotes.
TRICKY = (b'# caf\xc3\xa9 comment \xe2\x82\xac\r\n'
          b'x = "na\xc3\xafve" + "q\'s" + "\\"dq\\"" $ 3\r\n'
          b'\ty = 1 ~ 2 \x01 \xc3\xa9 \\\r\n'
          b'z = "bad \\q and \\\xc3\xa9 esc"\n'
          b'w = "unterminated\n'
          b'v = 0..10 |> m.T ! | 5. != 7\n'
          b'u = "end')

# Syntax trouble on purpose, for panic-mode recovery.
BROKEN = b'''x = (1 +
if x > { print(x) } else { y = }
}
while { z = ] }
f(a, = 3
record R(
model m = linear(2
train m on x, y epochs alpha 0.1
v[1:2 = 3
p.q =
return
'''


# AST conversion errors and the float formats of Python's repr() (fixed and scientific).
AST_CASES = b'''f(x + 1, y) = 2
record R(a, b.c, 3)
floats = [0.0, 10.0, 2.50, 007.25, 0.00001, 0.0001, 0.000123, 1234567890123456.0, 10000000000000000.0]
more = [100000000000000000000.0, 123456789012345.0, 3.14159, 0.5, 0.1000000000000000055511151231257827021181583404541015625]
huge = [123456789.123456789123, 0.000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000247]
s = ["tab\\n", "q'uote", "d\\"q", "both'\\"", "back\\\\slash"]
g(v) = v |> h(2) |> k
m[0:2, ::-1] = v[1:]
'''

# Constant folding on purpose: inf/nan results (and variables called inf and nan), -0.0, shortest
# float text, int wrap-around, floor division, bits, comparisons, `5 // 0` (never folded), and
# the sign bit of nan results (both print "nan", but --asm shows the bits).
FOLDS = b"""inf = 3
nan = inf + 1
a = 1.0 / 0.0
b = 0.0 / 0.0
c = -a
d = -0.0
e = 0.1 + 0.2
f = 1.0 / 3.0
g = 9223372036854775807 + 1
h = -7 // 2
k = -7 % 3
m = shl(1, 70) + shr(-16, 2) + band(12, 10) + bor(12, 10) + bxor(12, 10)
n = 2 < 3 and 2.5 >= 1.0 and not (a != a)
p = b == b
q = 100000000000000000000.0 * 3.0
r = 0.000001 / 7.0 + 123456789.123456789
s = inf * 2 + nan
t = 5 // 0
u = a - a
w = -b
v = u + b
x = b + u
y = u - b
z = b * 2.0
print(a, b, c, d, e, f, g, h, k, m, n, p, q, r, s, t, u, w, v, x, y, z)
"""

# selfhost/floats.aql on its own: float(text), repr(x), sqrt and float -> int, one line per input.
FLOATS_DRIVER = b"""import "../../selfhost/floats.aql"
text = read_file(args()[0])
start = 0
for i in 0..len(text) {
    if text[i] == 10 {
        x = fl_parse(substr(text, start, i))
        start = i + 1
        print(fl_repr(x) + " " + fl_repr(fl_sqrt(x)) + " " + str(fl_trunc(x)))
    }
}
"""

SELFHOST_FILES = ("lexer", "parser", "floats", "ast", "sources", "types", "symtab", "semantic", "ir", "optimize", "x64", "pe", "aqlc")


# Programs with imports (main.aql plus files under lib/): nested and repeated imports (one file
# under three spellings), errors inside imported files, runtime error lines, bad imports, warnings.
IMPORT_LIB = """# a small library
LIMIT = 3
record Pair(a, b)
twice(x) = x * 2
first(p) = p.a
"""
IMPORT_CASES = {
    "ok": {"lib/util.aql": IMPORT_LIB,
           "lib/more.aql": 'import "util.aql"\nimport "../lib/./UTIL.aql"\nthrice(x) = twice(x) + x\n',
           "main.aql": 'import "lib/util.aql"\nimport "lib\\\\more.aql"\nimport "lib/util.aql"\n'
                       'p = Pair(twice(LIMIT), "x")\nprint(first(p), p.b, thrice(2))\n'},
    "semantic": {"lib/util.aql": IMPORT_LIB + 'bad(x) = x + "s"\n', "main.aql": 'import "lib/util.aql"\ny = bad(1)\nz = twice("a")\n'},
    "syntax": {"lib/util.aql": "oops = )\n" + IMPORT_LIB, "main.aql": 'import "lib/util.aql"\nx = 1 +\n'},
    "lexical": {"lib/util.aql": "a = 1 $ 2\n", "main.aql": 'import "lib/util.aql"\nb = 3 ~\n'},
    "runtime": {"lib/util.aql": "get(xs, i) = xs[i]\n", "main.aql": 'import "lib/util.aql"\nprint(get(["a"], 5))\nprint(7 // len(""))\n'},
    "bad": {"lib/util.aql": IMPORT_LIB, "main.aql": 'import "nope.aql"\nx = 1\nimport "lib/util.aql"\nimport x\n'},
    "warn": {"lib/util.aql": "count = 1\nf(x) = {\n  cuont = 2\n  return x\n}\n", "main.aql": 'import "lib/util.aql"\nprint(f(count))\n'},
}


def float_inputs() -> list[str]:
    """Hard cases (ties, subnormals, the largest double, overflow, long literals) and random doubles."""
    out = ["0.1", "0.3", "1e+16", "1e+22", "1e+23", "5e-324", "2.4e-324", "2.5e-324", "2.2250738585072014e-308",
           "2.225073858507201e-308", "1.7976931348623157e+308", "1.7976931348623159e+308", "1.8e308", "0.0",
           "-0.0", "inf", "-inf", "nan", "-2.5", "9007199254740993.0", "9007199254740995.0", "007.25", "1e-05",
           "9223372036854775807.0", "-9223372036854775808.0", "0." + "0" * 330 + "247", "1" + "0" * 400 + ".0",
           "0.1000000000000000055511151231257827021181583404541015625", "123.456e-3"]
    rng = random.Random(7)
    for _ in range(300):
        x = struct.unpack("<d", struct.pack("<Q", rng.getrandbits(64)))[0]
        if math.isfinite(x):
            out.append(repr(x))
        out.append(repr(rng.uniform(-1000, 1000)))
        d = "".join(rng.choice("0123456789") for _ in range(rng.randint(1, 30)))
        out.append(d[:3] + "." + d[3:] + "e" + str(rng.randint(-330, 310)))
    return out


def python_float_line(text: str) -> str:
    x = float(text)
    trunc = -2 ** 63 if x != x or x >= 2.0 ** 63 or x < -2.0 ** 63 else int(x)
    return f"{x!r} {(math.nan if x < 0 else math.sqrt(x))!r} {trunc}"


def compile_driver():
    tokens, errors, smap = load_program(os.path.join(ROOT, "selfhost", "aqlc.aql"))
    assert not errors, errors
    tree, errors = parse(tokens)
    assert not errors, errors
    program, errors = build_ast(tree)
    assert not errors, errors
    an = Analyzer(program, load_runtime(), smap.where)
    result = an.run()
    assert not result.errors, [smap.format(e) for e in result.errors]
    assert not result.warnings, [smap.format(e) for e in result.warnings]   # the compiler code is warning-free
    tac = generate(program, an, smap.real_line)
    optimize(tac)
    return tac


def reachable_copies(an, roots) -> list:
    """Every function copy the TAC generator reaches from `roots`, through the live copies."""
    seen = {}
    todo = [an.current(s) for s in roots]
    while todo:
        s = todo.pop()
        if id(s) not in seen:
            seen[id(s)] = s
            todo += [an.current(c) for c in s.callees.values()]
    return list(seen.values())


def expected(mode: str, path_arg: str, source: str) -> str:
    """What the Python compiler prints for --tokens / --tree, then the lexical and syntax errors."""
    tokens, errors = lex(source)
    if mode == "--tokens":
        lines = ["line:col\tkind\tlexeme"] + [str(t) for t in tokens]
    elif mode == "--tree":
        tree, syntax = parse(tokens)
        lines = [tree.format()]
        errors = errors + syntax
    else:                                                 # --ast / --symbols: only from a clean lex + parse
        tree, syntax = parse(tokens)
        errors = errors + syntax
        lines = []
        if not errors:
            program, errors = py_build_ast(tree)
            if mode == "--ast":
                lines = [format_ast(program)]
            elif not errors:                              # --symbols: scopes, then warnings and errors
                result = Analyzer(program).run()
                lines = ["\n\n".join(s.format() for s in result.scopes)]
                errors = result.warnings + result.errors
    lines += [e.format(path_arg, source) for e in errors]
    return "\n".join(lines) + "\n"


@unittest.skipUnless(os.name == "nt", "native .exe files run on Windows only")
class TestSelfHosted(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.makedirs(BUILD, exist_ok=True)
        cls.tac = compile_driver()
        cls.exe = os.path.join(BUILD, "aqlc.exe")
        build_exe(cls.tac, cls.exe)
        cls.extra = {}
        for name, data in (("tricky.aql", TRICKY), ("broken.aql", BROKEN), ("ast_cases.aql", AST_CASES),
                           ("folds.aql", FOLDS)):
            path = os.path.join(BUILD, name)
            with open(path, "wb") as fh:
                fh.write(data)
            cls.extra[name] = path

    def check(self, mode: str, path: str) -> None:
        with open(path, encoding="utf-8", newline="") as fh:
            source = fh.read()
        rel = os.path.relpath(path, ROOT).replace("\\", "/")
        want = expected(mode, rel, source)
        r = subprocess.run([self.exe, mode, rel], capture_output=True, cwd=ROOT, timeout=120)
        self.assertEqual(r.stdout.decode("utf-8"), want, f"{mode} {rel}")
        has_errors = want.count(": error: ") > 0
        self.assertEqual(r.returncode, 1 if has_errors else 0, rel)

    def files(self) -> list[str]:
        out = sorted(glob.glob(os.path.join(ROOT, "examples", "**", "*.aql"), recursive=True))
        out += sorted(glob.glob(os.path.join(ROOT, "tests", "programs", "*.aql")))
        out += [os.path.join(ROOT, "runtime", "runtime.aql")]
        # (not semantic/ir.aql: their --tree is over 20 MB of text, and the heap never frees)
        out += [os.path.join(ROOT, "selfhost", f + ".aql") for f in ("lexer", "parser", "floats", "ast", "types", "symtab", "optimize")]
        return out + list(self.extra.values())

    def test_tokens(self):
        for path in self.files():
            with self.subTest(path=path):
                self.check("--tokens", path)

    def test_tree(self):
        for path in self.files():
            with self.subTest(path=path):
                self.check("--tree", path)

    def test_ast(self):
        for path in self.files():
            with self.subTest(path=path):
                self.check("--ast", path)

    def test_symbols(self):
        for path in self.files():
            with self.subTest(path=path):
                self.check("--symbols", path)

    def test_semantic_rules(self):
        """Every passing and failing program of the semantic rule table, through the Aql checker."""
        from test_semantic import RULES
        path = os.path.join(BUILD, "rule.aql")
        for rule, good, bad, _ in RULES:
            for case, src in (("passes", good), ("fails", bad)):
                with open(path, "w", encoding="utf-8", newline="") as fh:
                    fh.write(src + "\n")
                with self.subTest(rule=rule, case=case):
                    self.check("--symbols", path)

    def test_no_stale_function_copies(self):
        """Regression (found by compiling this compiler): with long mutual recursion a call site
        could keep a provisional copy with stale `unknown` types; code must use live copies."""
        tokens, errors, smap = load_program(os.path.join(ROOT, "selfhost", "aqlc.aql"))
        program, _ = build_ast(parse(tokens)[0])
        an = Analyzer(program, load_runtime(), smap.where)
        an.run()
        copies = reachable_copies(an, an.main_callees.values())
        self.assertGreater(len(copies), 100)
        for s in copies:
            self.assertIs(an.current(s), s)
            self.assertFalse(s.provisional, s.scope.name)
            self.assertEqual([t for t in s.types.values() if t.kind in ("unknown", "error")], [], s.scope.name)

    @staticmethod
    def python_tac(path: str, opt: str):
        tokens, errors, smap = load_program(path)
        program, _ = build_ast(parse(tokens)[0])
        an = Analyzer(program, load_runtime(), smap.where)
        an.run()
        tac = generate(program, an, smap.real_line)
        if opt != "-O0":
            optimize(tac)
        return tac

    def tac_all(self, path: str, opt: str) -> str:
        """What the Python compiler generates for `path`: every function, runtime included."""
        return format_tac(self.python_tac(path, opt), include_runtime=True) + "\n"

    def python_asm(self, path: str, opt: str) -> str:
        """The Python compiler's --asm listing for `path`."""
        return build_exe(self.python_tac(path, opt), os.path.join(BUILD, "python_asm.exe")) + "\n"

    def test_asm(self):
        """--asm (encoder, register allocation, code generation, linked addresses) at -O0 and -O1."""
        files = sorted(glob.glob(os.path.join(ROOT, "examples", "*.aql")))
        files += sorted(glob.glob(os.path.join(ROOT, "tests", "programs", "*.aql"))) + [self.extra["folds.aql"]]
        for path in files:
            rel = os.path.relpath(path, ROOT).replace("\\", "/")
            for opt in ("-O0", "-O1"):
                with self.subTest(path=rel, opt=opt):
                    r = subprocess.run([self.exe, "--asm", opt, rel], capture_output=True, cwd=ROOT, timeout=120)
                    self.assertEqual(r.stdout.decode("utf-8"), self.python_asm(path, opt))

    def test_tac(self):
        """--tac at -O0 and -O1, and the full code of every runtime routine (--tac-all), on every program."""
        files = sorted(glob.glob(os.path.join(ROOT, "examples", "*.aql")))
        files += sorted(glob.glob(os.path.join(ROOT, "tests", "programs", "*.aql"))) + [self.extra["folds.aql"]]
        for path in files:
            rel = os.path.relpath(path, ROOT).replace("\\", "/")
            for opt in ("-O0", "-O1"):
                with self.subTest(path=rel, opt=opt):
                    r = subprocess.run([self.exe, "--tac-all", opt, rel], capture_output=True, cwd=ROOT, timeout=120)
                    self.assertEqual(r.stdout.decode("utf-8"), self.tac_all(path, opt))
                    py = subprocess.run([sys.executable, "aql.py", "--tac", opt, rel], capture_output=True, cwd=ROOT)
                    r = subprocess.run([self.exe, "--tac", opt, rel], capture_output=True, cwd=ROOT, timeout=120)
                    self.assertEqual(r.stdout, py.stdout.replace(b"\r\n", b"\n"))

    def aqlc_build(self, path: str, opt: str, compiler: str | None = None) -> bytes:
        """`aqlc build` (by default the compiler under test): returns the bytes of build/<name>.exe."""
        rel = os.path.relpath(path, ROOT).replace("\\", "/")
        r = subprocess.run([compiler or self.exe, "build", opt, rel], capture_output=True, cwd=ROOT, timeout=300)
        name = os.path.splitext(os.path.basename(path))[0]
        self.assertEqual(r.stdout, ("wrote build\\" + name + ".exe\n").encode(), rel)
        with open(os.path.join(ROOT, "build", name + ".exe"), "rb") as fh:
            return fh.read()

    def python_exe(self, path: str, opt: str) -> bytes:
        exe = os.path.join(BUILD, "python_build.exe")
        build_exe(self.python_tac(path, opt), exe, fast=opt == "-Ofast")
        with open(exe, "rb") as fh:
            return fh.read()

    def test_build(self):
        """`aqlc build` writes the very same .exe file as the Python compiler, byte for byte, also with
        -Ofast and on a program full of matrix products (the native kernel)."""
        files = sorted(glob.glob(os.path.join(ROOT, "examples", "*.aql")))
        files += sorted(glob.glob(os.path.join(ROOT, "tests", "programs", "*.aql"))) + [self.extra["folds.aql"]]
        files.append(os.path.join(BUILD, "kernel.aql"))
        with open(files[-1], "w", encoding="utf-8") as fh:
            fh.write(kernel_program(KERNEL_SHAPES, 7))
        for path in files:
            for opt in ("-O0", "-O1", "-Ofast"):
                with self.subTest(path=path, opt=opt):
                    self.assertEqual(self.aqlc_build(path, opt), self.python_exe(path, opt))

    def test_imports(self):
        """Programs with imports: the same output, errors (file, real line, source line) and .exe
        as `python aql.py` (whose errors go to stderr; the "N error(s)" count is left out)."""
        folder = os.path.join(BUILD, "imports")
        main = os.path.relpath(os.path.join(folder, "main.aql"), ROOT).replace("\\", "/")
        for case, files in IMPORT_CASES.items():
            shutil.rmtree(folder, ignore_errors=True)
            for rel, text in files.items():
                os.makedirs(os.path.dirname(os.path.join(folder, rel)), exist_ok=True)
                with open(os.path.join(folder, rel), "w", encoding="utf-8", newline="") as fh:
                    fh.write(text)
            for mode in (["--symbols"], ["--tac"], ["--asm", "-O0"], ["build"]) + ((["--tokens"],) if case == "ok" else ()):
                with self.subTest(case=case, mode=mode):
                    py = subprocess.run([sys.executable, "aql.py", *mode, main], capture_output=True, cwd=ROOT)
                    errors = [ln for ln in py.stderr.replace(b"\r\n", b"\n").splitlines(True) if not ln.endswith(b"error(s)\n")]
                    python_exe = None
                    if mode == ["build"] and py.returncode == 0:
                        with open(os.path.join(ROOT, "build", "main.exe"), "rb") as fh:
                            python_exe = fh.read()
                    r = subprocess.run([self.exe, *mode, main], capture_output=True, cwd=ROOT, timeout=120)
                    self.assertEqual(r.stdout, py.stdout.replace(b"\r\n", b"\n") + b"".join(errors))
                    self.assertEqual(r.returncode, py.returncode)
                    if python_exe is not None:
                        with open(os.path.join(ROOT, "build", "main.exe"), "rb") as fh:
                            self.assertEqual(fh.read(), python_exe)

    def test_float_conversions(self):
        """floats.aql against Python's float(), repr(), math.sqrt and int(), on hard and random values."""
        driver = os.path.join(BUILD, "floats_driver.aql")
        with open(driver, "wb") as fh:
            fh.write(FLOATS_DRIVER)
        tokens, errors, smap = load_program(driver)
        program, _ = build_ast(parse(tokens)[0])
        an = Analyzer(program, load_runtime(), smap.where)
        self.assertEqual(an.run().errors, [])
        tac = generate(program, an, smap.real_line)
        optimize(tac)
        exe = os.path.join(BUILD, "floats.exe")
        build_exe(tac, exe)
        inputs = float_inputs()
        data = os.path.join(BUILD, "floats.txt")
        with open(data, "w", encoding="utf-8", newline="") as fh:
            fh.write("\n".join(inputs) + "\n")
        r = subprocess.run([exe, data], capture_output=True, timeout=120)
        got = r.stdout.decode("utf-8").splitlines()
        self.assertEqual(len(got), len(inputs))
        for text, line in zip(inputs, got):
            self.assertEqual(line, python_float_line(text), text)

    def test_compiles_itself(self):
        """The self-hosted compiler's own source (its files joined, imports removed): same symbols,
        the same complete TAC (about 60,000 lines) and the same machine code (about 190,000 listing
        lines), unoptimized and optimized, as the Python compiler. Then the bootstrap (PLAN 8e): the
        .exe it builds from selfhost/aqlc.aql (with its imports) is the Python compiler's, and that
        .exe, run on its own source again, writes itself (stage 2 == stage 1)."""
        flat = os.path.join(BUILD, "aqlc_flat.aql")
        with open(flat, "w", encoding="utf-8", newline="") as out:
            for name in SELFHOST_FILES:
                with open(os.path.join(ROOT, "selfhost", name + ".aql"), encoding="utf-8", newline="") as fh:
                    out.writelines(line for line in fh if not line.startswith('import "'))
                out.write("\n")
        self.check("--symbols", flat)
        rel = os.path.relpath(flat, ROOT).replace("\\", "/")
        for opt in ("-O0", "-O1"):
            r = subprocess.run([self.exe, "--tac-all", opt, rel], capture_output=True, cwd=ROOT, timeout=300)
            mine = r.stdout.decode("utf-8")
            self.assertGreater(mine.count("\n"), 40000)
            self.assertEqual(mine, self.tac_all(flat, opt), opt)
            r = subprocess.run([self.exe, "--asm", opt, rel], capture_output=True, cwd=ROOT, timeout=300)
            self.assertEqual(r.stdout.decode("utf-8"), self.python_asm(flat, opt), opt)
        source = os.path.join(ROOT, "selfhost", "aqlc.aql")
        stage1 = self.aqlc_build(source, "-O1")
        self.assertEqual(stage1, self.python_exe(source, "-O1"))
        stage1_exe = os.path.join(BUILD, "stage1.exe")
        with open(stage1_exe, "wb") as fh:
            fh.write(stage1)
        self.assertEqual(self.aqlc_build(source, "-O1", stage1_exe), stage1)

    def test_error_files_really_have_errors(self):
        self.assertGreaterEqual(len(lex(TRICKY.decode("utf-8"))[1]), 8)
        self.assertGreaterEqual(len(parse(lex(BROKEN.decode("utf-8"))[0])[1]), 8)

    def test_tree_of_every_prefix(self):
        """Panic mode on hundreds of broken programs: every example cut off after each character."""
        for name in ("phases.aql", "fact.aql", "vectors.aql"):
            with open(os.path.join(ROOT, "examples", name), encoding="utf-8", newline="") as fh:
                source = fh.read()
            for cut in range(1, len(source), 3):
                path = os.path.join(BUILD, "prefix.aql")
                with open(path, "w", encoding="utf-8", newline="") as fh:
                    fh.write(source[:cut])
                with self.subTest(example=name, cut=cut):
                    self.check("--tree", path)

    def test_interpreter_agrees(self):
        """Both back ends: the interpreted compiler prints the same as the .exe."""
        rel = os.path.relpath(self.extra["broken.aql"], ROOT).replace("\\", "/")
        cwd = os.getcwd()
        os.chdir(ROOT)
        try:
            out, code = run(self.tac, argv=["--tree", rel])
        finally:
            os.chdir(cwd)
        r = subprocess.run([self.exe, "--tree", rel], capture_output=True, cwd=ROOT, timeout=120)
        self.assertEqual((out, code), (r.stdout, r.returncode))


if __name__ == "__main__":
    unittest.main()
