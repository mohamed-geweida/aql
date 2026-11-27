"""Phase 8e: the self-hosted compiler (selfhost/aqlc.aql, written in Aql) must print exactly what
the Python compiler prints: --tokens like aqlc/lexer.py, --tree like aqlc/ll1_parser.py, and the
same lexical/syntax errors in the standard format."""
import glob
import os
import subprocess
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_run import ROOT  # noqa: E402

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
more = [100000000000000000000.0, 123456789012345.0, 3.14159, 0.5]
s = ["tab\\n", "q'uote", "d\\"q", "both'\\"", "back\\\\slash"]
g(v) = v |> h(2) |> k
m[0:2, ::-1] = v[1:]
'''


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
        for name, data in (("tricky.aql", TRICKY), ("broken.aql", BROKEN), ("ast_cases.aql", AST_CASES)):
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
        out += [os.path.join(ROOT, "selfhost", f) for f in ("lexer.aql", "parser.aql", "ast.aql", "types.aql", "symtab.aql")]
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

    def tac_all(self, path: str) -> str:
        """What the Python compiler generates for `path`: every function, runtime included."""
        tokens, errors, smap = load_program(path)
        program, _ = build_ast(parse(tokens)[0])
        an = Analyzer(program, load_runtime(), smap.where)
        an.run()
        return format_tac(generate(program, an, smap.real_line), include_runtime=True) + "\n"

    def test_tac(self):
        """--tac -O0, and the full code of every runtime routine (--tac-all), on every program."""
        files = sorted(glob.glob(os.path.join(ROOT, "examples", "*.aql")))
        files += sorted(glob.glob(os.path.join(ROOT, "tests", "programs", "*.aql")))
        for path in files:
            rel = os.path.relpath(path, ROOT).replace("\\", "/")
            with self.subTest(path=rel):
                r = subprocess.run([self.exe, "--tac-all", "-O0", rel], capture_output=True, cwd=ROOT, timeout=120)
                self.assertEqual(r.stdout.decode("utf-8"), self.tac_all(path))
                py = subprocess.run([sys.executable, "aql.py", "--tac", "-O0", rel], capture_output=True, cwd=ROOT)
                r = subprocess.run([self.exe, "--tac", "-O0", rel], capture_output=True, cwd=ROOT, timeout=120)
                self.assertEqual(r.stdout, py.stdout.replace(b"\r\n", b"\n"))

    def test_compiles_itself(self):
        """The self-hosted compiler's own source (its files joined, imports removed): same symbols
        and the same complete TAC (about 53,000 lines) as the Python compiler."""
        flat = os.path.join(BUILD, "aqlc_flat.aql")
        with open(flat, "w", encoding="utf-8", newline="") as out:
            for name in ("lexer", "parser", "ast", "types", "symtab", "semantic", "ir", "aqlc"):
                with open(os.path.join(ROOT, "selfhost", name + ".aql"), encoding="utf-8", newline="") as fh:
                    out.writelines(line for line in fh if not line.startswith('import "'))
                out.write("\n")
        self.check("--symbols", flat)
        rel = os.path.relpath(flat, ROOT).replace("\\", "/")
        r = subprocess.run([self.exe, "--tac-all", "-O0", rel], capture_output=True, cwd=ROOT, timeout=300)
        mine = r.stdout.decode("utf-8")
        self.assertGreater(mine.count("\n"), 40000)
        self.assertEqual(mine, self.tac_all(flat))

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
