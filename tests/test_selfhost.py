"""Phase 8e: the self-hosted compiler parts (written in Aql) must match the Python compiler exactly."""
import glob
import os
import subprocess
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_run import ROOT, compile_tac  # noqa: E402

from aqlc.codegen_x64 import build_exe  # noqa: E402
from aqlc.interpreter import run  # noqa: E402
from aqlc.lexer import lex  # noqa: E402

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


def expected_output(path_arg: str, source: str) -> str:
    """What `aql --tokens` prints, plus the lexical errors in the standard format."""
    tokens, errors = lex(source)
    lines = ["line:col\tkind\tlexeme"] + [str(t) for t in tokens]
    lines += [e.format(path_arg, source) for e in errors]
    return "\n".join(lines) + "\n"


@unittest.skipUnless(os.name == "nt", "native .exe files run on Windows only")
class TestSelfHostedLexer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.makedirs(BUILD, exist_ok=True)
        with open(os.path.join(ROOT, "selfhost", "lexer.aql"), encoding="utf-8") as fh:
            cls.tac = compile_tac(fh.read())
        cls.exe = os.path.join(BUILD, "lexer.exe")
        build_exe(cls.tac, cls.exe)
        cls.tricky = os.path.join(BUILD, "tricky.aql")
        with open(cls.tricky, "wb") as fh:
            fh.write(TRICKY)

    def check(self, path: str) -> None:
        with open(path, encoding="utf-8", newline="") as fh:
            source = fh.read()
        rel = os.path.relpath(path, ROOT).replace("\\", "/")
        want = expected_output(rel, source)
        r = subprocess.run([self.exe, rel], capture_output=True, cwd=ROOT, timeout=120)
        self.assertEqual(r.stdout.decode("utf-8"), want, rel)
        self.assertEqual(r.returncode, 1 if lex(source)[1] else 0)

    def test_every_aql_file(self):
        files = sorted(glob.glob(os.path.join(ROOT, "examples", "**", "*.aql"), recursive=True))
        files += sorted(glob.glob(os.path.join(ROOT, "tests", "programs", "*.aql")))
        files += [os.path.join(ROOT, "runtime", "runtime.aql"), os.path.join(ROOT, "selfhost", "lexer.aql")]
        for path in files:
            with self.subTest(path=path):
                self.check(path)

    def test_lexical_errors(self):
        tokens, errors = lex(TRICKY.decode("utf-8"))
        self.assertGreaterEqual(len(errors), 8)          # the file really exercises the error paths
        self.check(self.tricky)

    def test_interpreter_agrees(self):
        """Both back ends: the interpreted lexer prints the same as the .exe."""
        rel = os.path.relpath(self.tricky, ROOT).replace("\\", "/")
        cwd = os.getcwd()
        os.chdir(ROOT)
        try:
            out, code = run(self.tac, argv=[rel])
        finally:
            os.chdir(cwd)
        r = subprocess.run([self.exe, rel], capture_output=True, cwd=ROOT, timeout=120)
        self.assertEqual((out, code), (r.stdout, r.returncode))


if __name__ == "__main__":
    unittest.main()
