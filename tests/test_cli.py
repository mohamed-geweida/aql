"""Phase 1 acceptance: every CLI flag works on every example file."""
import glob
import os
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = sorted(glob.glob(os.path.join(ROOT, "examples", "**", "*.aql"), recursive=True))


def run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, os.path.join(ROOT, "aql.py"), *args],
                          capture_output=True, encoding="utf-8", cwd=ROOT)


class TestCLI(unittest.TestCase):
    def test_grammar_flags(self):
        r = run("--grammar", "--first-follow", "--ll1-table")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("48 non-terminals", r.stdout)
        self.assertIn("remove left recursion: Add -> Add + Mul", r.stdout)

    def test_every_flag_on_every_example(self):
        for path in FILES:
            bad = os.path.basename(os.path.dirname(path)) == "errors"
            for flag in ("--tokens", "--tree", "--trace", "--slr", "--ast", "--symbols"):
                with self.subTest(path=path, flag=flag):
                    r = run(flag, path)
                    self.assertEqual(r.returncode, 1 if bad else 0, r.stderr)
                    if not bad or flag not in ("--ast", "--symbols"):   # no semantic output after errors
                        self.assertTrue(r.stdout)
                    if path.endswith("many_syntax.aql"):
                        self.assertIn("many_syntax.aql:5:1: error: expected ')'", r.stderr)
                        self.assertIn("3 error(s)", r.stderr)

    def test_run_command(self):
        r = subprocess.run([sys.executable, os.path.join(ROOT, "aql.py"), "run", "-O0",
                            os.path.join(ROOT, "examples", "hello.aql")], capture_output=True, cwd=ROOT)
        with open(os.path.join(ROOT, "tests", "golden", "hello.out"), "rb") as fh:
            self.assertEqual((r.returncode, r.stdout), (0, fh.read()))
        r = run("run", os.path.join(ROOT, "examples", "errors", "types.aql"))
        self.assertEqual((r.returncode, r.stdout), (1, ""))             # compile errors: nothing runs
        self.assertIn("2 error(s)", r.stderr)

    def test_run_time_error_exit_code(self):
        path = os.path.join(ROOT, "build", "_runtime_error_test.aql")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("x = 0\nprint(1)\nprint(5 % x)\n")
        try:
            r = run("run", path)
        finally:
            os.remove(path)
        self.assertEqual(r.returncode, 1)
        self.assertEqual(r.stdout.replace("\r\n", "\n"), "1\nruntime error line 3: integer division or modulo by zero\n")

    @unittest.skipUnless(os.name == "nt", "native .exe files run on Windows only")
    def test_build_command(self):
        r = run("build", os.path.join(ROOT, "examples", "hello.aql"))
        self.assertEqual(r.returncode, 0, r.stderr)
        exe = os.path.join(ROOT, "build", "hello.exe")
        self.assertIn("wrote " + os.path.join("build", "hello.exe"), r.stdout)
        native = subprocess.run([exe], capture_output=True)
        with open(os.path.join(ROOT, "tests", "golden", "hello.out"), "rb") as fh:
            self.assertEqual((native.returncode, native.stdout), (0, fh.read()))
        self.assertIn("call qword [rip+WriteFile]", run("--asm", os.path.join(ROOT, "examples", "hello.aql")).stdout)

    def test_tac_flag(self):
        r = run("--tac", "-O0", os.path.join(ROOT, "examples", "phases.aql"))
        self.assertIn("t1 = inttofloat(60)", r.stdout)
        self.assertIn("position = 160.0", run("--tac", os.path.join(ROOT, "examples", "phases.aql")).stdout)

    def test_slr_traces_book_example(self):
        r = run("--slr", os.path.join(ROOT, "examples", "phases.aql"))
        self.assertIn("SLR(1) parse of: initial + rate * 60", r.stdout)
        self.assertIn("Conflicts: 0", r.stdout)


if __name__ == "__main__":
    unittest.main()
