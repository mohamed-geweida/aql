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
        self.assertIn("45 non-terminals", r.stdout)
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

    def test_slr_traces_book_example(self):
        r = run("--slr", os.path.join(ROOT, "examples", "phases.aql"))
        self.assertIn("SLR(1) parse of: initial + rate * 60", r.stdout)
        self.assertIn("Conflicts: 0", r.stdout)


if __name__ == "__main__":
    unittest.main()
