"""Phase 8e: `import "file.aql"` (SPEC §7a): tokens of imported files are spliced in before
parsing; each file once; errors name the right file and line."""
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

LIB = '''# a small library
LIMIT = 3
record Pair(a, b)
twice(x) = x * 2
first(p) = p.a
'''
MAIN = '''import "lib/util.aql"
import "lib/util.aql"
p = Pair(twice(LIMIT), "x")
print(first(p), p.b)
'''


def aql(*args: str, cwd: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, os.path.join(ROOT, "aql.py"), *args], capture_output=True,
                          encoding="utf-8", cwd=cwd)


class TestImports(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.dir, "lib"))

    def write(self, name: str, text: str) -> None:
        with open(os.path.join(self.dir, name), "w", encoding="utf-8") as fh:
            fh.write(text)

    def test_import_once_and_run(self):
        self.write("lib/util.aql", LIB)
        self.write("main.aql", MAIN)
        r = aql("run", "main.aql", cwd=self.dir)
        self.assertEqual((r.returncode, r.stdout, r.stderr), (0, "6 x\n", ""))

    def test_errors_name_the_imported_file(self):
        self.write("lib/util.aql", LIB + 'bad(x) = x + "s"\n')
        self.write("main.aql", MAIN + "y = bad(1)\n")
        r = aql("run", "main.aql", cwd=self.dir)
        self.assertEqual(r.returncode, 1)
        self.assertIn("main.aql:5:5: error: bad(x), lib/util.aql line 6: cannot add int + str", r.stderr)
        self.write("lib/util.aql", "oops = )\n" + LIB)
        r = aql("run", "main.aql", cwd=self.dir)
        # a syntax error inside the imported file: its own name, line, source line and caret
        self.assertIn("lib/util.aql:1:8: error: expected an expression, found ')'\noops = )\n       ^", r.stderr)

    def test_runtime_error_line_inside_imported_file(self):
        self.write("lib/util.aql", "get(xs, i) = xs[i]\n")
        self.write("main.aql", 'import "lib/util.aql"\nprint(get(["a"], 5))\n')
        r = aql("run", "main.aql", cwd=self.dir)
        self.assertEqual((r.returncode, r.stdout), (1, "runtime error line 1: index 5 is out of range for size 1\n"))

    def test_bad_imports(self):
        self.write("main.aql", 'import "nope.aql"\nx = 1\nimport "lib/util.aql"\nimport x\n')
        self.write("lib/util.aql", LIB)
        r = aql("run", "main.aql", cwd=self.dir)
        self.assertIn('main.aql:1:1: error: cannot import "nope.aql": file not found', r.stderr)
        self.assertIn("main.aql:3:1: error: import must come before all other statements", r.stderr)
        self.assertIn("main.aql:4:1: error: import needs a file name in quotes", r.stderr)

    def test_tokens_show_imported_file(self):
        self.write("lib/util.aql", "LIMIT = 3\n")
        self.write("main.aql", 'import "lib/util.aql"\nx = LIMIT\n')
        r = aql("--tokens", "main.aql", cwd=self.dir)
        self.assertIn("lib/util.aql:1:1\tid\t'LIMIT'", r.stdout)
        self.assertIn("2:1\tid\t'x'", r.stdout)


if __name__ == "__main__":
    unittest.main()
