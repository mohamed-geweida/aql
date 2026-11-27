"""Phase 1c: table-driven LL(1) parser, parse tree, trace, panic-mode recovery, error format."""
import glob
import os
import unittest

from aqlc.lexer import lex
from aqlc.ll1_parser import parse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VALID = sorted(glob.glob(os.path.join(ROOT, "examples", "*.aql")))


def read(path: str) -> str:
    with open(path, encoding="utf-8", newline="") as fh:
        return fh.read()


def parse_source(src: str):
    tokens, lex_errors = lex(src)
    assert not lex_errors, lex_errors
    return parse(tokens)


class TestParser(unittest.TestCase):
    def test_all_examples_parse(self):
        self.assertTrue(VALID)
        for path in VALID + [os.path.join(ROOT, "examples", "errors", f) for f in ("types.aql", "shape_mismatch.aql")]:
            with self.subTest(path=path):
                _, errors = parse_source(read(path))
                self.assertEqual(errors, [])

    def test_book_example_tree(self):
        tree, errors = parse_source("position = initial + rate * 60")
        self.assertEqual(errors, [])
        self.assertEqual([t.lexeme for t in tree.leaves()], ["position", "=", "initial", "+", "rate", "*", "60"])
        text = tree.format()
        self.assertTrue(text.startswith("Program\n  StmtList\n    Stmt\n      IdStmt\n        id 'position'"))
        self.assertIn("MulRest", text)

    def test_trace_rows(self):
        steps: list[str] = []
        parse(lex("x = 1")[0], steps)
        self.assertIn("output Program -> StmtList", steps[0])
        self.assertIn("match id", "".join(steps))
        self.assertTrue(steps[-1].endswith("accept"))

    def test_many_syntax_errors_all_reported(self):
        path = os.path.join(ROOT, "examples", "errors", "many_syntax.aql")
        src = read(path)
        _, errors = parse_source(src)
        self.assertEqual([(e.line, e.col) for e in errors], [(3, 1), (3, 8), (5, 1)])
        self.assertEqual(errors[2].message, "expected ')', found 'print'")
        self.assertEqual(errors[1].format("many_syntax.aql", src),
                         "many_syntax.aql:3:8: error: expected an expression, found '{'\n"
                         "if x > { print(x) }\n"
                         "       ^")

    def test_recovery_continues_after_block(self):
        _, errors = parse_source("while { x = }\ny = 2\nz = * 3\n")
        self.assertEqual([(e.line, e.col) for e in errors], [(1, 7), (3, 5)])

    def test_stray_close_brace(self):
        _, errors = parse_source("x = 1 }\ny = 2 }")
        self.assertEqual([(e.line, e.col) for e in errors], [(1, 7), (2, 7)])

    def test_comparison_does_not_chain(self):
        _, errors = parse_source("ok = a < b < c")
        self.assertEqual(len(errors), 1)

    def test_recovery_always_terminates(self):
        # Every prefix of every example must parse to an end (maybe with errors) — no infinite loop.
        for path in VALID:
            tokens, _ = lex(read(path))
            for cut in range(len(tokens)):
                parse(tokens[:cut] + [tokens[-1]])


if __name__ == "__main__":
    unittest.main()
