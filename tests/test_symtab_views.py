"""The four symbol table organizations used by the IDE (SPEC §9)."""
import unittest

from aqlc.ast_nodes import build_ast
from aqlc.ir import load_runtime
from aqlc.lexer import lex
from aqlc.ll1_parser import parse
from aqlc.semantic import Analyzer
from aqlc.symtab import Symbol
from aqlc.symtab_views import build_tables, references, symbol_rows

NAMES = ["m", "c", "x", "a", "e", "t", "z"]


class TestViews(unittest.TestCase):
    def setUp(self):
        symbols = [Symbol(n, "variable", line=i + 1) for i, n in enumerate(NAMES)]
        self.unordered, self.ordered, self.hashed, self.tree = build_tables(symbols)

    def test_all_find_every_name_and_miss_others(self):
        for table in (self.unordered, self.ordered, self.hashed, self.tree):
            for name in NAMES:
                self.assertEqual(table.lookup(name)[0].name, name)
            for name in ("b", "zz", ""):
                self.assertIsNone(table.lookup(name)[0])

    def test_structure_and_comparisons(self):
        self.assertEqual([s.name for s in self.unordered.items], NAMES)
        self.assertEqual([s.name for s in self.ordered.items], sorted(NAMES))
        self.assertEqual(self.unordered.lookup("z")[1], len(NAMES))
        self.assertEqual(self.ordered.lookup("m")[1], 1)          # "m" is the middle of 7
        self.assertEqual(self.tree.lookup("m")[1], 1)             # "m" was added first: the root
        self.assertEqual(self.tree.lookup("a")[1], 3)             # m -> c -> a

    def test_duplicates_and_empty(self):
        twice = [Symbol("a", "variable"), Symbol("a", "variable")]
        unordered, ordered, _, tree = build_tables(twice)
        self.assertEqual((len(unordered.items), len(ordered.items)), (1, 1))
        self.assertIsNone(tree.root.left or tree.root.right)
        for table in build_tables([]):
            self.assertEqual(table.lookup("a"), (None, 0))


class TestRows(unittest.TestCase):
    def test_columns(self):
        source = ("x = [[1, 2], [3, 4]]\n"
                  "f(a) = a + n\n"
                  "n = 5\n"
                  "n = n + 1\n"
                  "print(f(n), x)\n")
        program, _ = build_ast(parse(lex(source)[0])[0])
        result = Analyzer(program, load_runtime()).run()
        self.assertEqual(result.errors, [])
        refs = references(program)
        scopes = {s.name: symbol_rows(s, refs) for s in result.scopes}
        rows = scopes["global"]
        self.assertEqual(rows["x"], ("x", "0x0000", "matrix[2,2]", "2D: 2 x 2", "1", "5"))
        self.assertEqual(rows["n"], ("n", "0x0008", "int", "0 (scalar)", "3", "2, 4, 5"))
        self.assertEqual(rows["f"][1], "-")
        self.assertEqual(rows["f"][4:], ("2", "5"))
        self.assertEqual(scopes["f(int) -> int"]["a"][4:], ("2", "2"))


if __name__ == "__main__":
    unittest.main()
