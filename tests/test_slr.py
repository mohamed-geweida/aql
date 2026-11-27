"""Phase 1d: SLR(1) generator on the left-recursive expression grammar."""
import unittest

from aqlc import slr_generator as slr
from aqlc.lexer import lex


class TestSLR(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = slr.build()

    def test_augmented_left_recursive_grammar(self):
        g = self.t.grammar
        self.assertEqual(g.productions[0], ("Expr'", ("Expr",)))
        self.assertIn(("Add", "+", "Mul"), g.rules["Add"])

    def test_closure_and_goto(self):
        g = self.t.grammar
        i0 = self.t.states[0]
        self.assertEqual(i0, slr.closure(g, {(0, 0)}))
        lhs_in_i0 = {g.productions[p][0] for p, _ in i0}
        self.assertTrue({"Expr", "Or", "Add", "Mul", "Primary"} <= lhs_in_i0)
        self.assertEqual(self.t.states[self.t.goto[(0, "Expr")]], slr.goto(g, i0, "Expr"))

    def test_no_conflicts(self):
        self.assertEqual(self.t.conflicts, [])
        self.assertIn("Conflicts: 0", slr.format_tables(self.t))

    def test_trace_a_plus_b_times_c(self):
        ok, rows = slr.parse(self.t, lex("a + b * c")[0])
        self.assertTrue(ok)
        actions = [r.split("|")[-1].strip() for r in rows[1:]]
        reduces = [a for a in actions if a.startswith("reduce") and "ε" not in a]
        # `*` binds tighter: Mul -> Mul * Unary is reduced before Add -> Add + Mul.
        self.assertLess(reduces.index("reduce Mul -> Mul * Unary"), reduces.index("reduce Add -> Add + Mul"))
        self.assertEqual(actions[-1], "accept")

    def test_rejects_bad_expression(self):
        ok, rows = slr.parse(self.t, lex("a + * b")[0])
        self.assertFalse(ok)
        self.assertTrue(rows[-1].endswith("error"))

    def test_conflict_is_reported(self):
        # Ambiguous E -> E + E | id has a shift/reduce conflict on '+'.
        from aqlc.grammar import Grammar, parse_rules
        t = slr.build(Grammar(parse_rules("E' -> E\nE -> E + E | id"), "E'"))
        self.assertTrue(any("shift/reduce" in c and "'+'" in c for c in t.conflicts))


if __name__ == "__main__":
    unittest.main()
