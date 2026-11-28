"""Phase 1b: grammar as data, FIRST/FOLLOW, LL(1) table, left-recursion removal."""
import unittest

from aqlc.grammar import (END, EPS, Grammar, aql_grammar, format_first_follow, format_ll1_table,
                          original_expression_grammar, parse_rules, remove_left_recursion_and_factor)


class TestGrammar(unittest.TestCase):
    def setUp(self):
        self.g = aql_grammar()

    def test_size_and_no_conflicts(self):
        self.assertEqual(len(self.g.nonterminals), 48)        # 45 until Phase 8c (Record), 46 until 9c (train options)
        self.assertEqual(self.g.conflicts(), [])

    def test_first_sets(self):
        f = self.g.first
        self.assertEqual(f["RelOp"], {"==", "!=", "<", ">", "<=", ">="})
        self.assertEqual(f["Primary"], {"num", "str", "true", "false", "id", "(", "["})
        self.assertEqual(f["Unary"], f["Primary"] | {"-", "predict"})
        self.assertEqual(f["Expr"], f["Unary"] | {"not"})
        self.assertEqual(f["Stmt"], {"id", "if", "while", "for", "return", "model", "train", "record", "{"})
        self.assertEqual(f["StmtList"], f["Stmt"] | {EPS})
        self.assertEqual(f["SliceEnd"], f["Expr"] | {":", EPS})

    def test_follow_sets(self):
        fo = self.g.follow
        self.assertEqual(fo["Program"], {END})
        self.assertEqual(fo["StmtList"], {END, "}"})
        self.assertIn("else", fo["Block"])
        self.assertIn("DOTDOT", fo["Expr"])
        self.assertIn("epochs", fo["Expr"])
        self.assertIn(")", fo["Expr"])
        # Expr -> Or PipeRest: FOLLOW(Or) = FIRST(PipeRest) - ε  +  FOLLOW(Expr)
        self.assertEqual(fo["Or"], fo["Expr"] | {"PIPE"})
        self.assertTrue({"PIPE", "or"} <= fo["And"])

    def test_non_ll1_grammar_is_rejected_with_cell(self):
        g = Grammar(parse_rules("S -> a b | a c"), "S")
        conflicts = g.conflicts()
        self.assertEqual(len(conflicts), 1)
        self.assertIn("M[S, a]", conflicts[0])
        self.assertIn("S -> a b", conflicts[0])
        self.assertIn("S -> a c", conflicts[0])

    def test_left_recursion_removal_gives_the_ll1_rules(self):
        original = original_expression_grammar()
        self.assertIn(("Add", "+", "Mul"), original["Add"])     # really left-recursive
        transformed, steps = remove_left_recursion_and_factor(original)
        self.assertEqual(len(steps), 7)
        for a, alts in transformed.items():
            self.assertEqual(alts, self.g.rules[a], a)
        self.assertEqual(remove_left_recursion_and_factor(transformed)[1], [])

    def test_printing(self):
        self.assertIn("FOLLOW", format_first_follow(self.g))
        self.assertIn("Conflicts: 0", format_ll1_table(self.g))


if __name__ == "__main__":
    unittest.main()
