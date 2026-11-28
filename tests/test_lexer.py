"""Phase 1a: the hand-written DFA lexer."""
import unittest

from aqlc import lexer
from aqlc.lexer import lex
from aqlc.tokens import KEYWORDS


def kinds(src: str) -> list[str]:
    tokens, errors = lex(src)
    assert not errors, errors
    return [t.kind for t in tokens]


class TestLexer(unittest.TestCase):
    def test_keywords(self):
        words = "if else while for in return model train on epochs alpha seed batch optimizer predict and or not true false record import"
        self.assertEqual(set(words.split()), KEYWORDS)
        self.assertEqual(kinds(words), words.split() + ["$"])
        self.assertEqual(kinds("rate iffy _x1"), ["id", "id", "id", "$"])

    def test_every_operator(self):
        ops = "|> .. // == != <= >= = + - * / % @ < > ( ) [ ] { } , : ."
        expected = ["PIPE", "DOTDOT"] + ops.split()[2:-1] + ["DOT", "$"]
        self.assertEqual(kinds(ops), expected)

    def test_longest_match_without_spaces(self):
        self.assertEqual(kinds("a|>b//c==d!=e<=f>=g"),
                         ["id", "PIPE", "id", "//", "id", "==", "id", "!=", "id", "<=", "id", ">=", "id", "$"])
        self.assertEqual(kinds("::"), [":", ":", "$"])

    def test_numbers_and_dots(self):
        toks, _ = lex("0..10 1.5 m.T 5.")
        self.assertEqual([t.kind for t in toks], ["num", "DOTDOT", "num", "num", "id", "DOT", "id", "num", "DOT", "$"])
        self.assertEqual(toks[0].value, 0)
        self.assertEqual(toks[3].value, 1.5)
        self.assertIsInstance(toks[3].value, float)

    def test_slice_step(self):
        self.assertEqual(kinds("v[::2]"), ["id", "[", ":", ":", "num", "]", "$"])

    def test_strings(self):
        toks, errors = lex(r'"a\"b\\c\nd"')
        self.assertEqual(errors, [])
        self.assertEqual(toks[0].kind, "str")
        self.assertEqual(toks[0].value, 'a"b\\c\nd')

    def test_unterminated_string(self):
        toks, errors = lex('x = "abc\ny = 1')
        self.assertEqual([(e.line, e.col) for e in errors], [(1, 5)])
        self.assertIn("unterminated string", errors[0].message)
        self.assertEqual([t.kind for t in toks], ["id", "=", "id", "=", "num", "$"])

    def test_comments_and_positions(self):
        toks, _ = lex("# hi\n  x = 1 # tail\ny")
        self.assertEqual([(t.kind, t.line, t.col) for t in toks],
                         [("id", 2, 3), ("=", 2, 5), ("num", 2, 7), ("id", 3, 1), ("$", 3, 2)])

    def test_crlf(self):
        toks, errors = lex("a = 1\r\nb = 2\r\n")
        self.assertEqual(errors, [])
        self.assertEqual([(t.lexeme, t.line, t.col) for t in toks[:-1]],
                         [("a", 1, 1), ("=", 1, 3), ("1", 1, 5), ("b", 2, 1), ("=", 2, 3), ("2", 2, 5)])

    def test_all_errors_reported_and_lexer_continues(self):
        toks, errors = lex("a = 1 $ 2\nb ! c & d | e")
        self.assertEqual([(e.line, e.col) for e in errors], [(1, 7), (2, 3), (2, 7), (2, 11)])
        self.assertEqual([t.lexeme for t in toks[:-1]], ["a", "=", "1", "2", "b", "c", "d", "e"])

    def test_unknown_escape(self):
        _, errors = lex(r'"a\qb"')
        self.assertEqual([(e.line, e.col) for e in errors], [(1, 3)])

    def test_dfa_is_explicit_data(self):
        for (state, _), target in lexer.TRANSITIONS.items():
            self.assertIn(state, lexer.STATES)
            self.assertTrue(target is None or target in lexer.STATES)
        self.assertTrue(lexer.ACCEPTING <= set(lexer.STATES))


if __name__ == "__main__":
    unittest.main()
