"""Phase 2b: own hash table with chaining, nested scopes."""
import unittest

from aqlc.symtab import BUCKETS, HashTable, Scope, Symbol, hash_name
from aqlc.types import INT


class TestSymtab(unittest.TestCase):
    def test_hash_is_fixed_and_in_range(self):
        h = 0
        for c in "total":
            h = (h * 31 + ord(c)) % BUCKETS
        self.assertEqual(hash_name("total"), h)
        for name in ("a", "position", "x1", "_"):
            self.assertTrue(0 <= hash_name(name) < BUCKETS)

    def test_chaining(self):
        t = HashTable(1)                      # one bucket: everything chains
        for name in ("a", "b", "c"):
            self.assertTrue(t.insert(Symbol(name, "variable")))
        self.assertEqual([s.name for s in t.buckets[0]], ["a", "b", "c"])
        self.assertEqual(t.lookup("b").name, "b")
        self.assertIsNone(t.lookup("d"))
        self.assertFalse(t.insert(Symbol("a", "variable")))

    def test_not_a_dict(self):
        self.assertIsInstance(HashTable().buckets, list)

    def test_scopes_walk_outward(self):
        g = Scope("global")
        g.insert(Symbol("x", "variable", INT))
        f = Scope("f(int)", g)
        f.insert(Symbol("n", "parameter", INT))
        self.assertEqual(f.lookup("x").kind, "variable")
        self.assertIsNone(f.lookup_local("x"))
        self.assertIsNone(g.lookup("n"))

    def test_format(self):
        s = Scope("global")
        s.insert(Symbol("x", "variable", INT))
        text = s.format()
        self.assertIn("1 symbols", text)
        self.assertIn(f"bucket {hash_name('x'):2}: [x : variable int]", text)


if __name__ == "__main__":
    unittest.main()
