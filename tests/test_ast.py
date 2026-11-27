"""Phase 2a: parse tree -> AST."""
import unittest

from aqlc.ast_nodes import (Assign, Binary, Call, ExprStmt, FuncDef, If, Index, IndexAssign, Name, Num,
                            Return, Slice, Unary, VectorLit, build_ast, format_ast)
from aqlc.lexer import lex
from aqlc.ll1_parser import parse


def ast(src: str):
    tree, errors = parse(lex(src)[0])
    assert not errors, errors
    return build_ast(tree)


def value(src: str):
    program, errors = ast("x = " + src)
    assert not errors, errors
    return program.body[0].value


def shape(e) -> str:
    """Compact prefix form for checking tree shape."""
    if isinstance(e, Binary):
        return f"({e.op} {shape(e.left)} {shape(e.right)})"
    if isinstance(e, Unary):
        return f"({e.op} {shape(e.operand)})"
    if isinstance(e, Name):
        return e.name
    if isinstance(e, Num):
        return str(e.value)
    if isinstance(e, Call):
        return f"{e.name}(" + ", ".join(shape(a) for a in e.args) + ")"
    if isinstance(e, Slice):
        return ":".join("" if p is None else shape(p) for p in (e.start, e.stop, e.step))
    if isinstance(e, Index):
        return shape(e.base) + "[" + ", ".join(shape(i) for i in e.items) + "]"
    raise AssertionError(e)


class TestAST(unittest.TestCase):
    def test_left_associativity(self):
        self.assertEqual(shape(value("a - b - c")), "(- (- a b) c)")
        self.assertEqual(shape(value("a / b / c")), "(/ (/ a b) c)")
        self.assertEqual(shape(value("a or b or c")), "(or (or a b) c)")

    def test_precedence(self):
        self.assertEqual(shape(value("a + b * c")), "(+ a (* b c))")
        self.assertEqual(shape(value("not a < b and c")), "(and (not (< a b)) c)")
        self.assertEqual(shape(value("-a @ b")), "(@ (- a) b)")

    def test_pipe(self):
        self.assertEqual(shape(value("x |> f |> g")), "g(f(x))")
        self.assertEqual(shape(value("x |> f(2)")), "f(x, 2)")

    def test_slices(self):
        cases = {"v[1:]": "v[1::]", "v[:2]": "v[:2:]", "v[::2]": "v[::2]", "v[::-1]": "v[::(- 1)]",
                 "v[1:4:2]": "v[1:4:2]", "m[:, 1]": "m[::, 1]", "m[0:2, 1]": "m[0:2:, 1]", "v[i]": "v[i]"}
        for src, expected in cases.items():
            self.assertEqual(shape(value(src)), expected, src)

    def test_operator_position(self):
        e = value("a @ b")
        self.assertEqual((e.line, e.col), (1, 7))

    def test_statements(self):
        program, errors = ast("f(n) = n * 2\nprint(f(3))\nv[0] = 1\nif a { b = 1 } else if c { b = 2 }")
        self.assertEqual(errors, [])
        fn, call, idx, cond = program.body
        self.assertIsInstance(fn, FuncDef)
        self.assertEqual(fn.params, ["n"])
        self.assertIsInstance(fn.body[0], Return)
        self.assertIsInstance(call, ExprStmt)
        self.assertIsInstance(idx, IndexAssign)
        self.assertIsInstance(cond.orelse[0], If)

    def test_records(self):
        program, errors = ast("record Node(kind, kids)\nn.kind = 1")
        self.assertEqual(errors, [])
        decl, assign = program.body
        self.assertEqual((decl.name, decl.fields), ("Node", ["kind", "kids"]))
        self.assertEqual((assign.target.name, assign.field), ("n", "kind"))
        _, errors = ast("record P(x + 1)")
        self.assertIn("plain names", errors[0].message)

    def test_vector_literal(self):
        e = value("[[1, 2], [3, 4]]")
        self.assertIsInstance(e, VectorLit)
        self.assertIsInstance(e.elements[0], VectorLit)

    def test_definition_params_must_be_names(self):
        _, errors = ast("f(x + 1) = 2")
        self.assertEqual(len(errors), 1)
        self.assertIn("plain names", errors[0].message)
        self.assertEqual((errors[0].line, errors[0].col), (1, 5))

    def test_format(self):
        program, _ = ast("y = 1")
        self.assertIsInstance(program.body[0], Assign)
        self.assertIn("Assign y  @1:1", format_ast(program))


if __name__ == "__main__":
    unittest.main()
