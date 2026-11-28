"""Phase 2c: types, shapes and rules. One passing and one failing program per rule."""
import glob
import os
import unittest

from aqlc.ast_nodes import build_ast
from aqlc.lexer import lex
from aqlc.ll1_parser import parse
from aqlc.semantic import check

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def analyze(src: str):
    tree, errors = parse(lex(src)[0])
    assert not errors, errors
    program, errors = build_ast(tree)
    assert not errors, errors
    return check(program)


def global_type(src: str, name: str) -> str:
    result = analyze(src)
    assert not result.errors, [e.message for e in result.errors]
    return str(result.scopes[1].lookup_local(name).type)


# (rule, program that passes, program that fails, text expected in the error)
RULES = [
    ("int to float look-ahead", "t = 0\nt = t + 0.5", "v = [1, 2]\nv = 3", "'v' is vector[2]; cannot assign int"),
    ("definite assignment", "if true { a = 1 } else { a = 2 }\nprint(a)",
     "if true { a = 1 }\nprint(a)", "'a' may be used before it is assigned"),
    ("loop body not definite", "for i in 0..3 { s = i }\ns = 0\nprint(s)",
     "while false { s = 1 }\nprint(s)", "'s' may be used before"),
    ("used before assigned", "x = 1\ny = x", "y = x\nx = 1", "'x' may be used before it is assigned"),
    ("not defined at all", "print(1)", "print(q)", "'q' is not defined"),
    ("division types", "a = 7 // 2\nb = 7 % 2\nc = 7 / 2", "a = 7.0 // 2", "'//' needs int operands, found float // int"),
    ("conditions are bool", "if 1 < 2 { x = 1 }", "while 1 { x = 1 }", "'while' condition must be bool, found int"),
    ("and/or need bool", "b = true and 1 < 2", "b = 1 or true", "'or' needs bool operands"),
    ("bools are not numbers", "b = not true", "b = true + 1", "bool is not a number"),
    ("comparisons", "b = 1 == 2.0\nc = true != false", "v = [1]\nb = v == v", "cannot compare vector[1] == vector[1]"),
    ("ordering needs numbers", "b = 1 < 2", "b = true < false", "bool is not a number"),
    ("matmul shapes", "m = [[1, 2], [3, 4]]\nv = [1, 2]\nx = m @ v",
     "a = [[1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4]]\nb = [[1, 2], [1, 2], [1, 2], [1, 2], [1, 2]]\nc = a @ b",
     "cannot multiply matrix[3,4] @ matrix[5,2] (4 != 5)"),
    ("matmul needs arrays", "v = [1, 2]\nd = v @ v", "d = 2 @ 3", "'@' needs vectors or matrices"),
    ("element-wise equal shapes", "v = [1, 2] + [3, 4]", "v = [1, 2] + [3, 4, 5]",
     "cannot add vector[2] + vector[3] (shapes differ)"),
    ("broadcast scalar only", "v = [1, 2] * 3", "v = [1, 2] * [[1, 2]]", "cannot multiply vector[2] * matrix[1,2]"),
    ("transpose", "t = [[1, 2, 3]].T", "t = [1, 2].T", "cannot transpose vector[2]: vectors are 1-D"),
    ("reductions", "s = sum([[1, 2], [3, 4]])\nm = mean([1, 2])", "s = sum(3)", "'sum' needs a vector or matrix, found int"),
    ("dot", "d = dot([1, 2], [3, 4])", "d = dot([1, 2], [3])", "dot needs two vectors of the same size"),
    ("index must be int", "v = [1, 2]\nx = v[1]", "v = [1, 2]\nx = v[0.5]", "index must be int, found float"),
    ("constant bounds", "v = [1, 2]\nx = v[-2]", "v = [1, 2]\nx = v[2]", "index 2 is out of range for vector[2] (size 2)"),
    ("vector takes one index", "m = [[1, 2]]\nx = m[0, 1]", "v = [1, 2]\nx = v[0, 1]", "vector[2] takes one index, not two"),
    ("slice literals", "v = [1, 2, 3]\nw = v[::2]", "v = [1, 2, 3]\nn = 1\nw = v[n:]", "slice bounds and steps must be int literals"),
    ("slice step 0", "v = [1, 2, 3]\nw = v[::-1]", "v = [1, 2, 3]\nw = v[::0]", "slice step cannot be 0"),
    ("empty literal", "v = [1]", "v = []", "empty vector literal"),
    ("ragged matrix", "m = [[1, 2], [3, 4]]", "m = [[1, 2], [3]]", "ragged matrix: row 2 has 1 elements, expected 2"),
    ("matrix from vector values", "a = [1, 2]\nm = [a, a]", "a = [1, 2]\nm = [a, 1]", "cannot mix numbers and other values"),
    ("assign into: shapes", "m = [[1, 2], [3, 4]]\nm[:, 0] = [5, 6]\nm[1, 1] = 0",
     "v = [1, 2, 3]\nv[0:2] = [1, 2, 3]", "cannot assign vector[3] to v[...] of type vector[2]"),
    ("string concatenation", 's = "a" + "b"', 's = "a" + 1', "cannot add str + int (use str(x)"),
    ("string other operators", 's = "ab" == "ab"\nt = "a" < "b"', 's = "ab" * 2', "cannot use '*' on str"),
    ("string index is int", 's = "abc"\nc = s[0] + 1', 's = "abc"\nc = s[0.5]', "index must be int, found float"),
    ("no string slices", 's = "abc"\nt = substr(s, 0, 2)', 's = "abc"\nt = s[0:2]', "slices do not work on strings"),
    ("strings are immutable", 's = "abc"\nt = s + "d"', 's = "abc"\ns[0] = 65', "strings cannot be changed"),
    ("string built-ins", 'n = len("ab")\nc = chr(65)\nt = str(1.5) + str(2) + str(true)',
     "n = len(3)", "'len' needs str, list or vector, found int"),
    ("substr arguments", 'w = substr("abc", 1, 2)', 'w = substr("abc", 1.0, 2)', "'substr' needs int, found float"),
    ("str and number never mix", 's = "1"', 's = "1"\ns = 1', "'s' is str; cannot assign int to it"),
    ("pipe target is a function", "f(x) = x\ny = 2 |> f", "y = 2\nz = 3 |> y", "'y' is not a function"),
    ("models", "model m = linear(2)\nx = [[1, 2]]\ntrain m on x, [1] epochs 10 alpha 0.1\np = predict m on [1, 2]",
     "model m = linear(2)\ntrain m on [[1, 2, 3]], [1] epochs 10 alpha 0.1", "train needs x: matrix[k,2]"),
    ("train y size", "model m = linear(1)\ntrain m on [[1], [2]], [1, 2] epochs 1 alpha 1 seed 3",
     "model m = linear(1)\ntrain m on [[1], [2]], [1] epochs 1 alpha 1", "train needs y: vector[2]"),
    ("linear needs literal", "model m = linear(3)", "n = 3\nmodel m = linear(n)", "linear(n) needs one positive int literal"),
    ("model twice", "model m = linear(1)", "model m = linear(1)\nmodel m = linear(2)", "model 'm' is declared twice"),
    ("model fields", "model m = linear(2)\nw = m.w\nb = m.b", "model m = linear(2)\nq = m.q", "model[2] has no field '.q'"),
    ("predict shapes", "model m = linear(2)\np = predict m on [[1, 2], [3, 4]]", "model m = linear(2)\np = predict m on [1]",
     "needs vector[2] or matrix[k,2], found vector[1]"),
    ("no assigning to functions", "x = 1", "sum = 3", "cannot assign to 'sum': it is a function name"),
    ("for bounds", "for i in 0..3 { print(i) }", "for i in 0..2.5 { print(i) }", "for-loop bounds must be int, found float"),
    ("return outside function", "f(x) = x", "return 1", "'return' outside a function"),
    ("functions only at top level", "f(x) = x", "if true { f(x) = x }", "functions can only be defined at the top level"),
    ("arity", "f(x) = x\ny = f(1)", "f(x) = x\ny = f(1, 2)", "'f' takes 1 argument(s), got 2"),
    ("call before definition", "y = f(2)\nf(x) = x * 2", "y = g(2)", "function 'g' is not defined"),
    ("no-value function", "note(x) = { print(x) }\nnote(3)", "note(x) = { print(x) }\ny = note(3)", "'note' does not return a value"),
    ("returns agree", "f(x) = { if x > 0 { return 1 } return 2.5 }\ny = f(1)",
     "f(x) = { if x > 0 { return 1 } return [1] }\ny = f(1)", "returns vector[1] here but int elsewhere"),
    ("return on every path", "f(x) = { if x > 0 { return 1 } else { return 2 } }\ny = f(1)",
     "f(x) = { if x > 0 { return 1 } }\ny = f(1)", "'f' does not return a value on every path"),
    ("errors inside functions point at the call", "product(a, b) = a @ b\nc = product([[1, 2]], [1, 2])",
     "product(a, b) = a @ b\nc = product([[1, 2]], [1, 2, 3])", "product(a, b), line 1: cannot multiply matrix[1,2] @ vector[3] (2 != 3)"),
    ("globals assigned at each call", "k = 2\nf(x) = x * k\ny = f(1)", "f(x) = x * k\ny = f(1)\nk = 2",
     "'f' reads the global 'k', which may not be assigned before this call"),
    ("functions cannot change globals", "v = [1, 2]\nf(x) = { w = [0, 0]\nw[0] = x\nreturn w }\ny = f(1)",
     "v = [1, 2]\nf(x) = { v[0] = x\nreturn x }\ny = f(1)", "functions cannot change the global 'v'"),
    ("train only at top level", "model m = linear(1)\ntrain m on [[1]], [1] epochs 1 alpha 0.1",
     "model m = linear(1)\nf(k) = { train k on [[1]], [1] epochs 1 alpha 0.1\nreturn 0 }\ny = f(m)",
     "'train' is only allowed at the top level"),
    ("list element type inferred", "xs = list()\nappend(xs, 3)\ny = xs[0] + 1",
     "xs = list()\ny = xs[0]", "the element type of this list is not known"),
    ("list elements one type", "xs = list()\nappend(xs, 1)\nappend(xs, 2)",
     'xs = list()\nappend(xs, 1)\nappend(xs, "a")', "cannot append str to list[int]"),
    ("list literal", 'xs = ["a", "b"]\nappend(xs, "c")', 'xs = ["a", true]', "list elements must all have one type"),
    ("list type learned through a call", 'add(t, s) = { append(t, s) }\nts = list()\nadd(ts, "k")\nw = ts[0] + "!"',
     'add(t, s) = { append(t, s) }\nts = list()\nadd(ts, "k")\nw = ts[0] + 1', "cannot add str + int"),
    ("list index", "xs = [\"a\"]\ny = xs[0]", "xs = [\"a\"]\ny = xs[0:1]", "a list takes one index (no slices)"),
    ("list element assignment", 'xs = ["a"]\nxs[0] = "b"', 'xs = ["a"]\nxs[0] = 1', "cannot put int into list[str]"),
    ("pop and len", "xs = [\"a\"]\ny = pop(xs)\nn = len(xs)", "n = 3\ny = pop(n)", "'pop' needs a list, found int"),
    ("lists compare by identity", "a = list()\nb = a\nc = a == b", 'a = ["x"]\nc = a == "x"', "cannot compare list[str] == str"),
    ("functions may change a global list", "g = [\"a\"]\nf(s) = { append(g, s)\ng[0] = s\nreturn s }\ny = f(\"b\")",
     "g = [1, 2]\nf(s) = { g[0] = s\nreturn s }\ny = f(3)", "functions cannot change the global 'g'"),
    ("printing lists", 'xs = ["a"]\nprint(xs)', "model m = linear(1)\nms = list()\nappend(ms, m)\nprint(ms)",
     "cannot print a model"),
    ("bit functions", "x = shl(1, 4) + bxor(band(7, 3), bor(1, 2))", "x = shr(1.0, 2)", "'shr' needs int, found float"),
    ("files", 's = read_file("a.txt")\nwrite_file("b.txt", s + "!")', "s = read_file(3)", "'read_file' needs str, found int"),
    ("file_exists", 'if file_exists("a.txt") { print(1) }', "x = file_exists(1)", "'file_exists' needs str, found int"),
    # Phase 9b: sizes known only at run time, data and math built-ins
    ("unknown sizes", 'x = read_csv("a.csv")\ny = x[:, 0:2] @ [1, 2] + x[1:, 0]', 'x = read_csv("a.csv")\ny = x[-1:, 0]',
     "a slice of a `?` size needs bounds >= 0 and a step >= 1 (step 1 without an end)"),
    ("unknown-size rows", 'x = read_csv("a.csv")\nm = [x[0, 0:2], [1, 2]]', 'x = read_csv("a.csv")\nm = [x[0], [1, 2]]',
     "the rows of a matrix literal need known sizes (not `?`)"),
    ("known sizes still checked", 'x = read_csv("a.csv")\ny = x @ [[1], [2]]', "m = [[1, 2]]\ny = m @ [[1], [2], [3]]",
     "cannot multiply matrix[1,2] @ matrix[3,1] (2 != 3)"),
    ("data built-ins", 'x = read_csv("a.csv")\nn = rows(x) + cols(x) + len(x[0])\nv = exp(x[0]) + abs(log(x[0]))\n'
     'k = argmax(v)\nz = mse(v, tanh(v)) + accuracy(v, v) + sqrt(2)\nw = shuffle(x, 3)', "n = rows([1, 2])",
     "'rows' needs a matrix, found vector[2]"),
    ("math built-ins", "a = exp(1)\nb = log([[1, 2]])", "a = exp(\"x\")", "'exp' needs a number, vector or matrix, found str"),
    # Phase 9c: model kinds and train options in any order
    ("model kinds", "model a = softmax(2, 3)\nmodel b = knn(3)\nmodel c = kmeans(2)\nmodel d = naive_bayes()\n"
     "model e = tree(4)\nmodel f = logistic(2)", "model a = svm(2)",
     "unknown model type 'svm' (linear, logistic, softmax, knn, kmeans, naive_bayes, tree, network)"),
    ("model arguments", "model e = tree(12)", "model e = tree(13)", "tree(depth) needs one int literal from 1 to 12: the depth"),
    ("softmax arguments", "model a = softmax(4, 2)", "model a = softmax(4, 1)",
     "softmax(n, classes) needs two int literals: features >= 1 and classes >= 2"),
    ("train options in any order", "model m = linear(1)\ntrain m on [[1]], [2] alpha 0.1 seed 3 epochs 5",
     "model m = linear(1)\ntrain m on [[1]], [2] alpha 0.1", "training a linear model needs 'epochs'"),
    ("option not used", "model b = knn(1)\ntrain b on [[1]], [2]", "model b = knn(1)\ntrain b on [[1]], [2] epochs 3",
     "a knn model does not use 'epochs'"),
    ("kmeans without y", "model c = kmeans(1)\ntrain c on [[1]] epochs 3", "model c = kmeans(1)\ntrain c on [[1]], [1]",
     "kmeans learns from x alone: train it without y"),
    ("y needed", "model d = tree(1)\ntrain d on [[1]], [0]", "model d = tree(1)\ntrain d on [[1]]",
     "train needs y for a tree model: train d on x, y ..."),
    ("model fields", "model a = softmax(2, 3)\nw = a.w @ [1, 2, 3] + a.b[0:2]", "model b = knn(2)\nw = b.w",
     "a knn model has no '.w' (only linear, logistic and softmax models)"),
    # Phase 9d: networks
    ("network layers", "model n = network(input(4), dense(8), relu, dense(3), softmax)\nmodel r = network(input(2), dense(1))",
     "model n = network(input(4), dense(8), relu, relu, dense(3), softmax)",
     "'relu' must follow a dense or conv layer (one activation per layer)"),
    ("network input", "model n = network(input(1), dense(1), sigmoid)", "model n = network(dense(8), dense(1))",
     "a network starts with input(n) or input(height, width, channels): int literals >= 1"),
    ("network output", "model n = network(input(2), dense(4), tanh, dense(1), tanh)",
     "model n = network(input(2), dense(4), tanh, dense(2))",
     "the last layer must be dense(1) (a number), dense(1), sigmoid (a 0/1 label) or dense(c), softmax with c >= 2 (a class label)"),
    ("network options", "model n = network(input(1), dense(1))\ntrain n on [[1]], [2] epochs 2 alpha 0.1 batch 8 optimizer adam",
     "model a = softmax(1, 2)\ntrain a on [[1]], [1] epochs 2 alpha 0.1 batch 8", "a softmax model does not use 'batch'"),
    ("batch type", "model n = network(input(1), dense(1))\ntrain n on [[1]], [2] epochs 2 alpha 0.1 batch 1",
     "model n = network(input(1), dense(1))\ntrain n on [[1]], [2] epochs 2 alpha 0.1 batch 0.5", "'batch' must be int, found float"),
    # Phase 9e: convolutional networks
    ("conv layers", "model n = network(input(8, 8, 1), conv(4, 3), relu, maxpool(2), flatten, dense(10), softmax)",
     "model n = network(input(8, 8, 1), conv(4, 3), relu, dense(10), softmax)",
     "dense needs flat input: put flatten after the conv and maxpool layers"),
    ("conv needs an image", "model n = network(input(4, 4, 2), conv(2, 4), flatten, dense(1))",
     "model n = network(input(16), conv(2, 3), flatten, dense(1))",
     "conv needs an image: start with input(height, width, channels)"),
    ("conv size", "model n = network(input(4, 4, 2), conv(2, 2), maxpool(3), flatten, dense(1))",
     "model n = network(input(4, 4, 2), conv(2, 5), flatten, dense(1))",
     "conv(filters, size) needs int literals >= 1 with size <= 4"),
    ("maxpool size", "model n = network(input(4, 6, 1), maxpool(4), flatten, dense(1))",
     "model n = network(input(4, 6, 1), maxpool(5), flatten, dense(1))",
     "maxpool(size) needs an int literal from 1 to 4"),
    ("no activation after maxpool", "model n = network(input(4, 4, 1), conv(2, 2), tanh, flatten, dense(1))",
     "model n = network(input(4, 4, 1), maxpool(2), relu, flatten, dense(1))",
     "'relu' must follow a dense or conv layer (one activation per layer)"),
    ("args and exit", "a = args()\nn = len(a)\nexit(n)", 'exit("x")', "'exit' needs int, found str"),
    ("record construction", "record P(x, y)\np = P(1, 2)", "record P(x, y)\np = P(1)",
     "record P has 2 field(s) (x, y), got 1 value(s)"),
    ("record fields", "record P(x, y)\np = P(1, 2)\nz = p.x + p.y", "record P(x, y)\np = P(1, 2)\nz = p.z",
     "record P has no field 'z' (fields: x, y)"),
    ("record field types", "record P(x)\np = P(1)\np.x = 2.5", 'record P(x)\np = P(1)\np.x = "a"',
     "field 'x' of P holds int; cannot store str"),
    ("record field learns a list type", 'record N(kids)\nn = N(list())\nappend(n.kids, "a")\nk = n.kids[0] + "!"',
     'record N(kids)\nn = N(list())\nappend(n.kids, "a")\nk = n.kids[0] + 1', "cannot add str + int"),
    ("records only at top level", "record Q(a)", "if true { record Q(a) }", "records can only be declared at the top level"),
    ("field assignment needs a record", "record P(x)\np = P(1)\np.x = 2", "n = 3\nn.x = 1", "'n' is int, not a record"),
    ("records compare by identity", "record P(x)\np = P(1)\nb = p == p", 'record P(x)\np = P(1)\nb = p == 1',
     "cannot compare P == int"),
    ("record name is not a variable", "record P(x)\np = P(1)", "record P(x)\nP = 3", "cannot assign to 'P'"),
    ("printing records", "record P(x)\np = P(1)\nprint(p)", "model m = linear(1)\nrecord H(m)\nh = H(m)\nprint(h)",
     "cannot print a model"),
    ("__ names reserved", "x = 1", "y = __alloc(3)", "names starting with __ are reserved for the runtime"),
    ("__ definitions reserved", "f(x) = x", "__f(x) = x", "names starting with __ are reserved for the runtime"),
    ("print a model", "model m = linear(1)\nprint(m.w)", "model m = linear(1)\nprint(m)", "cannot print a model"),
    ("minmax needs a vector", "v = minmax([1, 2])", "v = minmax(3)", "minmax needs a vector, found int"),
    ("too many specializations",
     "f(v) = v\na = f([1])\nb = f([1, 2])",
     "f(v) = { if false { return f(v[1:]) }\nreturn 0 }\ny = f([" + ", ".join(["1"] * 60) + "])",
     "'f' needs more than 50 specializations"),
]


class TestRules(unittest.TestCase):
    def test_rules(self):
        for rule, good, bad, message in RULES:
            with self.subTest(rule=rule, case="passes"):
                errors = analyze(good).errors
                self.assertEqual([e.message for e in errors], [])
            with self.subTest(rule=rule, case="fails"):
                errors = analyze(bad).errors
                self.assertTrue(errors, "expected an error")
                self.assertIn(message, " | ".join(e.message for e in errors))


class TestInference(unittest.TestCase):
    def test_lookahead_widens(self):
        self.assertEqual(global_type("total = 0\nfor i in 0..10 { total = total + 0.5 }", "total"), "float")

    def test_shapes(self):
        src = ("w = [1, 2, 3]\nm = [[1, 2, 3], [4, 5, 6]]\nc = m @ w\nt = m.T\ncol = m[:, 1]\nrow = m[1]\n"
               "rev = w[::-1]\nlast = w[-1]\ns = sum(m)\nd = w @ w\nk = 7 // 2\nh = 7 / 2")
        expected = {"c": "vector[2]", "t": "matrix[3,2]", "col": "vector[2]", "row": "vector[3]",
                    "rev": "vector[3]", "last": "float", "s": "vector[3]", "d": "float", "k": "int", "h": "float"}
        for name, t in expected.items():
            self.assertEqual(global_type(src, name), t, name)

    def test_slice_shapes(self):
        src = "v = [1, 2, 3, 4, 5]\na = v[1:4]\nb = v[::2]\nm = [[1, 2], [3, 4], [5, 6]]\nc = m[0:2]\nd = m[0:2, 1]"
        for name, t in {"a": "vector[3]", "b": "vector[3]", "c": "matrix[2,2]", "d": "vector[2]"}.items():
            self.assertEqual(global_type(src, name), t, name)

    def test_recursion_return_type(self):
        result = analyze("fact(n) = {\n if n <= 1 { return 1 }\n return n * fact(n - 1)\n}\nx = fact(5)")
        self.assertEqual(result.errors, [])
        self.assertEqual(str(result.scopes[1].lookup_local("x").type), "int")
        self.assertEqual(result.scopes[2].name, "fact(int) -> int")

    def test_empty_slices_and_slice_recursion(self):
        self.assertEqual(global_type("v = [1, 2, 3]\nw = v[3:3]", "w"), "vector[0]")
        self.assertEqual(global_type("m = [[1, 2]]\nr = m[1:]", "r"), "matrix[0,2]")
        # A constant v[0] would be a compile-time range error in the vector[0] copy; a variable index is checked at run time.
        src = "total(v, k) = { if k == 0 { return 0.0 }\ni = 0\nreturn v[i] + total(v[1:], k - 1) }\ns = total([1, 2, 3], 3)"
        result = analyze(src)
        self.assertEqual(result.errors, [])
        self.assertEqual([s.name for s in result.scopes[2:]][-1], "total(vector[0], int) -> float")

    def test_mutual_recursion_both_orders(self):
        for src in ["f(n) = { if n > 0 { return g(n) }\nreturn 0 }\ng(n) = f(n - 1) + 1\nx = f(3)",
                    "f(n) = { if n <= 0 { return 0 }\nreturn g(n) }\ng(n) = f(n - 1) + 1\nx = f(3)",
                    "even(n) = { if n == 0 { return true }\nreturn odd(n - 1) }\n"
                    "odd(n) = { if n == 0 { return false }\nreturn even(n - 1) }\nb = even(4)"]:
            self.assertEqual([e.message for e in analyze(src).errors], [], src)
        errors = analyze("f(n) = g(n)\ng(n) = f(n)\nx = f(1)").errors
        self.assertIn("cannot infer the return type", errors[0].message)

    def test_no_value_recursion_leaves_no_stale_copies(self):
        """Regression (found while self-hosting): functions without `return` that call each other
        were left provisional forever, so call sites kept stale copies."""
        from aqlc.semantic import Analyzer
        tree, errors = parse(lex("record R(x)\nwalk(n, out) = { if n > 0 { step(n, out) } }\n"
                                 "step(n, out) = {\nappend(out, R(n))\nwalk(n - 1, out)\n}\n"
                                 "xs = list()\nwalk(3, xs)\nprint(len(xs), xs[0].x)")[0])
        program, _ = build_ast(tree)
        an = Analyzer(program)
        self.assertEqual(an.run().errors, [])
        seen, todo = set(), list(an.main_callees.values())
        while todo:
            s = todo.pop()
            if id(s) not in seen:
                seen.add(id(s))
                self.assertIs(an.current(s), s, s.scope.name)          # live, not a stale copy
                self.assertFalse(s.provisional, s.scope.name)
                todo += list(s.callees.values())
        self.assertGreaterEqual(len(seen), 2)

    def test_one_specialization_per_type(self):
        result = analyze("double(v) = v * 2\na = double(1)\nb = double([1, 2])\nc = double(3)")
        names = [s.name for s in result.scopes[2:]]
        self.assertEqual(names, ["double(int) -> int", "double(vector[2]) -> vector[2]"])

    def test_typo_warning(self):
        result = analyze("total = 0\ntotl = total + 1")
        self.assertEqual(result.errors, [])
        self.assertEqual([w.message for w in result.warnings], ["'totl' is a new variable; did you mean 'total'?"])
        self.assertEqual(result.warnings[0].severity, "warning")
        self.assertEqual(analyze("x1 = 1\nx2 = 2").warnings, [])          # short names: no warning
        self.assertEqual(analyze("S_NE = 1\nS_LE = 2\nC_EQ = 3\nS_EQ = 4").warnings, [])   # ALL_CAPS constants
        self.assertEqual(len(analyze("total = 1\nTOTL = 2\ntotl = 3").warnings), 1)       # lower case still warns

    def test_one_error_no_cascade(self):
        result = analyze("z = true + 1\nw = z * 2\nprint(w)")
        self.assertEqual(len(result.errors), 1)

    def test_examples(self):
        for path in sorted(glob.glob(os.path.join(ROOT, "examples", "*.aql"))):
            with open(path, encoding="utf-8") as fh:
                result = analyze(fh.read())
            self.assertEqual([e.message for e in result.errors], [], path)

    def test_error_examples(self):
        expected = {
            "shape_mismatch.aql": [(4, 7, "cannot multiply matrix[3,4] @ matrix[5,2] (4 != 5)")],
            "types.aql": [(3, 4, "'if' condition must be bool, found int"), (4, 10, "bool is not a number")],
        }
        for name, want in expected.items():
            with open(os.path.join(ROOT, "examples", "errors", name), encoding="utf-8") as fh:
                result = analyze(fh.read())
            self.assertEqual([(e.line, e.col, e.message) for e in result.errors], want, name)


if __name__ == "__main__":
    unittest.main()
