"""Phase 9d: dense neural networks, network(input(n), dense(k), act, ...).

A plain-Python reference (same starting weights, batch order and sums) checks the backpropagation:
its gradients are checked against finite differences, then Aql's trained network must give the
same predictions. Real data (Iris, digits) runs as an .exe; small programs run in both back ends."""
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_data import BUILD, both  # noqa: E402
from test_models import exe_output  # noqa: E402

M = 2147483647
SLOPE = {0: lambda a: 1.0, 1: lambda a: 1.0 if a > 0.0 else 0.0, 2: lambda a: a * (1.0 - a), 3: lambda a: 1.0 - a * a}


def activate(act: int, row: list[float]) -> list[float]:
    if act == 1:
        return [0.0 if v < 0.0 else v for v in row]
    if act == 2:
        return [1.0 / (1.0 + math.exp(-v)) for v in row]
    if act == 3:
        return [math.tanh(v) for v in row]
    if act == 4:
        top = max(row)
        e = [math.exp(v - top) for v in row]
        return [v / sum(e) for v in e]
    return row


class Net:
    """The runtime's network in plain Python: layers [(units, activation code)]."""

    def __init__(self, n: int, layers: list[tuple[int, int]], seed: int) -> None:
        self.s = seed % M or M - 1
        self.layers, self.W, self.B = layers, [], []
        width = n
        for units, act in layers:
            lim = math.sqrt(6.0 / width) if act == 1 else math.sqrt(6.0 / (width + units))
            w = []
            for _ in range(width * units):
                self.s = self.s * 48271 % M
                w.append((self.s / 2147483647.0 * 2.0 - 1.0) * lim)
            self.W.append([w[i * units:(i + 1) * units] for i in range(width)])
            self.B.append([0.0] * units)
            width = units

    def forward(self, X: list[list[float]]) -> list[list[list[float]]]:
        outs, inp = [], X
        for (units, act), W, B in zip(self.layers, self.W, self.B):
            z = []
            for row in inp:
                sums = []
                for c in range(units):
                    s = 0.0
                    for t in range(len(row)):
                        s = s + row[t] * W[t][c]
                    sums.append(s + B[c])
                z.append(activate(act, sums))
            outs.append(z)
            inp = z
        return outs

    def loss(self, X, Y) -> float:
        out, act = self.forward(X)[-1], self.layers[-1][1]
        if act == 4:
            return -sum(math.log(o[int(y)]) for o, y in zip(out, Y)) / len(X)
        if act == 2:
            return -sum(math.log(o[0] if y else 1.0 - o[0]) for o, y in zip(out, Y)) / len(X)
        return sum((o[0] - y) ** 2 for o, y in zip(out, Y)) / (2 * len(X))

    def grads(self, X, Y):
        outs, act, g = self.forward(X), self.layers[-1][1], 1.0 / len(X)
        D = []
        for o, y in zip(outs[-1], Y):
            if act == 4:
                D.append([(a - 1.0 if c == int(y) else a) * g for c, a in enumerate(o)])
            elif act == 2:
                D.append([(o[0] - y) * g])
            else:
                D.append([(o[0] - y) * SLOPE[act](o[0]) * g])
        gW, gB = [None] * len(self.layers), [None] * len(self.layers)
        for j in range(len(self.layers) - 1, -1, -1):
            inp = X if j == 0 else outs[j - 1]
            units, width = self.layers[j][0], len(inp[0])
            gW[j] = [[sum_in_order(inp[r][i] * D[r][c] for r in range(len(X))) for c in range(units)]
                     for i in range(width)]
            gB[j] = [sum_in_order(D[r][c] for r in range(len(X))) for c in range(units)]
            if j > 0:
                under = self.layers[j - 1][1]
                D = [[sum_in_order(D[r][c] * self.W[j][i][c] for c in range(units)) * SLOPE[under](inp[r][i])
                      for i in range(width)] for r in range(len(X))]
        return gW, gB

    def train(self, X, Y, epochs: int, alpha: float, batch: int, adam: bool) -> None:
        k = len(X)
        order, batch = list(range(k)), min(batch, k)
        mo = [([[0.0] * len(r) for r in W], [0.0] * len(B)) for W, B in zip(self.W, self.B)]
        ve = [([[0.0] * len(r) for r in W], [0.0] * len(B)) for W, B in zip(self.W, self.B)]
        p1 = p2 = 1.0
        for _ in range(epochs):
            for i in range(k - 1, 0, -1):
                self.s = self.s * 48271 % M
                j = self.s % (i + 1)
                order[i], order[j] = order[j], order[i]
            for first in range(0, k, batch):
                rows = order[first:first + batch]
                gW, gB = self.grads([X[r] for r in rows], [Y[r] for r in rows])
                p1, p2 = (p1 * 0.9, p2 * 0.999) if adam else (p1, p2)
                for j in range(len(self.layers)):
                    pairs = [(self.W[j][i], gW[j][i], mo[j][0][i], ve[j][0][i]) for i in range(len(gW[j]))]
                    for p, gr, m, v in pairs + [(self.B[j], gB[j], mo[j][1], ve[j][1])]:
                        for c in range(len(p)):
                            if adam:
                                m[c] = 0.9 * m[c] + 0.1 * gr[c]
                                v[c] = 0.999 * v[c] + 0.001 * gr[c] * gr[c]
                                p[c] = p[c] - alpha * (m[c] / (1.0 - p1)) / (math.sqrt(v[c] / (1.0 - p2)) + 0.00000001)
                            else:
                                p[c] = p[c] - alpha * gr[c]


def sum_in_order(values) -> float:
    s = 0.0
    for v in values:
        s = s + v
    return s


X = [[round(0.1 * ((i * 7) % 11) - 0.5, 2), round(0.2 * ((i * 5) % 7) - 0.6, 2), round(0.05 * i, 2)] for i in range(12)]
Y = [float(f"{math.sin(3 * a) + b * c:.15f}") for a, b, c in X]      # as written in the Aql source
DATA = "x = " + str(X) + "\ny = [" + ", ".join(f"{v:.15f}" for v in Y) + "]\n"


class TestReference(unittest.TestCase):
    def test_gradients_match_finite_differences(self):
        h = 1e-6
        for layers, ys in (([(5, 3), (4, 1), (1, 0)], Y), ([(4, 2), (3, 4)], [i % 3 for i in range(12)]),
                           ([(3, 1), (1, 2)], [i % 2 for i in range(12)]), ([(3, 3), (1, 3)], [v / 4 for v in Y])):
            net = Net(3, layers, 5)
            gW, gB = net.grads(X, ys)
            for j, (units, _) in enumerate(layers):
                for i, c in ((0, 0), (2, units - 1)):
                    with self.subTest(layers=layers, j=j, i=i, c=c):
                        keep = net.W[j][i][c]
                        net.W[j][i][c] = keep + h
                        up = net.loss(X, ys)
                        net.W[j][i][c] = keep - h
                        down = net.loss(X, ys)
                        net.W[j][i][c] = keep
                        self.assertAlmostEqual(gW[j][i][c], (up - down) / (2 * h), delta=1e-7)
                keep = net.B[j][0]
                net.B[j][0] = keep + h
                up = net.loss(X, ys)
                net.B[j][0] = keep - h
                down = net.loss(X, ys)
                net.B[j][0] = keep
                self.assertAlmostEqual(gB[j][0], (up - down) / (2 * h), delta=1e-7)


@unittest.skipUnless(os.name == "nt", "native .exe files run on Windows only")
class TestNetworks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.makedirs(BUILD, exist_ok=True)

    def test_same_as_reference(self):
        """Aql's training gives the reference network's predictions (to 1e-9): the backpropagation,
        the starting weights, the batch order and both optimizers are what the SPEC says."""
        cases = [("dense(5), tanh, dense(4), relu, dense(1)", [(5, 3), (4, 1), (1, 0)], 40, 0.1, 5, False, 9),
                 ("dense(6), sigmoid, dense(1), tanh", [(6, 2), (1, 3)], 25, 0.3, 4, False, 2),
                 ("dense(5), relu, dense(1)", [(5, 1), (1, 0)], 30, 0.02, 32, True, 4)]
        for text, layers, epochs, alpha, batch, adam, seed in cases:
            with self.subTest(layers=text):
                opt = " optimizer adam" if adam else ""
                src = DATA + (f"model net = network(input(3), {text})\n"
                              f"train net on x, y epochs {epochs} alpha {alpha} batch {batch} seed {seed}{opt}\n"
                              "p = predict net on x\nprint(p * 1000000.0)\n")
                got = [float(v) / 1e6 for v in exe_output(src, "net_ref").strip().strip("[]").split(", ")]
                net = Net(3, layers, seed)
                net.train(X, Y, epochs, alpha, batch, adam)
                want = [o[0] for o in net.forward(X)[-1]]
                for g, w in zip(got, want):
                    self.assertAlmostEqual(g, w, delta=1e-9)

    def test_xor_and_interpreter_agrees(self):
        src = '''x = [[0, 0], [0, 1], [1, 0], [1, 1]]
y = [0, 1, 1, 0]
model a = network(input(2), dense(8), tanh, dense(1), sigmoid)
train a on x, y epochs 2000 alpha 0.5 batch 4 seed 3
model b = network(input(2), dense(8), relu, dense(2), softmax)
train b on x, y epochs 300 alpha 0.05 optimizer adam
model c = network(input(2), dense(3), sigmoid, dense(2), tanh, dense(1))
train c on x, y epochs 3 alpha 0.1 batch 3
print(predict a on x, predict b on x)
print(predict c on x, predict c on x[1])
'''
        out, code = both(self, src, "net_xor")
        self.assertEqual(code, 0)
        self.assertTrue(out.startswith(b"[0.000000, 1.000000, 1.000000, 0.000000] [0.000000, 1.000000, 1.000000, 0.000000]"), out)

    def test_iris_and_digits(self):
        src = '''iris = shuffle(read_csv("data/iris.csv"), 3)
model a = network(input(4), dense(16), tanh, dense(3), softmax)
train a on iris[0:120, 0:4], iris[0:120, 4] epochs 200 alpha 0.05 batch 16
print(accuracy(predict a on iris[120:, 0:4], iris[120:, 4]))
digits = shuffle(read_csv("data/digits.csv"), 5)
x = digits[0:1300, 0:64] / 16.0
tx = digits[1300:, 0:64] / 16.0
model b = network(input(64), dense(32), relu, dense(10), softmax)
train b on x, digits[0:1300, 64] epochs 30 alpha 0.1 seed 1
print(accuracy(predict b on tx, digits[1300:, 64]))
model c = network(input(64), dense(32), relu, dense(10), softmax)
train c on x, digits[0:1300, 64] epochs 30 alpha 0.01 optimizer adam
print(accuracy(predict c on tx, digits[1300:, 64]))
'''
        accs = [float(v) for v in exe_output(src, "net_data").split()]
        for name, acc in zip(("iris", "digits sgd", "digits adam"), accs):
            with self.subTest(data=name):
                self.assertGreaterEqual(acc, 0.95)

    def test_option_errors_in_ast(self):
        from aqlc.ast_nodes import build_ast
        from aqlc.lexer import lex
        from aqlc.ll1_parser import parse
        tree, errors = parse(lex("model n = network(input(1), dense(1))\n"
                                 "train n on [[1]], [2] epochs 1 alpha 0.1 optimizer fast batch 2 batch 3")[0])
        self.assertEqual(errors, [])
        _, errors = build_ast(tree)
        self.assertEqual([(e.message, e.line, e.col) for e in errors],
                         [("unknown optimizer 'fast' (sgd or adam)", 2, 52), ("'batch' is given twice", 2, 65)])

    def test_runtime_errors(self):
        cases = [
            ('model a = network(input(2), dense(2), softmax)\ntrain a on [[1, 2], [3, 4]], [0, 2] epochs 1 alpha 0.1',
             "runtime error line 2: label 2.000000 (row 1) is not one of 0..1"),
            ('model a = network(input(2), dense(1), sigmoid)\ntrain a on [[1, 2]], [1] epochs 1 alpha 0.1 batch 0',
             "runtime error line 2: batch must be at least 1, found 0"),
        ]
        for i, (src, message) in enumerate(cases):
            with self.subTest(src=src):
                self.assertEqual(both(self, src + '\nprint("never")\n', f"net_err{i}"), ((message + "\n").encode(), 1))


if __name__ == "__main__":
    unittest.main()
