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
    """The runtime's network in plain Python. Layers as network_layers gives them:
    (kind 0 dense / 1 conv / 2 maxpool, units or filters, size, h, w, c, activation code)."""

    def __init__(self, n: int, layers: list[tuple[int, ...]], seed: int) -> None:
        self.s = seed % M or M - 1
        self.layers, self.W, self.B, self.idx = layers, [], [], [None] * len(layers)
        width = n
        for kind, units, size, h, w, c, act in layers:
            if kind == 2:
                self.W.append([])
                self.B.append([])
                width = (h // size) * (w // size) * c
                continue
            fan_in, fan_out = (width, units) if kind == 0 else (size * size * c, units * size * size)
            lim = math.sqrt(6.0 / fan_in) if act == 1 else math.sqrt(6.0 / (fan_in + fan_out))
            v = []
            for _ in range(fan_in * units):
                self.s = self.s * 48271 % M
                v.append((self.s / 2147483647.0 * 2.0 - 1.0) * lim)
            self.W.append([v[i * units:(i + 1) * units] for i in range(fan_in)])
            self.B.append([0.0] * units)
            width = units if kind == 0 else (h - size + 1) * (w - size + 1) * units

    @staticmethod
    def patches(row, layer):
        _, _, k, h, w, c, _ = layer
        return [[row[((oy + di) * w + ox + dj) * c + ch] for di in range(k) for dj in range(k) for ch in range(c)]
                for oy in range(h - k + 1) for ox in range(w - k + 1)]

    @staticmethod
    def dense(rows, W, B, act):
        out = []
        for row in rows:
            sums = []
            for c in range(len(B)):
                s = 0.0
                for t in range(len(row)):
                    s = s + row[t] * W[t][c]
                sums.append(s + B[c])
            out.append(activate(act, sums))
        return out

    def forward(self, X: list[list[float]]) -> list[list[list[float]]]:
        outs, inp = [], X
        for j, layer in enumerate(self.layers):
            kind, units, k, h, w, c, act = layer
            if kind == 0:
                z = self.dense(inp, self.W[j], self.B[j], act)
            elif kind == 1:
                z = [[v for pos in self.dense(self.patches(row, layer), self.W[j], self.B[j], act) for v in pos]
                     for row in inp]
            else:
                z, self.idx[j] = [], []
                for row in inp:
                    vals, where = [], []
                    for oy in range(h // k):
                        for ox in range(w // k):
                            for ch in range(c):
                                best = ((oy * k) * w + ox * k) * c + ch
                                for di in range(k):
                                    for dj in range(k):
                                        at = ((oy * k + di) * w + ox * k + dj) * c + ch
                                        if row[at] > row[best]:
                                            best = at
                                vals.append(row[best])
                                where.append(best)
                    z.append(vals)
                    self.idx[j].append(where)
            outs.append(z)
            inp = z
        return outs

    def loss(self, X, Y) -> float:
        out, act = self.forward(X)[-1], self.layers[-1][6]
        if act == 4:
            return -sum(math.log(o[int(y)]) for o, y in zip(out, Y)) / len(X)
        if act == 2:
            return -sum(math.log(o[0] if y else 1.0 - o[0]) for o, y in zip(out, Y)) / len(X)
        return sum((o[0] - y) ** 2 for o, y in zip(out, Y)) / (2 * len(X))

    def grads(self, X, Y):
        outs, act, g = self.forward(X), self.layers[-1][6], 1.0 / len(X)
        D = []
        for o, y in zip(outs[-1], Y):
            if act == 4:
                D.append([(a - 1.0 if c == int(y) else a) * g for c, a in enumerate(o)])
            elif act == 2:
                D.append([(o[0] - y) * g])
            else:
                D.append([(o[0] - y) * SLOPE[act](o[0]) * g])
        gW, gB = [[] for _ in self.layers], [[] for _ in self.layers]
        for j in range(len(self.layers) - 1, -1, -1):
            layer = self.layers[j]
            kind, units = layer[0], layer[1]
            inp = X if j == 0 else outs[j - 1]
            width = len(inp[0])
            below = [[0.0] * width for _ in inp]
            if kind == 2:
                for i in range(len(inp)):
                    for o, at in enumerate(self.idx[j][i]):
                        below[i][at] = below[i][at] + D[i][o]
            else:
                if kind == 0:
                    R, DR = inp, D
                else:
                    R = [p for row in inp for p in self.patches(row, layer)]
                    DR = [d[q:q + units] for d in D for q in range(0, len(d), units)]
                W = self.W[j]
                gW[j] = [[sum_in_order(R[r][i] * DR[r][c] for r in range(len(R))) for c in range(units)]
                         for i in range(len(W))]
                gB[j] = [sum_in_order(DR[r][c] for r in range(len(R))) for c in range(units)]
                dP = [[sum_in_order(DR[r][c] * W[i][c] for c in range(units)) for i in range(len(W))] for r in range(len(R))]
                if kind == 0:
                    below = dP
                else:
                    _, _, k, h, w, c, _ = layer
                    spots = (h - k + 1) * (w - k + 1)
                    for r, row in enumerate(dP):
                        i, pos = divmod(r, spots)
                        oy, ox = divmod(pos, w - k + 1)
                        col = 0
                        for di in range(k):
                            for e in range(k * c):
                                at = ((oy + di) * w + ox) * c + e
                                below[i][at] = below[i][at] + row[col]
                                col += 1
            if j > 0:
                under = self.layers[j - 1][6]
                D = [[below[r][i] * SLOPE[under](inp[r][i]) if under else below[r][i] for i in range(width)]
                     for r in range(len(inp))]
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
# 10 small images, 4 x 4 pixels with 2 channels (32 numbers per row, channels last)
XI = [[round(((i * 13 + p * 7) % 17) / 8 - 1, 3) for p in range(32)] for i in range(10)]
YI = [float(f"{math.sin(sum(row[::3])):.15f}") for row in XI]
IMAGES = "x = " + str(XI) + "\ny = [" + ", ".join(f"{v:.15f}" for v in YI) + "]\n"


def layers_of(text: str) -> tuple[int, list[tuple[int, ...]]]:
    """The layers the compiler makes of `network(...)` (so the reference is built like the runtime)."""
    from aqlc.ast_nodes import build_ast
    from aqlc.lexer import lex
    from aqlc.ll1_parser import parse
    from aqlc.semantic import network_layers
    program, _ = build_ast(parse(lex(f"model net = network({text})")[0])[0])
    n, layers, _, message = network_layers(program.body[0].args)
    assert not message, message
    return n, layers


GRADIENT_CASES = [
    ("input(3), dense(5), tanh, dense(4), relu, dense(1)", X, Y),
    ("input(3), dense(4), sigmoid, dense(3), softmax", X, [i % 3 for i in range(12)]),
    ("input(3), dense(3), relu, dense(1), sigmoid", X, [i % 2 for i in range(12)]),
    ("input(3), dense(3), tanh, dense(1), tanh", X, [v / 4 for v in Y]),
    ("input(4, 4, 2), conv(3, 2), tanh, maxpool(2), flatten, dense(1)", XI, YI),
    ("input(4, 4, 2), conv(2, 3), sigmoid, flatten, dense(3), softmax", XI, [i % 3 for i in range(10)]),
    ("input(4, 4, 2), conv(2, 2), tanh, conv(3, 2), relu, flatten, dense(2), tanh, dense(1)", XI, YI),
]


class TestReference(unittest.TestCase):
    def test_gradients_match_finite_differences(self):
        h = 1e-6
        for text, xs, ys in GRADIENT_CASES:
            n, layers = layers_of(text)
            net = Net(n, layers, 5)
            gW, gB = net.grads(xs, ys)
            for j in range(len(layers)):
                if not net.W[j]:
                    continue                            # maxpool: nothing to learn
                for i, c in ((0, 0), (len(net.W[j]) - 1, len(net.B[j]) - 1)):
                    with self.subTest(layers=text, j=j, i=i, c=c):
                        keep = net.W[j][i][c]
                        net.W[j][i][c] = keep + h
                        up = net.loss(xs, ys)
                        net.W[j][i][c] = keep - h
                        down = net.loss(xs, ys)
                        net.W[j][i][c] = keep
                        self.assertAlmostEqual(gW[j][i][c], (up - down) / (2 * h), delta=1e-7)
                keep = net.B[j][0]
                net.B[j][0] = keep + h
                up = net.loss(xs, ys)
                net.B[j][0] = keep - h
                down = net.loss(xs, ys)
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
        cases = [("input(3), dense(5), tanh, dense(4), relu, dense(1)", 40, 0.1, 5, False, 9),
                 ("input(3), dense(6), sigmoid, dense(1), tanh", 25, 0.3, 4, False, 2),
                 ("input(3), dense(5), relu, dense(1)", 30, 0.02, 32, True, 4),
                 ("input(4, 4, 2), conv(3, 2), relu, maxpool(2), flatten, dense(1)", 30, 0.05, 3, False, 6),
                 ("input(4, 4, 2), conv(2, 2), tanh, conv(3, 2), relu, maxpool(2), flatten, dense(2), tanh, dense(1)",
                  20, 0.01, 4, True, 8)]
        for text, epochs, alpha, batch, adam, seed in cases:
            with self.subTest(layers=text):
                xs, ys = (XI, YI) if "conv" in text else (X, Y)
                opt = " optimizer adam" if adam else ""
                src = (IMAGES if "conv" in text else DATA) + (
                    f"model net = network({text})\n"
                    f"train net on x, y epochs {epochs} alpha {alpha} batch {batch} seed {seed}{opt}\n"
                    "p = predict net on x\nprint(p * 1000000.0)\n")
                got = [float(v) / 1e6 for v in exe_output(src, "net_ref").strip().strip("[]").split(", ")]
                n, layers = layers_of(text)
                net = Net(n, layers, seed)
                net.train(xs, ys, epochs, alpha, batch, adam)
                want = [o[0] for o in net.forward(xs)[-1]]
                self.assertEqual(len(got), len(want))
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
img = [[0, 1, 2, 3, 1, 0, 2, 1, 3], [3, 2, 1, 0, 1, 2, 1, 3, 0], [1, 1, 0, 2, 3, 2, 0, 1, 1]]
model d = network(input(3, 3, 1), conv(2, 2), relu, maxpool(2), flatten, dense(2), softmax)
train d on img, [0, 1, 1] epochs 4 alpha 0.1 batch 2 seed 5
print(predict d on img)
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
model d = network(input(8, 8, 1), conv(16, 3), relu, conv(16, 3), relu, maxpool(2), flatten, dense(10), softmax)
train d on x, digits[0:1300, 64] epochs 40 alpha 0.002 optimizer adam seed 1
print(accuracy(predict d on tx, digits[1300:, 64]))
'''
        accs = [float(v) for v in exe_output(src, "net_data").split()]
        self.assertEqual(len(accs), 4)
        for name, acc, least in zip(("iris", "digits sgd", "digits adam", "digits cnn"), accs, (0.95, 0.95, 0.95, 0.97)):
            with self.subTest(data=name):
                self.assertGreaterEqual(acc, least)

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
