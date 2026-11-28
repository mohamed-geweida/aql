"""Phase 9c: built-in models (logistic, softmax, knn, kmeans, naive_bayes, tree) on real data.
Each program runs in the interpreter and as an .exe (both must print the same); on Iris the
classifiers must reach good accuracy, and knn, naive Bayes and the tree must make exactly the same
predictions as scikit-learn (when it is installed)."""
import os
import subprocess
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_data import BUILD, analyze, both  # noqa: E402
from test_run import ROOT  # noqa: E402

from aqlc.codegen_x64 import build_exe  # noqa: E402
from aqlc.ir import generate  # noqa: E402
from aqlc.optimize import optimize  # noqa: E402

SPLIT = '''data = read_csv("data/iris.csv")
x = data[0:150:2, 0:4]
y = data[0:150:2, 4]
tx = data[1:150:2, 0:4]
ty = data[1:150:2, 4]
'''


def exe_output(src: str, name: str) -> str:
    """Build and run src as an .exe only (for programs too slow for the interpreter)."""
    program, an, result = analyze(src)
    assert result.errors == [], result.errors
    tac = generate(program, an)
    optimize(tac)
    exe = os.path.join(BUILD, name + ".exe")
    build_exe(tac, exe)
    r = subprocess.run([exe], capture_output=True, cwd=ROOT, timeout=300)
    assert r.returncode == 0, r.stdout
    return r.stdout.decode()


def iris_labels() -> list[float]:
    with open(os.path.join(ROOT, "data", "iris.csv"), encoding="utf-8") as fh:
        return [float(row.split(",")[4]) for row in fh.read().split()[1:]]


def vector_of(line: str) -> list[float]:
    return [float(v) for v in line.strip("[]").split(", ")]


@unittest.skipUnless(os.name == "nt", "native .exe files run on Windows only")
class TestModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.makedirs(BUILD, exist_ok=True)

    def test_iris_accuracy(self):
        src = SPLIT + '''model a = softmax(4, 3)
train a on x, y epochs 500 alpha 0.1 seed 7
model b = knn(5)
train b on x, y
model c = naive_bayes()
train c on x, y
model d = tree(3)
train d on x, y
setosa = x[:, 0] * 0.0
for i in 0..rows(x) { if y[i] == 0.0 { setosa[i] = 1.0 } }
model f = logistic(4)
train f on x, setosa epochs 200 alpha 0.1
model e = kmeans(3)
train e on x seed 1
print(accuracy(predict a on tx, ty), accuracy(predict b on tx, ty), accuracy(predict c on tx, ty), accuracy(predict d on tx, ty))
print(predict b on tx)
print(predict c on tx)
print(predict d on tx)
print(predict e on x)
print(predict f on tx)
'''
        lines = exe_output(src, "iris_models").splitlines()
        accs = [float(v) for v in lines[0].split()]
        for name, acc in zip(("softmax", "knn", "naive_bayes", "tree"), accs):
            with self.subTest(model=name):
                self.assertGreaterEqual(acc, 0.94)
        ty = iris_labels()[1::2]
        logistic = vector_of(lines[5])
        self.assertEqual(logistic, [1.0 if t == 0 else 0.0 for t in ty])   # setosa vs the rest: separable
        clusters = vector_of(lines[4])                    # k-means: each true class mostly in one cluster
        truth = iris_labels()[0::2]
        purity = sum(max(sum(1 for c, t in zip(clusters, truth) if c == k and t == cls) for cls in (0, 1, 2))
                     for k in (0, 1, 2)) / len(truth)
        self.assertGreaterEqual(purity, 0.85)
        try:
            import numpy as np
            from sklearn.naive_bayes import GaussianNB
            from sklearn.neighbors import KNeighborsClassifier
            from sklearn.tree import DecisionTreeClassifier
        except ImportError:
            return
        d = np.loadtxt(os.path.join(ROOT, "data", "iris.csv"), delimiter=",", skiprows=1)
        tr, te = slice(0, 150, 2), slice(1, 150, 2)
        for line, clf in ((lines[1], KNeighborsClassifier(5)), (lines[2], GaussianNB()),
                          (lines[3], DecisionTreeClassifier(max_depth=3, random_state=0))):
            with self.subTest(sklearn=type(clf).__name__):
                want = clf.fit(d[tr, :4], d[tr, 4]).predict(d[te, :4])
                self.assertEqual(vector_of(line), list(want))

    def test_interpreter_agrees(self):
        """Every kind on a small sample: the interpreter and the .exe print exactly the same."""
        src = '''data = read_csv("data/iris.csv")
x = data[0:150:10, 0:4]
y = data[0:150:10, 4]
model a = softmax(4, 3)
train a on x, y alpha 0.05 epochs 20 seed 3
model b = knn(3)
train b on x, y
model c = naive_bayes()
train c on x, y
model d = tree(2)
train d on x, y
model e = kmeans(2)
train e on x epochs 5
model f = logistic(4)
train f on x, y * 0.5 epochs 10 alpha 0.1
print(predict a on x, a.w, a.b)
print(predict b on x, predict c on x, predict d on x[3])
print(predict e on x, predict f on x, f.w, f.b)
'''
        out, code = both(self, src, "models_small")
        self.assertEqual(code, 0)
        self.assertEqual(len(out.decode().splitlines()), 3)

    def test_option_given_twice(self):
        """Options may come in any order, but each at most once (reported while building the AST)."""
        from aqlc.ast_nodes import build_ast
        from aqlc.lexer import lex
        from aqlc.ll1_parser import parse
        tree, errors = parse(lex("model m = linear(1)\ntrain m on [[1]], [2] epochs 2 alpha 0.1 epochs 3")[0])
        self.assertEqual(errors, [])
        program, errors = build_ast(tree)
        self.assertEqual([(e.message, e.line, e.col) for e in errors], [("'epochs' is given twice", 2, 42)])

    def test_runtime_errors(self):
        cases = [
            ('x = [[1, 2], [3, 4]]\nmodel a = softmax(2, 2)\ntrain a on x, [0, 2] epochs 1 alpha 0.1',
             "runtime error line 3: label 2.000000 (row 1) is not one of 0..1"),
            ('x = [[1, 2], [3, 4]]\nmodel d = tree(2)\ntrain d on x, [0, 1.5]',
             "runtime error line 3: label 1.500000 (row 1) is not a whole number >= 0"),
            ('model e = kmeans(3)\ntrain e on [[1, 2], [3, 4]]',
             "runtime error line 2: kmeans(3) needs at least 3 rows, found 2"),
            ('model b = knn(1)\nv = predict b on [1, 2]',
             "runtime error line 2: predict before train: this model has not learned anything yet"),
            ('model b = knn(1)\ntrain b on [[1, 2], [3, 4]], [0, 1]\nv = predict b on [1, 2, 3]',
             "runtime error line 3: predict with this model needs vector[2] or matrix[k,2], found vector[3]"),
        ]
        for i, (src, message) in enumerate(cases):
            with self.subTest(src=src):
                self.assertEqual(both(self, src + '\nprint("never")\n', f"model_err{i}"), ((message + "\n").encode(), 1))


if __name__ == "__main__":
    unittest.main()
