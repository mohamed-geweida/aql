"""NumPy reference for the model benchmark (tools/benchmark.py): the same networks, data split,
batch size, epochs and Adam settings as the Aql program, written the usual NumPy way.
Starting weights and the shuffle come from NumPy's generator, so the accuracy is close to Aql's
but not identical.

    python tools/bench_models_numpy.py dense|cnn
"""
import sys

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

rng = np.random.default_rng(1)
data = np.loadtxt("data/digits.csv", delimiter=",", skiprows=1)
data = data[rng.permutation(len(data))]
x, y = data[:1300, :64] / 16.0, data[:1300, 64].astype(int)
tx, ty = data[1300:, :64] / 16.0, data[1300:, 64].astype(int)

if sys.argv[1] == "dense":
    LAYERS = [("dense", 32), ("relu",), ("dense", 10), ("softmax",)]
    EPOCHS, ALPHA = 30, 0.01
else:
    LAYERS = [("conv", 16, 3), ("relu",), ("conv", 16, 3), ("relu",), ("pool", 2), ("flatten",), ("dense", 10), ("softmax",)]
    EPOCHS, ALPHA = 40, 0.002


def build(shape):
    params = []
    for i, layer in enumerate(LAYERS):
        if layer[0] == "dense":
            fan_in, fan_out, wshape = shape[0], layer[1], (shape[0], layer[1])
            shape = (layer[1],)
        elif layer[0] == "conv":
            f, k = layer[1], layer[2]
            fan_in, fan_out, wshape = k * k * shape[2], k * k * f, (k * k * shape[2], f)
            shape = (shape[0] - k + 1, shape[1] - k + 1, f)
        else:
            if layer[0] == "pool":
                shape = (shape[0] // layer[1], shape[1] // layer[1], shape[2])
            if layer[0] == "flatten":
                shape = (int(np.prod(shape)),)
            params.append(None)
            continue
        relu = i + 1 < len(LAYERS) and LAYERS[i + 1][0] == "relu"     # He before relu, else Glorot (as Aql)
        lim = np.sqrt(6.0 / fan_in) if relu else np.sqrt(6.0 / (fan_in + fan_out))
        params.append([rng.uniform(-lim, lim, wshape), np.zeros(wshape[1])])
    return params


def forward(params, a, shape):
    caches = []
    for layer, p in zip(LAYERS, params):
        if layer[0] == "dense":
            caches.append(a)
            a = a @ p[0] + p[1]
        elif layer[0] == "conv":
            k = layer[2]
            win = sliding_window_view(a, (k, k), axis=(1, 2)).transpose(0, 1, 2, 4, 5, 3)
            cols = win.reshape(-1, k * k * a.shape[3])
            caches.append((a.shape, cols))
            a = (cols @ p[0] + p[1]).reshape(a.shape[0], a.shape[1] - k + 1, a.shape[2] - k + 1, -1)
        elif layer[0] == "relu":
            a = np.maximum(a, 0.0)
            caches.append(a)
        elif layer[0] == "pool":
            s = layer[1]
            b, h, w, c = a.shape
            win = a[:, :h // s * s, :w // s * s].reshape(b, h // s, s, w // s, s, c).transpose(0, 1, 3, 5, 2, 4)
            win = win.reshape(b, h // s, w // s, c, s * s)
            caches.append((a.shape, win.argmax(axis=4)))
            a = win.max(axis=4)
        elif layer[0] == "flatten":
            caches.append(a.shape)
            a = a.reshape(a.shape[0], -1)
        else:
            e = np.exp(a - a.max(axis=1, keepdims=True))
            a = e / e.sum(axis=1, keepdims=True)
            caches.append(None)
    return a, caches


def backward(params, caches, d):
    grads = [None] * len(LAYERS)
    for i in range(len(LAYERS) - 1, -1, -1):
        layer, cache = LAYERS[i], caches[i]
        if layer[0] == "dense":
            grads[i] = [cache.T @ d, d.sum(axis=0)]
            d = d @ params[i][0].T
        elif layer[0] == "conv":
            shape, cols = cache
            k = layer[2]
            dd = d.reshape(-1, d.shape[3])
            grads[i] = [cols.T @ dd, dd.sum(axis=0)]
            dcols = (dd @ params[i][0].T).reshape(d.shape[0], d.shape[1], d.shape[2], k, k, shape[3])
            img = np.zeros(shape)
            for di in range(k):
                for dj in range(k):
                    img[:, di:di + d.shape[1], dj:dj + d.shape[2]] += dcols[:, :, :, di, dj]
            d = img
        elif layer[0] == "relu":
            d = d * (cache > 0.0)
        elif layer[0] == "pool":
            shape, where = cache
            s = layer[1]
            b, h2, w2, c = d.shape
            win = np.zeros((b, h2, w2, c, s * s))
            np.put_along_axis(win, where[..., None], d[..., None], axis=4)
            win = win.reshape(b, h2, w2, c, s, s).transpose(0, 1, 4, 2, 5, 3).reshape(b, h2 * s, w2 * s, c)
            img = np.zeros(shape)
            img[:, :h2 * s, :w2 * s] = win
            d = img
        elif layer[0] == "flatten":
            d = d.reshape(cache)
    return grads


image = LAYERS[0][0] == "conv"
shape = (8, 8, 1) if image else (64,)
params = build(shape)
moments = [[[np.zeros_like(v), np.zeros_like(v)] for v in p] if p else None for p in params]
t = 0
for epoch in range(EPOCHS):
    order = rng.permutation(len(x))
    for first in range(0, len(x), 32):
        rows = order[first:first + 32]
        xb = x[rows].reshape(-1, 8, 8, 1) if image else x[rows]
        out, caches = forward(params, xb, shape)
        d = out.copy()
        d[np.arange(len(rows)), y[rows]] -= 1.0
        grads = backward(params, caches, d / len(rows))
        t += 1
        for p, g, m in zip(params, grads, moments):
            if p is None:
                continue
            for v, gv, mv in zip(p, g, m):
                mv[0] = 0.9 * mv[0] + 0.1 * gv
                mv[1] = 0.999 * mv[1] + 0.001 * gv * gv
                v -= ALPHA * (mv[0] / (1 - 0.9 ** t)) / (np.sqrt(mv[1] / (1 - 0.999 ** t)) + 1e-8)
out, _ = forward(params, tx.reshape(-1, 8, 8, 1) if image else tx, shape)
print("%.6f" % (out.argmax(axis=1) == ty).mean())
