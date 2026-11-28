# Benchmark: Aql native .exe vs Python

Machine: Intel64 Family 6 Model 154 Stepping 3, GenuineIntel; Python 3.11.9.
Wall-clock time of the whole process, best of 3 (pure-Python matmul: 1 run). Regenerate with `python tools/benchmark.py`.

| Workload | Aql .exe, stack slots | Aql .exe, linear scan | Python | Aql speed-up | NumPy: process / multiplications only | Result (identical) |
|---|---|---|---|---|---|---|
| loops (20M iterations) | 0.054 s | 0.055 s | 1.442 s | 26.1x | - | `59999997 10000000.000000` |
| recursion fib(30) | 0.013 s | 0.014 s | 0.147 s | 10.6x | - | `832040` |
| matmul 200x200, 10 times | 0.015 s | 0.011 s | 5.727 s | 503.6x | 0.290 s / 0.005 s | `82210.000000` |

An almost empty Aql program takes 0.005 s, so .exe start-up is negligible.

Honest reading: the Aql .exe beats plain Python on loops, calls and a hand-written matrix
multiply, because it is machine code instead of an interpreter loop. "Stack slots" is the
Phase 4 code generator (every value in memory); "linear scan" keeps the busiest values in
the five callee-saved registers. "Aql speed-up" compares the linear-scan .exe with Python.
NumPy: its whole process takes 0.290 s, mostly starting Python, importing NumPy and
converting the input lists; the 10 multiplications themselves take 0.005 s. Aql's `@`
runs a native kernel (Phase 9a): AVX on 4 x 8 blocks, threads for big products, and every
element summed in the same order as the interpreter, so results stay bit-identical (no FMA).
At this size the two kernels are about equally fast and Aql's whole run is much shorter;
larger sizes are in the next table.

## Matrix multiply kernel against NumPy (Phase 9f)

Time of one `a @ b` (n x n, small whole numbers, so all kernels give the same result, checked). Aql: (whole run with R products - whole run with none) / R, best of 3; NumPy: `time.perf_counter` around its loop / R (OpenBLAS, all cores).

| n | Aql exact (default) | Aql `-Ofast` | NumPy | NumPy / Aql exact |
|---|---|---|---|---|
| 200 | 0.45 ms | 0.39 ms | 0.36 ms | 0.80 |
| 500 | 2.88 ms | 2.39 ms | 1.45 ms | 0.50 |
| 1000 | 16.33 ms | 12.99 ms | 7.17 ms | 0.44 |

Element-wise chain `a * b + a - b` on 1000 x 1000 (three passes over memory, two temporaries): Aql 8.92 ms, NumPy 5.86 ms (ratio 0.66).

## Training on digits, whole process (Phase 9f)

Read `data/digits.csv`, shuffle, train on 1300 images (batch 32, Adam), test on 497. The NumPy script ([`tools/bench_models_numpy.py`](../tools/bench_models_numpy.py)) has the same layers and settings but its own random numbers, so accuracies are close, not equal. Best of 3.

| Network | Aql .exe | accuracy | Python + NumPy | accuracy |
|---|---|---|---|---|
| dense 64-32-10, 30 epochs | 0.17 s | 0.971831 | 0.36 s | 0.963783 |
| CNN conv16-conv16-pool-dense10, 40 epochs | 2.40 s | 0.993964 | 2.15 s | 0.985915 |

Honest reading:
- Kernel: at n = 200 Aql's exact kernel is about as fast as NumPy. From 500 up, NumPy's OpenBLAS
  (fused multiply-add, cache blocking, all cores) is about 2-2.5x faster. Aql's default keeps every
  sum in the interpreter's order with no FMA, so its results are bit-identical; `-Ofast` uses FMA
  (not bit-exact) and gains 10-25%.
- Element-wise: each Aql operation is one compiled loop that writes a new matrix (no SIMD, and
  `a * b + a - b` is not fused into one loop); NumPy's loops are vectorized, so it stays faster.
- Whole programs: the dense network trains faster in Aql than in Python + NumPy, because there is
  no interpreter to start or library to import and its small products have no per-call overhead.
  The CNN does more arithmetic per call, and the two are about even.
