# Benchmark: Aql native .exe vs Python

Machine: Intel64 Family 6 Model 154 Stepping 3, GenuineIntel; Python 3.11.9.
Wall-clock time of the whole process, best of 3 (pure-Python matmul: 1 run). Regenerate with `python tools/benchmark.py`.

| Workload | Aql .exe, stack slots | Aql .exe, linear scan | Python | Aql speed-up | NumPy: process / multiplications only | Result (identical) |
|---|---|---|---|---|---|---|
| loops (20M iterations) | 0.055 s | 0.056 s | 1.468 s | 26.3x | - | `59999997 10000000.000000` |
| recursion fib(30) | 0.014 s | 0.015 s | 0.148 s | 10.1x | - | `832040` |
| matmul 200x200, 10 times | 0.015 s | 0.011 s | 6.325 s | 557.7x | 0.301 s / 0.005 s | `82210.000000` |

An almost empty Aql program takes 0.005 s, so .exe start-up is negligible.

Honest reading: the Aql .exe beats plain Python on loops, calls and a hand-written matrix
multiply, because it is machine code instead of an interpreter loop. "Stack slots" is the
Phase 4 code generator (every value in memory); "linear scan" keeps the busiest values in
the five callee-saved registers. "Aql speed-up" compares the linear-scan .exe with Python.
NumPy: its whole process takes 0.301 s, mostly starting Python, importing NumPy and
converting the input lists; the 10 multiplications themselves take 0.005 s. Aql's `@`
runs a native kernel (Phase 9a): AVX on 4 x 8 blocks, threads for big products, and every
element summed in the same order as the interpreter, so results stay bit-identical (no FMA).
At this size the two kernels are about equally fast and Aql's whole run is much shorter. On
large matrices NumPy's BLAS (FMA, cache blocking) is still up to about 2x faster; `-Ofast`
(fused multiply-add, not bit-exact) closes part of that gap.
