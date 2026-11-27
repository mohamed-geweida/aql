# Benchmark: Aql native .exe vs Python

Machine: Intel64 Family 6 Model 154 Stepping 3, GenuineIntel; Python 3.11.9.
Wall-clock time of the whole process, best of 3 (pure-Python matmul: 1 run). Regenerate with `python tools/benchmark.py`.

| Workload | Aql .exe, stack slots | Aql .exe, linear scan | Python | Aql speed-up | NumPy: process / multiplications only | Result (identical) |
|---|---|---|---|---|---|---|
| loops (20M iterations) | 0.055 s | 0.056 s | 1.495 s | 26.8x | - | `59999997 10000000.000000` |
| recursion fib(30) | 0.013 s | 0.015 s | 0.150 s | 9.8x | - | `832040` |
| matmul 200x200, 10 times | 0.236 s | 0.230 s | 5.675 s | 24.6x | 0.312 s / 0.004 s | `82210.000000` |

An almost empty Aql program takes 0.005 s, so .exe start-up is negligible.

Honest reading: the Aql .exe beats plain Python on loops, calls and a hand-written matrix
multiply, because it is machine code instead of an interpreter loop. "Stack slots" is the
Phase 4 code generator (every value in memory); "linear scan" keeps the busiest values in
the five callee-saved registers. "Aql speed-up" compares the linear-scan .exe with Python.
NumPy is a different story. Its whole process takes 0.312 s, but most of that is starting
Python, importing NumPy and converting the input lists; the 10 multiplications themselves take
only 0.004 s, about 58x less than Aql's whole run. NumPy calls an optimized BLAS
library (SIMD instructions, cache blocking, several threads); Aql's `@` is a simple triple loop
written in Aql, with every value kept in memory. For large matrices NumPy wins clearly.
