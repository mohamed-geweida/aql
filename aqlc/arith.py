"""Exact Aql arithmetic, shared by the interpreter and the optimizer's constant folding.

Python numbers behave differently from the CPU in a few places, so every TAC operator goes
through `apply` here (SPEC "Phase 3 defaults"):
  * ints are 64-bit and wrap on overflow (Python ints never overflow);
  * `//` and `%` round toward minus infinity (the caller checks for zero first);
  * float division by zero gives inf / -inf / nan (Python would raise ZeroDivisionError);
  * sqrt of a negative number is nan (Python's math.sqrt would raise);
  * float -> int of nan or an out-of-range value gives the minimum int (like cvttsd2si).
Booleans are the ints 1 and 0.
"""
from __future__ import annotations

import math

INT_MIN = -(2 ** 63)


def wrap(n: int) -> int:
    return (n + 2 ** 63) % 2 ** 64 - 2 ** 63


def fdiv(x: float, y: float) -> float:
    if y == 0.0:
        if x != x or x == 0.0:
            return math.nan
        sign = math.copysign(1.0, x) * math.copysign(1.0, y)
        return math.inf if sign > 0 else -math.inf
    return x / y


def ftoi(x: float) -> int:
    if x != x or x >= 2.0 ** 63 or x < -(2.0 ** 63):
        return INT_MIN
    return int(x)


def fsqrt(x: float) -> float:
    if x < 0.0:
        return math.nan
    return math.sqrt(x)


BINARY = {
    "i+": lambda a, b: wrap(a + b), "i-": lambda a, b: wrap(a - b), "i*": lambda a, b: wrap(a * b),
    "i//": lambda a, b: wrap(a // b), "i%": lambda a, b: a % b,
    "f+": lambda a, b: a + b, "f-": lambda a, b: a - b, "f*": lambda a, b: a * b, "f/": fdiv,
    "ishl": lambda a, b: wrap(a << (b & 63)), "ishr": lambda a, b: a >> (b & 63),   # count mod 64, like the CPU
    "iand": lambda a, b: a & b, "ior": lambda a, b: a | b, "ixor": lambda a, b: a ^ b,
    "i<": lambda a, b: int(a < b), "i<=": lambda a, b: int(a <= b), "i>": lambda a, b: int(a > b),
    "i>=": lambda a, b: int(a >= b), "i==": lambda a, b: int(a == b), "i!=": lambda a, b: int(a != b),
    "f<": lambda a, b: int(a < b), "f<=": lambda a, b: int(a <= b), "f>": lambda a, b: int(a > b),
    "f>=": lambda a, b: int(a >= b), "f==": lambda a, b: int(a == b), "f!=": lambda a, b: int(a != b),
}
UNARY = {
    "ineg": lambda a: wrap(-a), "fneg": lambda a: -a, "not": lambda a: 1 - a,
    "itof": float, "ftoi": ftoi, "sqrt": fsqrt,
}
