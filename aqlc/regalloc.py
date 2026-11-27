"""Linear-scan register allocation (Phase 6 stretch; Poletto & Sarkar 1999).

1. Liveness (textbook dataflow on basic blocks):  in[B] = use[B] U (out[B] - def[B]),
   out[B] = U in[S] over successors S, repeated until nothing changes.
2. Live interval of a variable = [first, last] instruction index where it is live or used.
   (Over-approximating a loop's holes as one interval is what makes linear scan simple.)
3. Scan intervals by start point. Keep `active` (intervals holding a register). Free the
   registers of intervals that ended; take a free register; if none is free, spill whichever
   interval ends last (it would block a register longest).

Registers are callee-saved (RBX RSI RDI R12 R13), so values survive calls with no extra code;
the function saves the ones it uses in its prologue. Values are 64-bit patterns, so floats live
in these integer registers too and move to XMM0/XMM1 only for arithmetic.
"""
from __future__ import annotations

from .ir import Instr, TacFunction, basic_blocks
from .x64_encoder import R12, R13, RBX, RDI, RSI

POOL = [RBX, RSI, RDI, R12, R13]


def uses_defs(ins: Instr) -> tuple[list[str], list[str]]:
    uses: list[str] = []
    if ins.op not in ("label", "goto", "call"):
        for x in (ins.a1, ins.a2):
            if isinstance(x, str) and x[0] != "@":
                uses.append(x)
    defs = [ins.res] if ins.op not in ("label", "goto", "iffalse") and ins.res is not None else []
    return uses, defs


def live_intervals(fn: TacFunction) -> dict[str, tuple[int, int]]:
    blocks = basic_blocks(fn.code)
    starts, pos = [], 0
    for b in blocks:
        starts.append(pos)
        pos += len(b)
    label_block = {b[0].res: i for i, b in enumerate(blocks) if b[0].op == "label"}
    succ: list[list[int]] = []
    for i, b in enumerate(blocks):
        last = b[-1]
        nxt = [i + 1] if i + 1 < len(blocks) else []
        if last.op == "goto":
            succ.append([label_block[last.res]])
        elif last.op == "iffalse":
            succ.append([label_block[last.res]] + nxt)
        elif last.op in ("return", "exit"):
            succ.append([])
        else:
            succ.append(nxt)

    use_b, def_b = [], []
    for b in blocks:
        u: set[str] = set()
        d: set[str] = set()
        for ins in b:
            uses, defs = uses_defs(ins)
            u |= {x for x in uses if x not in d}
            d |= set(defs)
        use_b.append(u)
        def_b.append(d)
    live_in = [set() for _ in blocks]
    live_out = [set() for _ in blocks]
    changed = True
    while changed:
        changed = False
        for i in range(len(blocks) - 1, -1, -1):
            out: set[str] = set()
            for s in succ[i]:
                out |= live_in[s]
            new_in = use_b[i] | (out - def_b[i])
            if out != live_out[i] or new_in != live_in[i]:
                live_out[i], live_in[i] = out, new_in
                changed = True

    first: dict[str, int] = {}
    last: dict[str, int] = {}

    def mark(x: str, p: int) -> None:
        first[x] = min(first.get(x, p), p)
        last[x] = max(last.get(x, p), p)

    for p in fn.params:
        mark(p, 0)
    for i, b in enumerate(blocks):
        live = set(live_out[i])
        for k in range(len(b) - 1, -1, -1):
            p = starts[i] + k
            for x in live:
                mark(x, p)                  # live after this instruction
            uses, defs = uses_defs(b[k])
            for x in defs:
                mark(x, p)
                live.discard(x)
            for x in uses:
                mark(x, p)
                live.add(x)
    return {x: (first[x], last[x]) for x in first}


def allocate(fn: TacFunction, exclude: set[str]) -> dict[str, int]:
    """Variable -> register for as many variables as the pool allows; the rest stay in stack slots."""
    intervals = sorted(((s, e, x) for x, (s, e) in live_intervals(fn).items() if x not in exclude))
    free = list(POOL)
    active: list[tuple[int, int, str]] = []          # (end, start, name), sorted by end
    where: dict[str, int] = {}
    for start, end, x in intervals:
        still = []
        for item in active:                          # expire intervals that ended before this one
            if item[0] < start:
                free.append(where[item[2]])
            else:
                still.append(item)
        active = still
        if free:
            where[x] = free.pop(0)
            active.append((end, start, x))
        else:
            longest = max(active)
            if longest[0] > end:                     # steal the register of the longest interval
                where[x] = where.pop(longest[2])
                active.remove(longest)
                active.append((end, start, x))
        active.sort()
    return where
