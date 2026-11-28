"""Optimizer (Phase 3b, -O1): local optimizations on basic blocks, repeated until nothing changes.

1. Constant propagation + folding inside each basic block: once `t1 = 60` is known, later uses of
   t1 become 60, and `x = 2 * 3` becomes `x = 6`. Arithmetic uses aqlc.arith, exactly like the
   interpreter, so folding can never change the result. `x // 0` and `x % 0` are never folded
   (they must stay runtime errors). `if_false <constant>` becomes a `goto` or disappears.
2. Dead code elimination: code after goto/return/exit up to the next label is unreachable;
   a temporary that is never read is not computed; `goto L` right before `L:` is dropped;
   labels nobody jumps to are dropped.
3. Copy merging: `t3 = a + b; x = t3` (t3 used once) becomes `x = a + b`.
"""
from __future__ import annotations

from .arith import BINARY, UNARY
from .ir import Instr, TacFunction, TacProgram, basic_blocks

PURE = set(BINARY) | set(UNARY) | {"=", "load", "loadi", "loadb"}


def is_const(x: object) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def reads(ins: Instr) -> list[object]:
    """Operands an instruction reads."""
    if ins.op in ("label", "goto"):
        return []
    if ins.op == "call":
        return []
    return [x for x in (ins.a1, ins.a2) if x is not None]


def fold_and_propagate(fn: TacFunction) -> bool:
    changed = False
    out: list[Instr] = []
    for block in basic_blocks(fn.code):
        env: dict[str, object] = {}                   # variable -> known constant
        for ins in block:
            if ins.op not in ("label", "goto", "call"):
                if isinstance(ins.a1, str) and ins.a1 in env:
                    ins.a1, changed = env[ins.a1], True
                if isinstance(ins.a2, str) and ins.a2 in env:
                    ins.a2, changed = env[ins.a2], True
            op = ins.op
            if op in BINARY and is_const(ins.a1) and is_const(ins.a2):
                if not (op in ("i//", "i%") and ins.a2 == 0):
                    ins.op, ins.a1, ins.a2, changed = "=", BINARY[op](ins.a1, ins.a2), None, True
            elif op in UNARY and is_const(ins.a1):
                ins.op, ins.a1, changed = "=", UNARY[op](ins.a1), True
            elif op == "iffalse" and is_const(ins.a1):
                changed = True
                if ins.a1 != 0:
                    continue                          # never jumps: drop it
                ins.op, ins.a1 = "goto", None
            if ins.res is not None and ins.op not in ("label", "goto", "iffalse"):
                env.pop(ins.res, None)
                if ins.op == "=" and is_const(ins.a1):
                    env[ins.res] = ins.a1
            out.append(ins)
    fn.code = out
    return changed


def remove_unreachable(fn: TacFunction) -> bool:
    out: list[Instr] = []
    dead = False
    for ins in fn.code:
        if ins.op == "label":
            dead = False
        if not dead:
            out.append(ins)
        if ins.op in ("goto", "return", "exit"):
            dead = True
    final: list[Instr] = []
    for i, ins in enumerate(out):
        nxt = out[i + 1] if i + 1 < len(out) else None
        if ins.op == "goto" and nxt is not None and nxt.op == "label" and nxt.res == ins.res:
            continue
        final.append(ins)
    targets = {ins.res for ins in final if ins.op in ("goto", "iffalse")}
    final = [ins for ins in final if ins.op != "label" or ins.res in targets]
    changed = len(final) != len(fn.code)
    fn.code = final
    return changed


def use_counts(fn: TacFunction) -> dict[object, int]:
    counts: dict[object, int] = {}
    for ins in fn.code:
        for x in reads(ins):
            if isinstance(x, str):
                counts[x] = counts.get(x, 0) + 1
    return counts


def remove_dead_temps(fn: TacFunction) -> bool:
    counts = use_counts(fn)
    changed = False
    out: list[Instr] = []
    for ins in fn.code:
        if ins.res in fn.temps and counts.get(ins.res, 0) == 0:
            if ins.op in PURE:
                changed = True
                continue
            if ins.op == "call":
                ins.res, changed = None, True
        out.append(ins)
    fn.code = out
    return changed


def merge_copies(fn: TacFunction) -> bool:
    counts = use_counts(fn)
    out: list[Instr] = []
    changed = False
    i = 0
    code = fn.code
    while i < len(code):
        ins = code[i]
        nxt = code[i + 1] if i + 1 < len(code) else None
        if (nxt is not None and nxt.op == "=" and nxt.a1 == ins.res and ins.res in fn.temps
                and counts.get(ins.res, 0) == 1 and ins.op in PURE | {"call"}):
            ins.res = nxt.res
            out.append(ins)
            changed = True
            i += 2
            continue
        out.append(ins)
        i += 1
    fn.code = out
    return changed


def optimize_function(fn: TacFunction) -> None:
    changed = True
    while changed:
        changed = fold_and_propagate(fn)
        changed = remove_unreachable(fn) or changed
        changed = remove_dead_temps(fn) or changed
        changed = merge_copies(fn) or changed


def optimize(prog: TacProgram) -> None:
    for fn in prog.functions.values():
        optimize_function(fn)
