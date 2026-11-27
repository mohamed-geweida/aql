"""SLR(1) table generator and shift-reduce driver (textbook Ch. 7).

Runs on the expression grammar written with natural left recursion
(`grammar.original_expression_grammar()`), which LR parsing handles directly — the Ch. 5 vs
Ch. 7 comparison. Steps: augmented grammar Expr' -> Expr, LR(0) items, closure, goto, the
canonical collection of item sets, then ACTION/GOTO with reduces placed on FOLLOW(A).
"""
from __future__ import annotations

from dataclasses import dataclass

from .grammar import END, Grammar, original_expression_grammar, show
from .tokens import Token

Item = tuple[int, int]          # (production number, dot position)


@dataclass
class SLRTables:
    grammar: Grammar
    states: list[frozenset[Item]]
    action: dict[tuple[int, str], str]       # "s5", "r3", "acc"
    goto: dict[tuple[int, str], int]
    conflicts: list[str]


def augmented_grammar() -> Grammar:
    rules = original_expression_grammar()
    return Grammar({"Expr'": [("Expr",)], **rules}, "Expr'")


def closure(g: Grammar, items: set[Item]) -> frozenset[Item]:
    prods = g.productions
    result = set(items)
    todo = list(items)
    while todo:
        p, dot = todo.pop()
        rhs = prods[p][1]
        if dot < len(rhs) and rhs[dot] in g.rules:
            for q, (lhs, _) in enumerate(prods):
                if lhs == rhs[dot] and (q, 0) not in result:
                    result.add((q, 0))
                    todo.append((q, 0))
    return frozenset(result)


def goto(g: Grammar, items: frozenset[Item], x: str) -> frozenset[Item]:
    prods = g.productions
    moved = {(p, d + 1) for p, d in items if d < len(prods[p][1]) and prods[p][1][d] == x}
    return closure(g, moved)


def build(g: Grammar | None = None) -> SLRTables:
    """Tables for an augmented grammar (production 0 is S' -> S); default: Aql expressions."""
    if g is None:
        g = augmented_grammar()
    prods = g.productions
    symbols = g.nonterminals + g.terminals[:-1]
    states = [closure(g, {(0, 0)})]
    trans: dict[tuple[int, str], int] = {}
    i = 0
    while i < len(states):                     # canonical collection of LR(0) item sets
        for x in symbols:
            nxt = goto(g, states[i], x)
            if nxt:
                if nxt not in states:
                    states.append(nxt)
                trans[(i, x)] = states.index(nxt)
        i += 1

    action: dict[tuple[int, str], str] = {}
    conflicts: list[str] = []

    def put(s: int, a: str, v: str) -> None:
        old = action.get((s, a))
        if old is not None and old != v:
            kind = "shift/reduce" if "s" in (old[0], v[0]) else "reduce/reduce"
            conflicts.append(f"{kind} conflict in state {s} on '{a}': {old} vs {v}")
        else:
            action[(s, a)] = v

    for s, items in enumerate(states):
        for p, d in items:
            lhs, rhs = prods[p]
            if d < len(rhs) and rhs[d] not in g.rules:
                put(s, rhs[d], f"s{trans[(s, rhs[d])]}")
            elif d == len(rhs):
                if p == 0:
                    put(s, END, "acc")
                else:
                    for a in g.follow[lhs]:
                        put(s, a, f"r{p}")
    gotos = {(s, x): t for (s, x), t in trans.items() if x in g.rules}
    return SLRTables(g, states, action, gotos, conflicts)


def parse(t: SLRTables, tokens: list[Token]) -> tuple[bool, list[str]]:
    """Shift-reduce driver. `tokens` must end with `$`. Returns (accepted, trace rows)."""
    prods = t.grammar.productions
    stack: list[int | str] = [0]
    pos = 0
    rows = [f"{'Stack':<50} | {'Input':<30} | Action"]
    while True:
        s = stack[-1]
        a = tokens[pos].kind
        act = t.action.get((s, a))
        st = " ".join(map(str, stack))
        inp = " ".join(tok.lexeme or tok.kind for tok in tokens[pos:])
        if act is None:
            rows.append(f"{st:<50} | {inp:<30} | error")
            return False, rows
        if act == "acc":
            rows.append(f"{st:<50} | {inp:<30} | accept")
            return True, rows
        if act[0] == "s":
            stack += [a, int(act[1:])]
            pos += 1
            rows.append(f"{st:<50} | {inp:<30} | shift {act[1:]}")
        else:
            lhs, rhs = prods[int(act[1:])]
            if rhs:
                del stack[-2 * len(rhs):]
            stack += [lhs, t.goto[(stack[-1], lhs)]]
            rows.append(f"{st:<50} | {inp:<30} | reduce {show(lhs, rhs)}")


def format_tables(t: SLRTables) -> str:
    g = t.grammar
    prods = g.productions
    out = ["Augmented grammar:"]
    out += [f"{n:3}  {show(*p)}" for n, p in enumerate(prods)]
    out.append(f"\nCanonical collection of LR(0) items: {len(t.states)} states")
    for s, items in enumerate(t.states):
        out.append(f"\nI{s}:")
        for p, d in sorted(items):
            lhs, rhs = prods[p]
            body = list(rhs)
            body.insert(d, "•")
            out.append(f"  {lhs} -> {' '.join(body)}")
    out.append("\nACTION (sN = shift to N, rN = reduce by production N, acc = accept):")
    for s in range(len(t.states)):
        cells = [f"{a}:{t.action[(s, a)]}" for a in g.terminals if (s, a) in t.action]
        out.append(f"{s:4}  " + "  ".join(cells))
    out.append("\nGOTO:")
    for s in range(len(t.states)):
        cells = [f"{x}:{t.goto[(s, x)]}" for x in g.nonterminals if (s, x) in t.goto]
        if cells:
            out.append(f"{s:4}  " + "  ".join(cells))
    out.append(f"\nConflicts: {len(t.conflicts)}")
    out += t.conflicts
    return "\n".join(out)
