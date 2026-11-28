"""The Aql grammar as data, FIRST/FOLLOW, and the LL(1) predictive parsing table.

`GRAMMAR_TEXT` is the only copy of the grammar (SPEC section 5). `LEFT_RECURSIVE_TEXT` holds just
the expression rules in their natural left-recursive form; `original_expression_grammar()` swaps
them in, and `remove_left_recursion_and_factor()` turns that back into the LL(1) rules, showing
each step on the way.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cache

EPS = "ε"
END = "$"

GRAMMAR_TEXT = """
Program   -> StmtList
StmtList  -> Stmt StmtList | ε
Stmt      -> IdStmt | If | While | For | Return | Model | Train | Record | Block
IdStmt    -> id IdRest
IdRest    -> = Expr | ( ArgList ) CallRest | [ IndexList ] = Expr | DOT id = Expr
CallRest  -> = FnBody | ε
FnBody    -> Expr | Block
Block     -> { StmtList }
If        -> if Expr Block ElsePart
ElsePart  -> else ElseBody | ε
ElseBody  -> Block | If
While     -> while Expr Block
For       -> for id in Expr DOTDOT Expr Block
Return    -> return Expr
Model     -> model id = id ( ArgList )
Train     -> train id on Expr TrainY TrainOpts
TrainY    -> , Expr | ε
TrainOpts -> TrainOpt TrainOpts | ε
TrainOpt  -> epochs Expr | alpha Expr | seed Expr | batch Expr | optimizer id
Record    -> record id ( ArgList )
ArgList   -> Expr ArgTail | ε
ArgTail   -> , Expr ArgTail | ε
Expr      -> Or PipeRest
PipeRest  -> PIPE id CallOpt PipeRest | ε
CallOpt   -> ( ArgList ) | ε
Or        -> And OrRest
OrRest    -> or And OrRest | ε
And       -> Not AndRest
AndRest   -> and Not AndRest | ε
Not       -> not Not | Cmp
Cmp       -> Add CmpRest
CmpRest   -> RelOp Add | ε
RelOp     -> == | != | < | > | <= | >=
Add       -> Mul AddRest
AddRest   -> + Mul AddRest | - Mul AddRest | ε
Mul       -> Unary MulRest
MulRest   -> * Unary MulRest | / Unary MulRest | // Unary MulRest
           | % Unary MulRest | @ Unary MulRest | ε
Unary     -> - Unary | predict id on Unary | Postfix
Postfix   -> Primary PostRest
PostRest  -> [ IndexList ] PostRest | DOT id PostRest | ε
IndexList -> Index IndexTail
IndexTail -> , Index | ε
Index     -> Expr SliceRest | : SliceEnd
SliceRest -> : SliceEnd | ε
SliceEnd  -> Expr StepOpt | : StepExpr | ε
StepOpt   -> : StepExpr | ε
StepExpr  -> Expr | ε
Primary   -> num | str | true | false | id CallOpt | ( Expr ) | [ ArgList ]
"""

# The expression rules as one would first write them (left-recursive, not left-factored).
LEFT_RECURSIVE_TEXT = """
Expr    -> Expr PIPE id CallOpt | Or
Or      -> Or or And | And
And     -> And and Not | Not
Cmp     -> Add RelOp Add | Add
Add     -> Add + Mul | Add - Mul | Mul
Mul     -> Mul * Unary | Mul / Unary | Mul // Unary | Mul % Unary | Mul @ Unary | Unary
Postfix -> Postfix [ IndexList ] | Postfix DOT id | Primary
"""

# Names of the helper non-terminals the transformation creates (default: A + "Rest").
REST_NAMES = {"Expr": "PipeRest", "Postfix": "PostRest"}

Rules = dict[str, list[tuple[str, ...]]]


def parse_rules(text: str) -> Rules:
    """`A -> x y | z | ε` lines (a line starting with `|` continues the previous rule)."""
    rules: Rules = {}
    lhs = None
    for raw in text.strip().splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("|"):
            body = line[1:]
        else:
            lhs, body = (s.strip() for s in line.split("->", 1))
            rules.setdefault(lhs, [])
        alt: list[str] = []
        for sym in body.split() + ["|"]:
            if sym == "|":
                if alt:
                    rules[lhs].append(tuple(s for s in alt if s != EPS))
                alt = []
            else:
                alt.append(sym)
    return rules


@dataclass
class Grammar:
    rules: Rules
    start: str
    first: dict[str, set[str]] = field(init=False)
    follow: dict[str, set[str]] = field(init=False)

    def __post_init__(self) -> None:
        self.first = self._compute_first()
        self.follow = self._compute_follow()

    @property
    def nonterminals(self) -> list[str]:
        return list(self.rules)

    @property
    def productions(self) -> list[tuple[str, tuple[str, ...]]]:
        return [(a, rhs) for a, alts in self.rules.items() for rhs in alts]

    @property
    def terminals(self) -> list[str]:
        ts = {s for _, rhs in self.productions for s in rhs if s not in self.rules}
        return sorted(ts) + [END]

    # ---- FIRST / FOLLOW (fixed-point algorithms) ----

    def first_of(self, symbols: tuple[str, ...]) -> set[str]:
        """FIRST of a string of grammar symbols."""
        out: set[str] = set()
        for s in symbols:
            f = self.first[s] if s in self.rules else {s}
            out |= f - {EPS}
            if EPS not in f:
                return out
        out.add(EPS)
        return out

    def _compute_first(self) -> dict[str, set[str]]:
        self.first = {a: set() for a in self.rules}
        changed = True
        while changed:
            changed = False
            for a, rhs in self.productions:
                new = self.first_of(rhs)
                if not new <= self.first[a]:
                    self.first[a] |= new
                    changed = True
        return self.first

    def _compute_follow(self) -> dict[str, set[str]]:
        follow = {a: set() for a in self.rules}
        follow[self.start].add(END)
        changed = True
        while changed:
            changed = False
            for a, rhs in self.productions:
                for i, b in enumerate(rhs):
                    if b not in self.rules:
                        continue
                    rest = self.first_of(rhs[i + 1:])
                    new = (rest - {EPS}) | (follow[a] if EPS in rest else set())
                    if not new <= follow[b]:
                        follow[b] |= new
                        changed = True
        return follow

    # ---- LL(1) table ----

    def ll1_table(self) -> dict[tuple[str, str], list[int]]:
        """M[A, a] -> list of production numbers (more than one = conflict)."""
        table: dict[tuple[str, str], list[int]] = {}
        for n, (a, rhs) in enumerate(self.productions):
            f = self.first_of(rhs)
            targets = (f - {EPS}) | (self.follow[a] if EPS in f else set())
            for t in targets:
                table.setdefault((a, t), []).append(n)
        return table

    def conflicts(self) -> list[str]:
        prods = self.productions
        return [
            f"conflict at M[{a}, {t}]: " + "  /  ".join(show(*prods[n]) for n in ns)
            for (a, t), ns in self.ll1_table().items() if len(ns) > 1
        ]


def show(lhs: str, rhs: tuple[str, ...]) -> str:
    return f"{lhs} -> {' '.join(rhs) if rhs else EPS}"


@cache
def aql_grammar() -> Grammar:
    return Grammar(parse_rules(GRAMMAR_TEXT), "Program")


@cache
def aql_table() -> dict[tuple[str, str], int]:
    g = aql_grammar()
    conflicts = g.conflicts()
    assert not conflicts, conflicts
    return {cell: ns[0] for cell, ns in g.ll1_table().items()}


# ---- left recursion removal and left factoring ----

def reachable(rules: Rules, start: str) -> list[str]:
    seen, todo = [start], [start]
    while todo:
        for rhs in rules[todo.pop()]:
            for s in rhs:
                if s in rules and s not in seen:
                    seen.append(s)
                    todo.append(s)
    return seen


def original_expression_grammar() -> Rules:
    """The expression part of the grammar with its natural left-recursive rules."""
    full = aql_grammar().rules
    lr = parse_rules(LEFT_RECURSIVE_TEXT)
    rest = {REST_NAMES.get(a, a + "Rest") for a in lr}
    return {a: lr.get(a, full[a]) for a in reachable(full, "Expr") if a not in rest}


def remove_left_recursion_and_factor(rules: Rules) -> tuple[Rules, list[str]]:
    """Apply A -> Aα | β  =>  A -> β A', A' -> α A' | ε  and left factoring; log each step."""
    out: Rules = {}
    steps: list[str] = []
    for a, alts in rules.items():
        new = REST_NAMES.get(a, a + "Rest")
        rec = [rhs[1:] for rhs in alts if rhs and rhs[0] == a]
        if rec:
            betas = [rhs for rhs in alts if not rhs or rhs[0] != a]
            out[a] = [beta + (new,) for beta in betas]
            out[new] = [alpha + (new,) for alpha in rec] + [()]
            kind = "remove left recursion"
        elif len(alts) > 1 and len({rhs[:1] for rhs in alts}) == 1:
            k = 0
            while all(len(r) > k and r[k] == alts[0][k] for r in alts):
                k += 1
            out[a] = [alts[0][:k] + (new,)]
            out[new] = [rhs[k:] for rhs in alts]
            kind = "left factor"
        else:
            out[a] = alts
            continue
        before = " | ".join(" ".join(r) or EPS for r in alts)
        after = "\n      ".join(show(x, r) for x in (a, new) for r in out[x])
        steps.append(f"{kind}: {a} -> {before}\n   => {after}")
    return out, steps


# ---- printing (goes straight into the report) ----

def format_grammar(g: Grammar) -> str:
    lines = [f"{n:3}  {show(a, rhs)}" for n, (a, rhs) in enumerate(g.productions)]
    lines.append(f"\n{len(g.nonterminals)} non-terminals, {len(g.terminals)} terminals, "
                 f"{len(g.productions)} productions, {len(g.conflicts())} LL(1) conflicts")
    return "\n".join(lines)


def format_transformation() -> str:
    orig = original_expression_grammar()
    _, steps = remove_left_recursion_and_factor(orig)
    lines = ["Original expression grammar (left-recursive):"]
    lines += [f"  {show(a, rhs)}" for a, alts in orig.items() for rhs in alts]
    lines.append("\nTransformation steps:")
    lines += [f"  {s}" for s in steps]
    return "\n".join(lines)


def _fmt_set(s: set[str]) -> str:
    return "{ " + " ".join(sorted(s, key=lambda x: (x in (EPS, END), x))) + " }"


def format_first_follow(g: Grammar) -> str:
    w = max(map(len, g.nonterminals))
    lines = [f"{'Non-terminal':<{w}}  FIRST", ""]
    lines += [f"{a:<{w}}  {_fmt_set(g.first[a])}" for a in g.nonterminals]
    lines += ["", f"{'Non-terminal':<{w}}  FOLLOW", ""]
    lines += [f"{a:<{w}}  {_fmt_set(g.follow[a])}" for a in g.nonterminals]
    return "\n".join(lines)


def format_ll1_table(g: Grammar) -> str:
    """One row per non-terminal: `terminal: production number`; legend below."""
    table = g.ll1_table()
    w = max(map(len, g.nonterminals))
    lines = ["LL(1) predictive parsing table M[A, a] (numbers = productions listed below)", ""]
    for a in g.nonterminals:
        cells = [f"{t}:{'/'.join(map(str, table[(a, t)]))}" for t in g.terminals if (a, t) in table]
        lines.append(f"{a:<{w}}  " + "  ".join(cells))
    conflicts = g.conflicts()
    lines += ["", f"Conflicts: {len(conflicts)}"] + conflicts + ["", format_grammar(g)]
    return "\n".join(lines)
