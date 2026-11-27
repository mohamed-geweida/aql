"""Table-driven predictive (LL(1)) parser with panic-mode recovery (textbook Ch. 3, 6).

The parser keeps an explicit stack of grammar symbols (no recursion). Each step:
  * top is a terminal  -> it must equal the current token: pop it and advance;
  * top is a non-terminal A, token a -> look up M[A, a] and replace A by that production
    (pushed right-to-left), or report an error if the cell is empty.

Panic mode (on an error):
  1. report the error;
  2. skip input tokens until a sync token: `if while for return model train }` or end of file;
  3. pop the stack down to the nearest StmtList (the "start a new statement" state), which can
     handle every sync token, and continue. A `}` whose `{` was skipped during step 2 has no
     block left on the stack, so it is consumed and parsing resumes after it.
Every recovery step consumes a token or pops a symbol, so parsing always terminates.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .errors import Diagnostic
from .grammar import EPS, END, aql_grammar, aql_table, show
from .tokens import Token

SYNC = {"if", "while", "for", "return", "model", "train", "}", END}
EXPRESSION_NTS = {"Expr", "Or", "And", "Not", "Cmp", "Add", "Mul", "Unary", "Postfix", "Primary"}


@dataclass
class Node:
    symbol: str
    children: list[Node] = field(default_factory=list)
    token: Token | None = None

    def leaves(self) -> list[Token]:
        if self.token is not None:
            return [self.token]
        return [t for c in self.children for t in c.leaves()]

    def format(self, depth: int = 0) -> str:
        label = self.symbol
        if self.token is not None and self.token.lexeme != self.symbol:
            label += f" '{self.token.lexeme}'"
        lines = ["  " * depth + label]
        lines += [c.format(depth + 1) for c in self.children]
        return "\n".join(lines)


def _describe(tok: Token) -> str:
    return "end of file" if tok.kind == END else f"'{tok.lexeme}'"


def _expected(top: str, table: dict[tuple[str, str], int], terminals: list[str]) -> str:
    if top in EXPRESSION_NTS:
        return "an expression"
    options = [t for t in terminals if (top, t) in table] if top in aql_grammar().rules else [top]
    if len(options) <= 4:
        return " or ".join("end of file" if t == END else f"'{t}'" for t in options)
    return ""


def parse(tokens: list[Token], trace: list[str] | None = None) -> tuple[Node, list[Diagnostic]]:
    """Parse a token list (ending with `$`). Returns the parse tree and all syntax errors.
    If `trace` is a list, one row per step (stack | input | action) is appended to it."""
    g = aql_grammar()
    table = aql_table()
    prods = g.productions
    terminals = g.terminals

    root = Node(g.start)
    stack: list[tuple[str, Node | None]] = [(END, None), (g.start, root)]
    errors: list[Diagnostic] = []
    pos = 0
    last_error_pos = -1

    def error(msg: str) -> None:
        nonlocal last_error_pos
        tok = tokens[pos]
        if pos != last_error_pos:          # one error per token, no cascades
            errors.append(Diagnostic("syntax", msg, tok.line, tok.col))
        last_error_pos = pos

    def recover() -> None:
        nonlocal pos
        while tokens[pos].kind not in SYNC:
            pos += 1
        tok = tokens[pos]
        while stack[-1][0] not in ("StmtList", END):
            stack.pop()
        if tok.kind == "}" and not any(sym == "}" for sym, _ in stack):
            pos += 1                       # closes a block whose `{` was skipped
        if stack[-1][0] == END and tok.kind != END:
            stack.append(("StmtList", Node("StmtList")))   # stray `}` at top level: keep going

    while True:
        top, node = stack[-1]
        tok = tokens[pos]
        if trace is not None:
            st = " ".join(s for s, _ in stack)
            inp = " ".join(t.kind for t in tokens[pos:pos + 8]) + (" ..." if len(tokens) - pos > 8 else "")
            trace.append(f"{st[-60:]:>60} | {inp:<40} | ")

        def act(a: str) -> None:
            if trace is not None:
                trace[-1] += a

        if top == END:
            if tok.kind == END:
                act("accept")
                return root, errors
            error(f"unexpected {_describe(tok)}")
            act("error")
            recover()
        elif top not in g.rules:                        # terminal
            if top == tok.kind:
                node.token = tok
                stack.pop()
                pos += 1
                act(f"match {top}")
            else:
                error(f"expected '{top}', found {_describe(tok)}")
                act("error")
                recover()
        elif (top, tok.kind) in table:                  # non-terminal: expand
            n = table[(top, tok.kind)]
            _, rhs = prods[n]
            stack.pop()
            kids = [Node(s) for s in rhs] or [Node(EPS)]
            node.children = kids
            for s, k in reversed(list(zip(rhs, kids))):
                stack.append((s, k))
            act(f"output {show(*prods[n])}")
        else:
            exp = _expected(top, table, terminals)
            error(f"expected {exp}, found {_describe(tok)}" if exp else f"unexpected {_describe(tok)}")
            act("error")
            recover()
