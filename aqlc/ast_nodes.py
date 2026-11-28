"""AST classes and the parse tree -> AST conversion (Phase 2a).

The LL(1) parse tree is full of helper non-terminals (`AddRest`, `MulRest`, `PostRest`, ...)
that exist only to remove left recursion. Here they are dropped: a chain like
`a - b - c` (Add -> Mul AddRest, AddRest -> - Mul AddRest ...) is folded LEFT to right into
Binary(-, Binary(-, a, b), c), which restores the correct left associativity.
`x |> f(2)` becomes the call f(x, 2). Every node keeps the line:col where errors should point
(for operators: the operator token, so `c = a @ b` reports at the `@`).
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields

from .errors import Diagnostic
from .grammar import EPS
from .ll1_parser import Node


@dataclass
class AST:
    line: int
    col: int


# ---- expressions ----

@dataclass
class Num(AST):
    value: int | float


@dataclass
class Str(AST):
    value: str


@dataclass
class Bool(AST):
    value: bool


@dataclass
class Name(AST):
    name: str


@dataclass
class Call(AST):
    name: str
    args: list[AST]


@dataclass
class Binary(AST):
    op: str
    left: AST
    right: AST


@dataclass
class Unary(AST):
    op: str          # "-" or "not"
    operand: AST


@dataclass
class Predict(AST):
    model: str
    x: AST


@dataclass
class Slice(AST):
    start: AST | None
    stop: AST | None
    step: AST | None


@dataclass
class Index(AST):
    base: AST
    items: list[AST]          # each an expression or a Slice (at most two)


@dataclass
class Field(AST):
    base: AST
    name: str                 # T, w or b (checked in the semantic phase)


@dataclass
class VectorLit(AST):
    elements: list[AST]


# ---- statements ----

@dataclass
class Assign(AST):
    target: str
    value: AST


@dataclass
class IndexAssign(AST):
    target: Index
    value: AST


@dataclass
class ExprStmt(AST):
    call: Call


@dataclass
class FuncDef(AST):
    name: str
    params: list[str]
    body: list[AST]           # `f(x) = e` is stored as [Return(e)]


@dataclass
class If(AST):
    cond: AST
    then: list[AST]
    orelse: list[AST] | None  # `else if` = [If(...)]


@dataclass
class While(AST):
    cond: AST
    body: list[AST]


@dataclass
class For(AST):
    var: str
    start: AST
    stop: AST
    body: list[AST]


@dataclass
class Return(AST):
    value: AST


@dataclass
class ModelDecl(AST):
    name: str
    ctor: str
    args: list[AST]


@dataclass
class Train(AST):
    model: str
    x: AST
    y: AST | None                   # None: kmeans learns from x alone
    epochs: AST | None              # the options, in any order in the source (Phase 9c)
    alpha: AST | None
    seed: AST | None
    batch: AST | None = None        # Phase 9d (networks)
    optimizer: str | None = None    # "sgd" or "adam" (networks)


@dataclass
class RecordDecl(AST):
    name: str
    fields: list[str]


@dataclass
class FieldAssign(AST):
    target: Name              # the variable holding the record
    field: str
    value: AST


@dataclass
class BlockStmt(AST):
    body: list[AST]


@dataclass
class Program(AST):
    body: list[AST] = field(default_factory=list)


# ---- conversion ----

class Converter:
    """One method per non-terminal. `kids(n)` = the children of a parse-tree node."""

    def __init__(self) -> None:
        self.errors: list[Diagnostic] = []

    def program(self, root: Node) -> Program:
        return Program(1, 1, self.stmt_list(root.children[0]))

    def stmt_list(self, n: Node) -> list[AST]:
        out: list[AST] = []
        while n.children[0].symbol != EPS:          # StmtList -> Stmt StmtList | ε
            out.append(self.stmt(n.children[0].children[0]))
            n = n.children[1]
        return out

    def block(self, n: Node) -> list[AST]:           # Block -> { StmtList }
        return self.stmt_list(n.children[1])

    def stmt(self, n: Node) -> AST:
        k = n.children
        s = n.symbol
        if s == "IdStmt":
            return self.id_stmt(n)
        if s == "If":
            return self.if_stmt(n)
        if s == "While":
            return While(k[0].token.line, k[0].token.col, self.expr(k[1]), self.block(k[2]))
        if s == "For":
            return For(k[0].token.line, k[0].token.col, k[1].token.lexeme,
                       self.expr(k[3]), self.expr(k[5]), self.block(k[6]))
        if s == "Return":
            return Return(k[0].token.line, k[0].token.col, self.expr(k[1]))
        if s == "Model":
            return ModelDecl(k[1].token.line, k[1].token.col, k[1].token.lexeme,
                             k[3].token.lexeme, self.arg_list(k[5]))
        if s == "Train":                                   # train id on Expr TrainY TrainOpts
            y = self.expr(k[4].children[1]) if k[4].children[0].symbol == "," else None
            opts: dict[str, AST] = {}
            node = k[5]
            while node.children[0].symbol != EPS:          # TrainOpts -> TrainOpt TrainOpts
                opt = node.children[0]
                word = opt.children[0].token
                if word.lexeme in opts:
                    self.errors.append(Diagnostic("semantic", f"'{word.lexeme}' is given twice", word.line, word.col))
                elif word.lexeme == "optimizer":           # optimizer id: the name is checked here
                    name = opt.children[1].token
                    if name.lexeme not in ("sgd", "adam"):
                        self.errors.append(Diagnostic("semantic", f"unknown optimizer '{name.lexeme}' (sgd or adam)",
                                                      name.line, name.col))
                    opts["optimizer"] = name.lexeme
                else:
                    opts[word.lexeme] = self.expr(opt.children[1])
                node = node.children[1]
            return Train(k[1].token.line, k[1].token.col, k[1].token.lexeme, self.expr(k[3]), y,
                         opts.get("epochs"), opts.get("alpha"), opts.get("seed"), opts.get("batch"),
                         opts.get("optimizer"))
        if s == "Record":                                  # record id ( ArgList )
            fields: list[str] = []
            for a in self.arg_list(k[3]):
                if isinstance(a, Name):
                    fields.append(a.name)
                else:
                    self.errors.append(Diagnostic(
                        "semantic", f"fields of record '{k[1].token.lexeme}' must be plain names", a.line, a.col))
            return RecordDecl(k[1].token.line, k[1].token.col, k[1].token.lexeme, fields)
        if s == "Block":
            return BlockStmt(k[0].token.line, k[0].token.col, self.block(n))
        raise AssertionError(s)

    def id_stmt(self, n: Node) -> AST:
        tok = n.children[0].token
        rest = n.children[1].children
        first = rest[0].symbol
        if first == "=":                                  # id = Expr
            return Assign(tok.line, tok.col, tok.lexeme, self.expr(rest[1]))
        if first == "DOT":                                # id . id = Expr
            return FieldAssign(tok.line, tok.col, Name(tok.line, tok.col, tok.lexeme), rest[1].token.lexeme,
                               self.expr(rest[3]))
        if first == "[":                                  # id [ IndexList ] = Expr
            target = Index(rest[0].token.line, rest[0].token.col, Name(tok.line, tok.col, tok.lexeme),
                           self.index_list(rest[1]))
            return IndexAssign(tok.line, tok.col, target, self.expr(rest[4]))
        args = self.arg_list(rest[1])                     # id ( ArgList ) CallRest
        call_rest = rest[3].children
        if call_rest[0].symbol == EPS:
            return ExprStmt(tok.line, tok.col, Call(tok.line, tok.col, tok.lexeme, args))
        params: list[str] = []
        for a in args:
            if isinstance(a, Name):
                params.append(a.name)
            else:
                self.errors.append(Diagnostic(
                    "semantic", f"parameters of '{tok.lexeme}' must be plain names", a.line, a.col))
        body_node = call_rest[1].children[0]               # FnBody -> Expr | Block
        if body_node.symbol == "Block":
            body = self.block(body_node)
        else:
            e = self.expr(body_node)
            body = [Return(e.line, e.col, e)]
        return FuncDef(tok.line, tok.col, tok.lexeme, params, body)

    def if_stmt(self, n: Node) -> If:
        k = n.children
        else_part = k[3].children
        orelse = None
        if else_part[0].symbol == "else":
            body = else_part[1].children[0]                # ElseBody -> Block | If
            orelse = self.block(body) if body.symbol == "Block" else [self.if_stmt(body)]
        return If(k[0].token.line, k[0].token.col, self.expr(k[1]), self.block(k[2]), orelse)

    def arg_list(self, n: Node) -> list[AST]:
        out: list[AST] = []
        if n.children[0].symbol == EPS:
            return out
        out.append(self.expr(n.children[0]))
        tail = n.children[1]
        while tail.children[0].symbol != EPS:              # ArgTail -> , Expr ArgTail | ε
            out.append(self.expr(tail.children[1]))
            tail = tail.children[2]
        return out

    # ---- expressions ----

    def expr(self, n: Node) -> AST:
        s = n.symbol
        k = n.children
        if s == "Expr":                                    # Or PipeRest
            e = self.expr(k[0])
            rest = k[1]
            while rest.children[0].symbol != EPS:          # PIPE id CallOpt PipeRest
                r = rest.children
                tok = r[1].token
                extra = self.call_opt(r[2]) or []
                e = Call(tok.line, tok.col, tok.lexeme, [e] + extra)
                rest = r[3]
            return e
        if s in ("Or", "And", "Add", "Mul"):              # X -> Y XRest: fold left
            e = self.expr(k[0])
            rest = k[1]
            while rest.children[0].symbol != EPS:          # XRest -> op Y XRest
                r = rest.children
                op = r[0].token
                e = Binary(op.line, op.col, op.lexeme, e, self.expr(r[1]))
                rest = r[2]
            return e
        if s == "Not":
            if k[0].symbol == "not":
                return Unary(k[0].token.line, k[0].token.col, "not", self.expr(k[1]))
            return self.expr(k[0])
        if s == "Cmp":                                     # Add CmpRest
            e = self.expr(k[0])
            if k[1].children[0].symbol == EPS:
                return e
            op = k[1].children[0].children[0].token        # CmpRest -> RelOp Add
            return Binary(op.line, op.col, op.lexeme, e, self.expr(k[1].children[1]))
        if s == "Unary":
            first = k[0]
            if first.symbol == "-":
                return Unary(first.token.line, first.token.col, "-", self.expr(k[1]))
            if first.symbol == "predict":
                return Predict(first.token.line, first.token.col, k[1].token.lexeme, self.expr(k[3]))
            return self.expr(first)
        if s == "Postfix":                                 # Primary PostRest
            e = self.expr(k[0])
            rest = k[1]
            while rest.children[0].symbol != EPS:
                r = rest.children
                tok = r[0].token
                if tok.kind == "[":                        # [ IndexList ] PostRest
                    e = Index(tok.line, tok.col, e, self.index_list(r[1]))
                    rest = r[3]
                else:                                      # DOT id PostRest
                    e = Field(tok.line, tok.col, e, r[1].token.lexeme)
                    rest = r[2]
            return e
        if s == "Primary":
            return self.primary(n)
        raise AssertionError(s)

    def primary(self, n: Node) -> AST:
        k = n.children
        tok = k[0].token
        kind = k[0].symbol
        if kind == "num":
            return Num(tok.line, tok.col, tok.value)
        if kind == "str":
            return Str(tok.line, tok.col, tok.value)
        if kind in ("true", "false"):
            return Bool(tok.line, tok.col, kind == "true")
        if kind == "id":
            args = self.call_opt(k[1])
            if args is None:
                return Name(tok.line, tok.col, tok.lexeme)
            return Call(tok.line, tok.col, tok.lexeme, args)
        if kind == "(":
            return self.expr(k[1])
        return VectorLit(tok.line, tok.col, self.arg_list(k[1]))   # [ ArgList ]

    def call_opt(self, n: Node) -> list[AST] | None:
        if n.children[0].symbol == EPS:
            return None
        return self.arg_list(n.children[1])

    def index_list(self, n: Node) -> list[AST]:           # Index IndexTail
        items = [self.index(n.children[0])]
        tail = n.children[1]
        if tail.children[0].symbol != EPS:                 # IndexTail -> , Index
            items.append(self.index(tail.children[1]))
        return items

    def index(self, n: Node) -> AST:
        k = n.children
        if k[0].symbol == ":":                             # : SliceEnd
            stop, step = self.slice_end(k[1])
            return Slice(k[0].token.line, k[0].token.col, None, stop, step)
        e = self.expr(k[0])                                # Expr SliceRest
        rest = k[1].children
        if rest[0].symbol == EPS:
            return e
        stop, step = self.slice_end(rest[1])
        return Slice(rest[0].token.line, rest[0].token.col, e, stop, step)

    def slice_end(self, n: Node) -> tuple[AST | None, AST | None]:
        k = n.children
        if k[0].symbol == EPS:
            return None, None
        if k[0].symbol == ":":                             # : StepExpr
            return None, self.step_expr(k[1])
        step_opt = k[1].children                           # Expr StepOpt
        step = self.step_expr(step_opt[1]) if step_opt[0].symbol == ":" else None
        return self.expr(k[0]), step

    def step_expr(self, n: Node) -> AST | None:
        if n.children[0].symbol == EPS:
            return None
        return self.expr(n.children[0])


def build_ast(tree: Node) -> tuple[Program, list[Diagnostic]]:
    """Convert a parse tree (from an error-free parse) into an AST."""
    c = Converter()
    return c.program(tree), c.errors


def format_ast(node: AST, depth: int = 0) -> str:
    """Indented tree: node name with its plain fields, then child nodes."""
    pad = "  " * depth
    plain = []
    children: list[tuple[str, AST | list[AST]]] = []
    for f in fields(node):
        if f.name in ("line", "col"):
            continue
        v = getattr(node, f.name)
        if isinstance(v, AST) or (isinstance(v, list) and v and isinstance(v[0], AST)):
            children.append((f.name, v))
        elif v is not None and v != []:
            plain.append(repr(v) if isinstance(v, str) and f.name == "value" else str(v))
    lines = [f"{pad}{type(node).__name__} {' '.join(plain)}".rstrip() + f"  @{node.line}:{node.col}"]
    for name, v in children:
        if isinstance(v, list):
            lines.append(f"{pad}  {name}:")
            lines += [format_ast(x, depth + 2) for x in v]
        else:
            lines.append(f"{pad}  {name}:")
            lines.append(format_ast(v, depth + 2))
    return "\n".join(lines)
