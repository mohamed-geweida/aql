"""Semantic analysis (Phase 2c): scopes, type inference, shape checking, per-call specialization.

How it works, in plain words:
  1. Collect the top-level function definitions (they can be called before they appear).
  2. Declare every variable of a scope (every name assigned anywhere in it) in the scope's
     hash table, with an unknown type.
  3. "Look-ahead" typing: walk the scope's statements silently, again and again, merging the type
     of every assignment into its variable (int + float -> float), until nothing changes.
  4. Walk once more with reporting on: now every rule is checked and errors are recorded.
Functions have no annotations, so a function is checked once per distinct tuple of argument
types ("specialization", like C++ templates). Each specialization gets its own scope. Its errors
are reported at the call site, prefixed with the function's name: `product(a, b): ...`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import ast_nodes as A
from .errors import Diagnostic
from .symtab import Scope, Symbol
from .types import (ANY, BOOL, dim_str, ERROR, FLOAT, INT, NONE, STR, UNKNOWN, Type, can_assign, compatible, is_array,
                    is_number, has_unknown, is_poison, list_of, matrix, meet, merge, model, record_type,
                    slice_length, unify, vector)

BUILTINS = ["print", "sum", "mean", "std", "dot", "normalize", "minmax", "linear", "len", "substr", "chr", "str",
            "list", "append", "pop", "shl", "shr", "band", "bor", "bxor", "read_file", "write_file",
            "args", "exit", "file_exists",
            "read_csv", "rows", "cols", "exp", "log", "tanh", "abs", "sqrt", "argmax", "shuffle", "accuracy", "mse"]
# Phase 9b: data and math built-ins (typed by Analyzer.data_builtin)
DATA_BUILTINS = ("read_csv", "rows", "cols", "exp", "log", "tanh", "abs", "sqrt", "argmax", "shuffle",
                 "accuracy", "mse")
MATH_FUNCS = ("exp", "log", "tanh", "abs", "sqrt")
# Phase 9c: model kinds -> (train options allowed, options required); kmeans learns without y
MODEL_KINDS = {"linear": (("epochs", "alpha", "seed"), ("epochs", "alpha")),
               "logistic": (("epochs", "alpha", "seed"), ("epochs", "alpha")),
               "softmax": (("epochs", "alpha", "seed"), ("epochs", "alpha")),
               "knn": ((), ()), "kmeans": (("epochs", "seed"), ()), "naive_bayes": ((), ()), "tree": ((), ()),
               "network": (("epochs", "alpha", "seed", "batch", "optimizer"), ("epochs", "alpha"))}
# network layers (Phase 9d): an activation code per dense layer (0: none)
NET_ACTS = ("", "relu", "sigmoid", "tanh", "softmax")
NET_LAST = ("the last layer must be dense(1) (a number), dense(1), sigmoid (a 0/1 label) "
            "or dense(c), softmax with c >= 2 (a class label)")


def model_kind(t: Type) -> str:
    return t.rname or "linear"
LIST_BUILTINS = ("list", "append", "pop", "len")
# string built-ins (SPEC §7a): name -> (allowed types per argument, result type)
STRING_BUILTINS: dict[str, tuple[tuple[tuple[Type, ...], ...], Type]] = {
    "substr": (((STR,), (INT,), (INT,)), STR),
    "chr": (((INT,),), STR),
    "str": (((INT, FLOAT, BOOL, STR),), STR),
    # bits, files, arguments, exit (Phase 8d); args() is filled in below (it needs list_of)
    "shl": (((INT,), (INT,)), INT), "shr": (((INT,), (INT,)), INT), "band": (((INT,), (INT,)), INT),
    "bor": (((INT,), (INT,)), INT), "bxor": (((INT,), (INT,)), INT),
    "read_file": (((STR,),), STR), "write_file": (((STR,), (STR,)), NONE), "exit": (((INT,),), NONE),
    "file_exists": (((STR,),), BOOL),                   # Phase 8e: for import errors in the self-hosted compiler
}
STRING_BUILTINS["args"] = ((), list_of(STR))          # args() -> list[str]
# Intrinsics: only runtime.aql may call them. name -> (parameter types, result type)
INTRINSICS: dict[str, tuple[tuple[Type, ...], Type]] = {
    "__alloc": ((INT,), INT), "__load": ((INT,), FLOAT), "__loadi": ((INT,), INT),
    "__store": ((INT, FLOAT), NONE), "__storei": ((INT, INT), NONE), "__putc": ((INT,), NONE),
    "__exit": ((INT,), NONE), "__float": ((INT,), FLOAT), "__trunc": ((FLOAT,), INT),
    "__sqrt": ((FLOAT,), FLOAT), "__write": ((STR,), NONE),
    "__readf": ((INT,), INT), "__writef": ((INT, INT), INT), "__cmdline": ((), INT),
    "__mmk": ((INT, INT, INT, INT, INT, INT), NONE),    # matrix-multiply kernel (Phase 9a)
    "__ewk": ((INT, INT, INT, INT, INT), NONE),         # element-wise kernel (Phase 9f)
    "__loadb": ((INT,), INT), "__storeb": ((INT, INT), NONE),   # one byte at a byte address (packed strings)
}
MAX_SPECS = 50
MAX_PASSES = 50
VERBS = {"+": "add", "-": "subtract", "*": "multiply", "/": "divide"}


@dataclass
class Spec:
    """One specialized copy of a function, for one tuple of argument types."""
    fdef: A.FuncDef
    argtypes: tuple[Type, ...]
    scope: Scope
    ret: Type | None = None
    errors: list[Diagnostic] = field(default_factory=list)
    global_reads: set[str] = field(default_factory=set)
    in_progress: bool = True
    used: bool = False
    provisional: bool = False   # built from a not-yet-known return type: rebuild on the next pass
    types: dict[int, Type] = field(default_factory=dict)      # id(expression) -> its type in this copy
    callees: dict[int, "Spec"] = field(default_factory=dict)  # id(call) -> the copy it calls

    @property
    def runtime(self) -> bool:
        return self.fdef.name.startswith("__")

    @property
    def label(self) -> str:
        return f"{self.fdef.name}({', '.join(self.fdef.params)})"


class Ctx:
    """Where we are: which scope, which specialization (None = main program), report or not."""

    def __init__(self, scope: Scope, spec: Spec | None, report: bool, errors: list[Diagnostic]) -> None:
        self.scope = scope
        self.spec = spec
        self.report = report
        self.errors = errors
        self.changed = False
        self.definite: set[str] = set()     # names definitely assigned at this point
        self.seen: list[str] = []           # names created so far (for the typo warning)
        self.types: dict[int, Type] = {}    # filled in the reporting walk, used by the TAC generator
        self.callees: dict[int, Spec] = {}


@dataclass
class Result:
    errors: list[Diagnostic]
    warnings: list[Diagnostic]
    scopes: list[Scope]


def assigned_names(stmts: list[A.AST], out: list[A.AST]) -> None:
    """Every statement that creates a variable, in source order (not inside nested functions)."""
    for s in stmts:
        if isinstance(s, (A.Assign, A.For, A.ModelDecl)):
            out.append(s)
        if isinstance(s, A.If):
            assigned_names(s.then, out)
            if s.orelse:
                assigned_names(s.orelse, out)
        elif isinstance(s, (A.While, A.For, A.BlockStmt)):
            assigned_names(s.body, out)


def contains_return(stmts: list[A.AST]) -> bool:
    for s in stmts:
        if isinstance(s, A.Return):
            return True
        if isinstance(s, A.If) and (contains_return(s.then) or (s.orelse and contains_return(s.orelse))):
            return True
        if isinstance(s, (A.While, A.For, A.BlockStmt)) and contains_return(s.body):
            return True
    return False


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance (dynamic programming, one row at a time)."""
    prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i]
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[len(b)]


def int_args(e: A.AST, name: str, count: int) -> list[int] | None:
    """The int literal arguments of a call `name(...)` with `count` of them, all >= 1, else None."""
    if not (isinstance(e, A.Call) and e.name == name and len(e.args) == count):
        return None
    values = [literal_int(x) or 0 for x in e.args]
    return values if min(values) >= 1 else None


def network_layers(args: list[A.AST]) -> tuple[int, list[tuple[int, ...]], A.AST | None, str]:
    """network(input(...), layer, ...) -> (n, layers, None, "") or, when the list is wrong, (0, [], the
    offending argument or None, the message). n = the number of input features (h * w * c for an
    image). Each layer is (kind, units or filters, size, h, w, c, activation code), kind 0 dense,
    1 conv(filters, size), 2 maxpool(size); h, w, c = the image it gets. flatten adds no layer."""
    shape = None
    if args:
        shape = int_args(args[0], "input", 1) or int_args(args[0], "input", 3)
    if not shape:
        return 0, [], args[0] if args else None, \
            "a network starts with input(n) or input(height, width, channels): int literals >= 1"
    layers: list[tuple[int, ...]] = []
    can_act = False                                     # an activation may follow (dense or conv just before)
    for a in args[1:]:
        name = a.name if isinstance(a, (A.Call, A.Name)) else ""
        image = len(shape) == 3
        if name in ("conv", "maxpool", "flatten") and not image:
            return 0, [], a, f"{name} needs an image: start with input(height, width, channels)"
        if isinstance(a, A.Call) and name == "dense":
            if int_args(a, "dense", 1) is None:
                return 0, [], a, "dense(units) needs an int literal >= 1"
            if image:
                return 0, [], a, "dense needs flat input: put flatten after the conv and maxpool layers"
            layers.append((0, literal_int(a.args[0]), 0, 0, 0, 0, 0))
            shape, can_act = [layers[-1][1]], True
        elif isinstance(a, A.Call) and name == "conv":
            f_k = int_args(a, "conv", 2)
            if f_k is None or f_k[1] > min(shape[0], shape[1]):
                return 0, [], a, f"conv(filters, size) needs int literals >= 1 with size <= {min(shape[0], shape[1])}"
            layers.append((1, f_k[0], f_k[1], shape[0], shape[1], shape[2], 0))
            shape, can_act = [shape[0] - f_k[1] + 1, shape[1] - f_k[1] + 1, f_k[0]], True
        elif isinstance(a, A.Call) and name == "maxpool":
            p = int_args(a, "maxpool", 1)
            if p is None or p[0] > min(shape[0], shape[1]):
                return 0, [], a, f"maxpool(size) needs an int literal from 1 to {min(shape[0], shape[1])}"
            layers.append((2, 0, p[0], shape[0], shape[1], shape[2], 0))
            shape, can_act = [shape[0] // p[0], shape[1] // p[0], shape[2]], False
        elif isinstance(a, A.Name) and name == "flatten":
            shape, can_act = [shape[0] * shape[1] * shape[2]], False
        elif isinstance(a, A.Name) and name in NET_ACTS[1:]:
            if not can_act:
                return 0, [], a, f"'{name}' must follow a dense or conv layer (one activation per layer)"
            layers[-1] = layers[-1][:6] + (NET_ACTS.index(name),)
            can_act = False
        else:
            return 0, [], a, "a network layer is dense(k), conv(f, k), maxpool(p), flatten, relu, sigmoid, tanh or softmax"
    if not layers or layers[-1][0] != 0 or len(shape) != 1:
        return 0, [], None, NET_LAST
    units, act = layers[-1][1], layers[-1][6]
    if any(layer[6] == 4 for layer in layers[:-1]) or (act == 4 and units < 2) or (act != 4 and units != 1):
        return 0, [], None, NET_LAST
    n = 1
    for v in [literal_int(x) for x in args[0].args]:
        n = n * v
    return n, layers, None, ""


def literal_int(e: A.AST | None) -> int | None:
    """The value of an int literal like `3` or `-3`, else None."""
    if isinstance(e, A.Num) and isinstance(e.value, int):
        return e.value
    if isinstance(e, A.Unary) and e.op == "-" and isinstance(e.operand, A.Num) and isinstance(e.operand.value, int):
        return -e.operand.value
    return None


class Analyzer:
    def __init__(self, program: A.Program, runtime: A.Program | None = None, where=None) -> None:
        # where(line) names a source position in messages: "line 6", or "lib.aql line 6" for imports
        self.where = where if where is not None else (lambda line: f"line {line}")
        self.program = program
        self.builtins = Scope("builtins")
        for name in BUILTINS:
            self.builtins.insert(Symbol(name, "builtin"))
        self.globals = Scope("global", self.builtins)
        self.funcs: dict[str, A.FuncDef] = {}
        self.top_defs: set[int] = set()
        self.memo: dict[tuple[str, tuple[Type, ...]], Spec] = {}
        self.spec_counts: dict[str, int] = {}
        self.errors: list[Diagnostic] = []
        self.warnings: list[Diagnostic] = []
        self.rt_funcs: dict[str, A.FuncDef] = {}      # runtime.aql: a separate namespace
        self.records: dict[str, A.RecordDecl] = {}    # record name -> declaration (SPEC §7a)
        self.field_types: dict[str, list[Type | None]] = {}   # record name -> inferred field types
        self.fields_changed = False
        self.main_types: dict[int, Type] = {}
        self.main_callees: dict[int, Spec] = {}
        if runtime is not None:
            for s in runtime.body:
                assert isinstance(s, A.FuncDef) and s.name.startswith("__"), "runtime.aql: only __ functions"
                self.rt_funcs[s.name] = s

    # ---- driver ----

    def run(self) -> Result:
        body = self.program.body
        for s in body:
            if isinstance(s, A.FuncDef):
                self.top_defs.add(id(s))
                if s.name.startswith("__"):
                    self.errors.append(Diagnostic("semantic", "names starting with __ are reserved for the runtime",
                                                  s.line, s.col))
                elif s.name in BUILTINS:
                    self.errors.append(Diagnostic("semantic", f"'{s.name}' is a built-in and cannot be redefined", s.line, s.col))
                elif s.name in self.funcs:
                    self.errors.append(Diagnostic("semantic", f"function '{s.name}' is defined twice", s.line, s.col))
                else:
                    self.funcs[s.name] = s
                    self.globals.insert(Symbol(s.name, "function", None, s.line, s.col))
            if isinstance(s, A.RecordDecl):
                self.top_defs.add(id(s))
                if s.name.startswith("__"):
                    self.errors.append(Diagnostic("semantic", "names starting with __ are reserved for the runtime",
                                                  s.line, s.col))
                elif s.name in BUILTINS or s.name in self.funcs or s.name in self.records:
                    self.errors.append(Diagnostic("semantic", f"'{s.name}' is already a function or record name",
                                                  s.line, s.col))
                elif len(set(s.fields)) != len(s.fields):
                    self.errors.append(Diagnostic("semantic", f"record '{s.name}' has a field name twice",
                                                  s.line, s.col))
                else:
                    self.records[s.name] = s
                    self.field_types[s.name] = [None] * len(s.fields)
                    self.globals.insert(Symbol(s.name, "record", record_type(s.name), s.line, s.col))
        self.declare(self.globals, body)

        for _ in range(MAX_PASSES):                 # look-ahead typing of the globals (and record fields)
            self.memo, self.spec_counts = {}, {}
            self.fields_changed = False
            ctx = Ctx(self.globals, None, False, [])
            self.block(ctx, body, set())
            if not ctx.changed and not self.fields_changed:
                break
        self.memo, self.spec_counts = {}, {}
        ctx = Ctx(self.globals, None, True, self.errors)
        self.block(ctx, body, set())
        self.main_types, self.main_callees = ctx.types, ctx.callees

        scopes = [self.builtins, self.globals] + [s.scope for s in self.memo.values() if s.used]
        return Result(unique_sorted(self.errors), unique_sorted(self.warnings), scopes)

    def is_callable(self, ctx: Ctx, name: str) -> bool:
        """A built-in, a function or a record (records are constructed like calls)."""
        runtime = ctx.spec is not None and ctx.spec.runtime
        return name in BUILTINS or name in self.funcs_for(ctx) or (name in self.records and not runtime)

    def funcs_for(self, ctx: Ctx) -> dict[str, A.FuncDef]:
        """The functions visible here: runtime code sees only runtime functions."""
        return self.rt_funcs if ctx.spec is not None and ctx.spec.runtime else self.funcs

    def declare(self, scope: Scope, stmts: list[A.AST], funcs: dict[str, A.FuncDef] | None = None) -> None:
        if funcs is None:
            funcs = self.funcs
        found: list[A.AST] = []
        assigned_names(stmts, found)
        for s in found:
            name = s.var if isinstance(s, A.For) else s.name if isinstance(s, A.ModelDecl) else s.target
            if name in BUILTINS or name in funcs or name in self.records:
                continue                              # reported by the assignment itself
            kind = "model" if isinstance(s, A.ModelDecl) else "variable"
            scope.insert(Symbol(name, kind, None, s.line, s.col))

    def specialize(self, ctx: Ctx, fdef: A.FuncDef, argtypes: tuple[Type, ...], call: A.Call) -> Spec | None:
        key = (fdef.name, argtypes)
        if key in self.memo:
            return self.memo[key]
        count = self.spec_counts.get(fdef.name, 0)
        if count >= MAX_SPECS:
            self.error(ctx, call, f"'{fdef.name}' needs more than {MAX_SPECS} specializations "
                                  "(its argument shapes keep changing)")
            return None
        self.spec_counts[fdef.name] = count + 1
        label = f"{fdef.name}({', '.join(str(t) for t in argtypes)})"
        spec = Spec(fdef, argtypes, Scope(label, self.globals))
        if not contains_return(fdef.body):
            # Known from the start: no value. (Leaving it unknown until the end made every caller in a
            # recursive cycle of no-value functions provisional forever, so stale copies survived.)
            spec.ret = NONE
        self.memo[key] = spec
        params: set[str] = set()
        for p, t in zip(fdef.params, argtypes):
            if not spec.scope.insert(Symbol(p, "parameter", t, fdef.line, fdef.col)):
                spec.errors.append(Diagnostic("semantic", f"parameter '{p}' appears twice", fdef.line, fdef.col))
            params.add(p)
        self.declare(spec.scope, fdef.body, self.rt_funcs if spec.runtime else self.funcs)

        for _ in range(MAX_PASSES):
            spec.provisional = False
            c = Ctx(spec.scope, spec, False, [])
            self.block(c, fdef.body, set(params))
            if not c.changed:
                break
        spec.provisional = False
        c = Ctx(spec.scope, spec, True, spec.errors)
        c.types, c.callees = spec.types, spec.callees
        c.seen = list(fdef.params)
        _, terminates = self.block(c, fdef.body, set(params))
        if contains_return(fdef.body):
            if not terminates:
                spec.errors.append(Diagnostic("semantic", f"'{fdef.name}' does not return a value on every path",
                                              fdef.line, fdef.col))
            if spec.ret is None and not spec.errors:          # else it's a follow-on error
                spec.errors.append(Diagnostic("semantic", f"cannot infer the return type of '{fdef.name}'",
                                              fdef.line, fdef.col))
        else:
            spec.ret = NONE
        spec.scope.name += f" -> {spec.ret or '?'}"
        spec.in_progress = False
        return spec

    # ---- helpers ----

    def error(self, ctx: Ctx, node: A.AST, msg: str) -> Type:
        if ctx.report:
            ctx.errors.append(Diagnostic("semantic", msg, node.line, node.col))
        return ERROR

    def warn(self, ctx: Ctx, node: A.AST, msg: str) -> None:
        if ctx.report and not (ctx.spec is not None and ctx.spec.runtime):
            self.warnings.append(Diagnostic("semantic", msg, node.line, node.col, "warning"))

    def set_type(self, ctx: Ctx, sym: Symbol, t: Type, node: A.AST) -> None:
        """Merge an assignment's type into its variable (look-ahead rule)."""
        new = merge(sym.type, t)
        if new is None:
            self.error(ctx, node, f"'{sym.name}' is {sym.type}; cannot assign {t} to it")
        elif new != sym.type:
            sym.type = new
            ctx.changed = True

    def typo_check(self, ctx: Ctx, node: A.AST, name: str) -> None:
        if name in ctx.seen:
            return
        # ALL_CAPS names are constants, often deliberately alike (S_LE, S_NE): no warning (8e)
        if len(name) >= 4 and not name.isupper():
            for other in ctx.seen:
                if edit_distance(name, other) == 1:
                    self.warn(ctx, node, f"'{name}' is a new variable; did you mean '{other}'?")
                    break
        ctx.seen.append(name)

    # ---- statements ----

    def block(self, ctx: Ctx, stmts: list[A.AST], definite: set[str]) -> tuple[set[str], bool]:
        """Check a statement list. Returns (names definitely assigned after it, always returns?)."""
        for s in stmts:
            definite, returns = self.stmt(ctx, s, definite)
            if returns:
                return definite, True
        return definite, False

    def stmt(self, ctx: Ctx, s: A.AST, d: set[str]) -> tuple[set[str], bool]:
        ctx.definite = d
        if isinstance(s, A.Assign):
            t = self.value(ctx, s.value)
            if s.target.startswith("__") and (ctx.spec is None or not ctx.spec.runtime):
                self.error(ctx, s, "names starting with __ are reserved for the runtime")
                return d, False
            if self.is_callable(ctx, s.target):
                self.error(ctx, s, f"cannot assign to '{s.target}': it is a function name")
                return d, False
            sym = ctx.scope.lookup_local(s.target)
            if sym.kind == "model":
                self.error(ctx, s, f"'{s.target}' is a model; it cannot be reassigned")
            else:
                if ctx.report:
                    self.typo_check(ctx, s, s.target)
                self.set_type(ctx, sym, t, s)
            return d | {s.target}, False
        if isinstance(s, A.IndexAssign):
            self.index_assign(ctx, s)
            return d, False
        if isinstance(s, A.ExprStmt):
            self.call(ctx, s.call)
            return d, False
        if isinstance(s, A.FuncDef):
            if id(s) not in self.top_defs:
                self.error(ctx, s, "functions can only be defined at the top level")
            return d, False
        if isinstance(s, A.If):
            self.condition(ctx, s.cond, "if")
            d1, r1 = self.block(ctx, s.then, set(d))
            d2, r2 = self.block(ctx, s.orelse, set(d)) if s.orelse is not None else (d, False)
            if r1 and r2:
                return d1 | d2, True
            if r1:
                return d2, False
            if r2:
                return d1, False
            return d1 & d2, False
        if isinstance(s, A.While):
            self.condition(ctx, s.cond, "while")
            self.block(ctx, s.body, set(d))
            return d, False
        if isinstance(s, A.For):
            for bound in (s.start, s.stop):
                t = self.value(ctx, bound)
                if not is_poison(t) and t != INT:
                    self.error(ctx, bound, f"for-loop bounds must be int, found {t}")
            if self.is_callable(ctx, s.var):
                self.error(ctx, s, f"cannot assign to '{s.var}': it is a function name")
            else:
                if ctx.report:
                    self.typo_check(ctx, s, s.var)
                self.set_type(ctx, ctx.scope.lookup_local(s.var), INT, s)
            self.block(ctx, s.body, d | {s.var})
            return d, False
        if isinstance(s, A.Return):
            t = self.value(ctx, s.value)
            if ctx.spec is None:
                self.error(ctx, s, "'return' outside a function")
                return d, False
            spec = ctx.spec
            if not is_poison(t):
                new = merge(spec.ret, t)
                if new is None:
                    self.error(ctx, s.value, f"'{spec.fdef.name}' returns {t} here but {spec.ret} elsewhere")
                elif new != spec.ret:
                    spec.ret = new
                    ctx.changed = True
            return d, True
        if isinstance(s, A.ModelDecl):
            self.model_decl(ctx, s)
            return d | {s.name}, False
        if isinstance(s, A.Train):
            self.train(ctx, s)
            return d, False
        if isinstance(s, A.RecordDecl):
            if id(s) not in self.top_defs:
                self.error(ctx, s, "records can only be declared at the top level")
            return d, False
        if isinstance(s, A.FieldAssign):
            self.field_assign(ctx, s)
            return d, False
        if isinstance(s, A.BlockStmt):
            return self.block(ctx, s.body, d)
        raise AssertionError(s)

    def condition(self, ctx: Ctx, e: A.AST, what: str) -> None:
        t = self.value(ctx, e)
        if not is_poison(t) and t != BOOL:
            self.error(ctx, e, f"'{what}' condition must be bool, found {t}")

    def index_assign(self, ctx: Ctx, s: A.IndexAssign) -> None:
        name = s.target.base.name
        value_t = self.value(ctx, s.value)
        sym = ctx.scope.lookup_local(name)
        g = self.globals.lookup_local(name) if ctx.spec is not None else None
        local_list = sym is not None and sym.kind != "function" and sym.type is not None and sym.type.kind == "list"
        global_list = sym is None and g is not None and g.type is not None and g.type.kind == "list"
        if local_list or global_list:                 # xs[i] = v changes the shared list, not the variable
            xs = self.expr(ctx, s.target.base)            # (expr records the type for the TAC generator)
            if is_poison(xs):
                return
            items = s.target.items
            if len(items) != 1 or isinstance(items[0], A.Slice):
                self.error(ctx, s.target, "a list takes one index (no slices)")
                return
            t = self.value(ctx, items[0])
            if not is_poison(t) and t != INT:
                self.error(ctx, items[0], f"index must be int, found {t}")
            if is_poison(value_t):
                return
            u = unify(xs.elem, value_t)
            if u is None:
                self.error(ctx, s.value, f"cannot put {value_t} into {xs}")
            elif u != xs.elem:
                self.refine(ctx, s.target.base, list_of(u))
            return
        if sym is None or sym.kind == "function":
            if ctx.spec is not None and g is not None:
                self.error(ctx, s, f"functions cannot change the global '{name}'")
            elif self.is_callable(ctx, name):
                self.error(ctx, s, f"cannot assign to '{name}': it is a function name")
            else:
                self.error(ctx, s, f"'{name}' is not defined")
            return
        if sym.type == STR:
            self.error(ctx, s, f"strings cannot be changed; build a new one (e.g. with substr and +)")
            return
        target_t = self.expr(ctx, s.target)
        if not is_poison(target_t) and not can_assign(target_t, value_t) and not compatible(target_t, value_t):
            if not (target_t == FLOAT and value_t == INT):
                self.error(ctx, s.value, f"cannot assign {value_t} to {s.target.base.name}[...] of type {target_t}")

    def model_decl(self, ctx: Ctx, s: A.ModelDecl) -> None:
        if ctx.spec is not None:
            self.error(ctx, s, "models can only be declared at the top level")
            return
        if self.is_callable(ctx, s.name):
            self.error(ctx, s, f"cannot assign to '{s.name}': it is a function name")
            return
        sym = ctx.scope.lookup_local(s.name)
        if ctx.report:
            if s.name in ctx.seen:
                self.error(ctx, s, f"model '{s.name}' is declared twice")
                return
            ctx.seen.append(s.name)
        if s.ctor not in MODEL_KINDS:
            self.error(ctx, s, f"unknown model type '{s.ctor}' (linear, logistic, softmax, knn, kmeans, naive_bayes, tree, network)")
            sym.type = sym.type or ERROR
            return
        if s.ctor == "network":
            n, layers, where, message = network_layers(s.args)
            if message:
                self.error(ctx, where or s, message)
                sym.type = sym.type or ERROR
                return
            self.set_type(ctx, sym, Type("model", (n, layers[-1][1]), rname="network"), s)
            return
        args = [literal_int(a) for a in s.args]
        ok = all(a is not None for a in args)
        need = {"linear": "linear(n) needs one positive int literal: the number of input features",
                "logistic": "logistic(n) needs one positive int literal: the number of input features",
                "softmax": "softmax(n, classes) needs two int literals: features >= 1 and classes >= 2",
                "knn": "knn(k) needs one positive int literal: the number of neighbours",
                "kmeans": "kmeans(k) needs one positive int literal: the number of clusters",
                "naive_bayes": "naive_bayes() takes no arguments",
                "tree": "tree(depth) needs one int literal from 1 to 12: the depth"}[s.ctor]
        if s.ctor == "softmax":
            ok = ok and len(args) == 2 and args[0] >= 1 and args[1] >= 2
        elif s.ctor == "naive_bayes":
            ok = len(args) == 0
        elif s.ctor == "tree":
            ok = ok and len(args) == 1 and 1 <= args[0] <= 12
        else:
            ok = ok and len(args) == 1 and args[0] >= 1
        if not ok:
            self.error(ctx, s, need)
            sym.type = sym.type or ERROR
            return
        if s.ctor == "linear":
            t = model(args[0])
        elif s.ctor == "logistic":
            t = Type("model", (args[0],), rname="logistic")
        elif s.ctor == "softmax":
            t = Type("model", (args[0], args[1]), rname="softmax")
        else:                                            # the number of features comes from the data
            t = Type("model", (ANY,), rname=s.ctor)
        self.set_type(ctx, sym, t, s)

    def train(self, ctx: Ctx, s: A.Train) -> None:
        if ctx.spec is not None:            # models live at top level, so this would change the caller's model
            self.error(ctx, s, "'train' is only allowed at the top level (functions cannot change models)")
            return
        m = self.read_name(ctx, A.Name(s.line, s.col, s.model))
        x = self.value(ctx, s.x)
        y = self.value(ctx, s.y) if s.y is not None else None
        options = [(s.epochs, "epochs", (INT,)), (s.alpha, "alpha", (INT, FLOAT)), (s.seed, "seed", (INT,)),
                   (s.batch, "batch", (INT,))]
        for e, what, ok in options:
            if e is not None:
                t = self.value(ctx, e)
                if not is_poison(t) and t not in ok:
                    self.error(ctx, e, f"'{what}' must be {' or '.join(map(str, ok))}, found {t}")
        if is_poison(m) or is_poison(x) or (y is not None and is_poison(y)):
            return
        if m.kind != "model":
            self.error(ctx, s, f"'{s.model}' is {m}, not a model")
            return
        kind = model_kind(m)
        allowed, required = MODEL_KINDS[kind]
        for e, what, _ in options:
            if e is not None and what not in allowed:
                self.error(ctx, e, f"a {kind} model does not use '{what}'")
        if s.optimizer is not None and "optimizer" not in allowed:
            self.error(ctx, s, f"a {kind} model does not use 'optimizer'")
        for what in required:
            if getattr(s, what) is None:
                self.error(ctx, s, f"training a {kind} model needs '{what}'")
        if kind == "kmeans" and s.y is not None:
            self.error(ctx, s.y, "kmeans learns from x alone: train it without y")
            return
        if kind != "kmeans" and s.y is None:
            self.error(ctx, s, f"train needs y for a {kind} model: train {s.model} on x, y ...")
            return
        n = m.dims[0]
        if x.kind != "matrix" or x.dims[1] not in (n, ANY) and n != ANY:
            if kind == "linear":
                self.error(ctx, s.x, f"train needs x: matrix[k,{n}] for {s.model} = linear({n}), found {x}")
            else:
                self.error(ctx, s.x, f"train needs x: {matrix(ANY, n)} for {s.model}, found {x}".replace("matrix[?,", "matrix[k,"))
        elif y is not None and not compatible(y, vector(x.dims[0])):
            self.error(ctx, s.y, f"train needs y: {vector(x.dims[0])} (one target per row of x), found {y}")

    # ---- expressions ----

    def value(self, ctx: Ctx, e: A.AST) -> Type:
        """Type of an expression that must produce a value."""
        t = self.expr(ctx, e)
        if t == NONE:
            return self.error(ctx, e, f"'{e.name}' does not return a value")
        return t

    def expr(self, ctx: Ctx, e: A.AST) -> Type:
        t = self.expr_type(ctx, e)
        if ctx.report:
            ctx.types[id(e)] = t
        return t

    def expr_type(self, ctx: Ctx, e: A.AST) -> Type:
        if isinstance(e, A.Num):
            return INT if isinstance(e.value, int) else FLOAT
        if isinstance(e, A.Bool):
            return BOOL
        if isinstance(e, A.Str):
            return STR
        if isinstance(e, A.Name):
            return self.read_name(ctx, e)
        if isinstance(e, A.Call):
            return self.call(ctx, e)
        if isinstance(e, A.Binary):
            return self.binary(ctx, e)
        if isinstance(e, A.Unary):
            t = self.value(ctx, e.operand)
            if is_poison(t):
                return t
            if e.op == "not":
                return BOOL if t == BOOL else self.error(ctx, e, f"'not' needs a bool, found {t}")
            if is_number(t) or is_array(t):
                return t
            return self.error(ctx, e, f"cannot negate {t}" if t != BOOL else "bool is not a number")
        if isinstance(e, A.Predict):
            m = self.read_name(ctx, A.Name(e.line, e.col, e.model))
            x = self.value(ctx, e.x)
            if is_poison(m) or is_poison(x):
                return ERROR
            if m.kind != "model":
                return self.error(ctx, e, f"'{e.model}' is {m}, not a model")
            n = m.dims[0]
            if compatible(x, vector(n)):
                return FLOAT
            if x.kind == "matrix" and (x.dims[1] in (n, ANY) or n == ANY):
                return vector(x.dims[0])
            if model_kind(m) == "linear":
                return self.error(ctx, e.x, f"predict with {e.model} = linear({n}) needs vector[{n}] or matrix[k,{n}], found {x}")
            return self.error(ctx, e.x, f"predict with {e.model} needs vector[{dim_str(n)}] or matrix[k,{dim_str(n)}], found {x}")
        if isinstance(e, A.Index):
            return self.index(ctx, e)
        if isinstance(e, A.Field):
            t = self.value(ctx, e.base)
            if is_poison(t):
                return t
            if e.name == "T" and t.kind == "matrix":
                return matrix(t.dims[1], t.dims[0])
            if e.name == "T" and t.kind == "vector":
                return self.error(ctx, e, f"cannot transpose {t}: vectors are 1-D")
            if t.kind == "model" and e.name in ("w", "b"):
                kind = model_kind(t)
                if kind in ("linear", "logistic"):
                    return vector(t.dims[0]) if e.name == "w" else FLOAT
                if kind == "softmax":
                    return matrix(t.dims[0], t.dims[1]) if e.name == "w" else vector(t.dims[1])
                return self.error(ctx, e, f"a {kind} model has no '.{e.name}' (only linear, logistic and softmax models)")
            if t.kind == "record":
                k = self.field_index(ctx, e, t, e.name)
                if k is None:
                    return ERROR
                ft = self.field_types[t.rname][k]
                return UNKNOWN if ft is None else ft
            return self.error(ctx, e, f"{t} has no field '.{e.name}'")
        if isinstance(e, A.VectorLit):
            return self.vector_lit(ctx, e)
        raise AssertionError(e)

    def read_name(self, ctx: Ctx, e: A.Name) -> Type:
        sym = ctx.scope.lookup_local(e.name)
        if sym is not None and sym.kind != "function":
            if ctx.report and e.name not in ctx.definite:
                return self.error(ctx, e, f"'{e.name}' may be used before it is assigned")
            return sym.type or UNKNOWN
        if self.is_callable(ctx, e.name):
            return self.error(ctx, e, f"'{e.name}' is a function; call it with ( )")
        if ctx.spec is not None and not ctx.spec.runtime:
            g = self.globals.lookup_local(e.name)
            if g is not None:
                ctx.spec.global_reads.add(e.name)
                return g.type or UNKNOWN
        return self.error(ctx, e, f"'{e.name}' is not defined")

    def call(self, ctx: Ctx, e: A.Call) -> Type:
        if e.name in BUILTINS:
            return self.builtin(ctx, e)
        in_runtime = ctx.spec is not None and ctx.spec.runtime
        if e.name.startswith("__") and not in_runtime:
            for a in e.args:
                self.expr(ctx, a)
            return self.error(ctx, e, "names starting with __ are reserved for the runtime")
        if e.name in INTRINSICS:
            return self.intrinsic(ctx, e)
        if e.name in self.records and not in_runtime:
            return self.construct(ctx, e)
        fdef = self.funcs_for(ctx).get(e.name)
        if fdef is None:
            for a in e.args:
                self.expr(ctx, a)
            sym = ctx.scope.lookup(e.name)
            if sym is not None:
                return self.error(ctx, e, f"'{e.name}' is not a function")
            return self.error(ctx, e, f"function '{e.name}' is not defined")
        argtypes = tuple(self.value(ctx, a) for a in e.args)
        if len(argtypes) != len(fdef.params):
            return self.error(ctx, e, f"'{e.name}' takes {len(fdef.params)} argument(s), got {len(argtypes)}")
        for t in argtypes:
            if is_poison(t):
                return t
        spec = self.specialize(ctx, fdef, argtypes, e)
        if spec is None:
            return ERROR
        for a, t, p in zip(e.args, argtypes, fdef.params):  # the callee filled a list[?] in: learn it here
            if has_unknown(t):
                sym = spec.scope.lookup_local(p)
                u = unify(t, sym.type) if sym is not None and sym.type is not None else None
                if u is not None and u != t:
                    self.refine(ctx, a, u)
        if ctx.report:
            ctx.callees[id(e)] = spec
        if ctx.spec is not None and spec is not ctx.spec:
            if spec.in_progress and spec.ret is None:
                ctx.spec.provisional = True           # mutual recursion: callee's type not known yet
            if spec.provisional and not spec.in_progress:
                ctx.spec.provisional = True
                del self.memo[(fdef.name, argtypes)]  # forget it, so the next pass rebuilds it
                self.spec_counts[fdef.name] -= 1
        if ctx.report and not spec.in_progress:
            spec.used = True
            for d in spec.errors:                     # repeats are removed by unique_sorted
                self.error(ctx, e, f"{spec.label}, {self.where(d.line)}: {d.message}")
            if ctx.spec is None:
                for g in sorted(spec.global_reads):
                    if g not in ctx.definite:
                        self.error(ctx, e, f"'{e.name}' reads the global '{g}', which may not be assigned before this call")
            else:
                ctx.spec.global_reads |= spec.global_reads
            if spec.errors:
                return ERROR
        if ctx.spec is not None and spec is not ctx.spec:
            ctx.spec.global_reads |= spec.global_reads
        return spec.ret or UNKNOWN

    def intrinsic(self, ctx: Ctx, e: A.Call) -> Type:
        params, result = INTRINSICS[e.name]
        if len(e.args) != len(params):
            return self.error(ctx, e, f"'{e.name}' takes {len(params)} argument(s), got {len(e.args)}")
        for a, want in zip(e.args, params):
            if want == STR:
                if not isinstance(a, A.Str):
                    self.error(ctx, a, f"'{e.name}' needs a string literal")
                continue
            t = self.value(ctx, a)
            if not is_poison(t) and t != want and not (want == FLOAT and t == INT):
                self.error(ctx, a, f"'{e.name}' needs {want}, found {t}")
        return result

    def builtin(self, ctx: Ctx, e: A.Call) -> Type:
        name = e.name
        if name == "print":
            for a in e.args:
                if not isinstance(a, A.Str):
                    t = self.value(ctx, a)
                    if self.holds_model(t, set()):
                        self.error(ctx, a, "cannot print a model; print its .w and .b")
            return NONE
        if name == "linear":
            return self.error(ctx, e, "'linear' can only be used in a model declaration")
        if name in LIST_BUILTINS:
            return self.list_builtin(ctx, e)
        if name in STRING_BUILTINS:
            return self.string_builtin(ctx, e)
        if name in DATA_BUILTINS:
            return self.data_builtin(ctx, e)
        want = 2 if name == "dot" else 1
        args = [self.value(ctx, a) for a in e.args]
        if len(args) != want:
            return self.error(ctx, e, f"'{name}' takes {want} argument(s), got {len(args)}")
        for t in args:
            if is_poison(t):
                return t
        t = args[0]
        if name == "dot":
            if t.kind == "vector" and compatible(t, args[1]):
                return FLOAT
            return self.error(ctx, e, f"dot needs two vectors of the same size, found {t} and {args[1]}")
        if name == "normalize" or name == "minmax":
            return t if t.kind == "vector" else self.error(ctx, e, f"{name} needs a vector, found {t}")
        if t.kind == "vector":                                       # sum, mean, std
            return FLOAT
        if t.kind == "matrix":
            return vector(t.dims[1])
        return self.error(ctx, e, f"'{name}' needs a vector or matrix, found {t}")

    def data_builtin(self, ctx: Ctx, e: A.Call) -> Type:
        """read_csv, rows, cols, exp log tanh abs sqrt, argmax, shuffle, accuracy, mse (Phase 9b)."""
        name = e.name
        want = 2 if name in ("shuffle", "accuracy", "mse") else 1
        args = [self.value(ctx, a) for a in e.args]
        if len(args) != want:
            return self.error(ctx, e, f"'{name}' takes {want} argument(s), got {len(args)}")
        for t in args:
            if is_poison(t):
                return t
        t = args[0]
        if name == "read_csv":
            return matrix(ANY, ANY) if t == STR else self.error(ctx, e.args[0], f"'read_csv' needs a str, found {t}")
        if name in ("rows", "cols"):
            return INT if t.kind == "matrix" else self.error(ctx, e.args[0], f"'{name}' needs a matrix, found {t}")
        if name in MATH_FUNCS:
            if is_number(t):
                return FLOAT
            if is_array(t):
                return t                                   # element by element
            return self.error(ctx, e.args[0], f"'{name}' needs a number, vector or matrix, found {t}")
        if name == "argmax":
            if t.kind == "vector":
                return INT
            if t.kind == "matrix":
                return vector(t.dims[0])                   # the column of the largest value in each row
            return self.error(ctx, e.args[0], f"'argmax' needs a vector or matrix, found {t}")
        if name == "shuffle":
            if not is_array(t):
                return self.error(ctx, e.args[0], f"'shuffle' needs a vector or matrix, found {t}")
            if args[1] != INT:
                return self.error(ctx, e.args[1], f"'shuffle' needs an int seed, found {args[1]}")
            return t
        if not (t.kind == "vector" and compatible(t, args[1])):       # accuracy, mse
            return self.error(ctx, e, f"'{name}' needs two vectors of the same size, found {t} and {args[1]}")
        return FLOAT

    def refine(self, ctx: Ctx, node: A.AST, t: Type) -> None:
        """A list[?] has learned its element type (from append, xs[i] = v or a call): tell the
        variable that holds it. `grid[1]` learning list[str] means grid is list[list[str]]."""
        if isinstance(node, A.Name):
            sym = ctx.scope.lookup_local(node.name)
            if sym is not None and sym.kind in ("variable", "parameter"):
                self.set_type(ctx, sym, t, node)
        elif isinstance(node, A.Index) and len(node.items) == 1:
            self.refine(ctx, node.base, list_of(t))
        elif isinstance(node, A.Field):                # append(n.kids, x): the field learns list[T]
            base = self.expr(ctx, node.base)
            if base.kind == "record":
                k = self.field_index(ctx, node, base, node.name)
                if k is not None:
                    self.set_field(ctx, base.rname, k, t, node)

    def holds_model(self, t: Type | None, seen: set[str]) -> bool:
        """Is there a model anywhere inside t (through list elements and record fields)?"""
        if t is None:
            return False
        if t.kind == "model":
            return True
        if t.kind == "list":
            return self.holds_model(t.elem, seen)
        if t.kind == "record" and t.rname not in seen:
            seen.add(t.rname)
            return any(self.holds_model(ft, seen) for ft in self.field_types[t.rname])
        return False

    def field_index(self, ctx: Ctx, node: A.AST, t: Type, name: str) -> int | None:
        fields = self.records[t.rname].fields
        if name not in fields:
            self.error(ctx, node, f"record {t.rname} has no field '{name}' (fields: {', '.join(fields)})")
            return None
        return fields.index(name)

    def set_field(self, ctx: Ctx, rname: str, k: int, t: Type, node: A.AST) -> None:
        """A value of type t is stored in field k: merge it into the field's type (look-ahead)."""
        old = self.field_types[rname][k]
        new = merge(old, t)
        if new is None:
            field = self.records[rname].fields[k]
            self.error(ctx, node, f"field '{field}' of {rname} holds {old}; cannot store {t}")
        elif new != old:
            self.field_types[rname][k] = new
            self.fields_changed = True
            ctx.changed = True

    def construct(self, ctx: Ctx, e: A.Call) -> Type:
        """Name(e1, e2, ...) builds a record."""
        decl = self.records[e.name]
        args = [self.value(ctx, a) for a in e.args]
        if len(args) != len(decl.fields):
            return self.error(ctx, e, f"record {e.name} has {len(decl.fields)} field(s) "
                                      f"({', '.join(decl.fields)}), got {len(args)} value(s)")
        for k, (a, t) in enumerate(zip(e.args, args)):
            if not is_poison(t):
                self.set_field(ctx, e.name, k, t, a)
        return record_type(e.name)

    def field_assign(self, ctx: Ctx, s: A.FieldAssign) -> None:
        """r.f = v changes the shared record (allowed in functions, like list changes)."""
        value_t = self.value(ctx, s.value)
        base = self.expr(ctx, s.target)
        if is_poison(base) or is_poison(value_t):
            return
        if base.kind != "record":
            self.error(ctx, s, f"'{s.target.name}' is {base}, not a record")
            return
        k = self.field_index(ctx, s, base, s.field)
        if k is not None:
            self.set_field(ctx, base.rname, k, value_t, s.value)

    def element(self, ctx: Ctx, node: A.AST, xs: Type) -> Type:
        if xs.elem == UNKNOWN:
            self.error(ctx, node, f"the element type of this list is not known (nothing is ever added to it)")
            return UNKNOWN
        return xs.elem

    def list_builtin(self, ctx: Ctx, e: A.Call) -> Type:
        """list(), append(xs, x), pop(xs), len(s or xs)  (SPEC §7a)."""
        name = e.name
        if name == "list":
            if e.args:
                return self.error(ctx, e, "list() takes no arguments; append to it")
            return list_of(UNKNOWN)
        args = [self.value(ctx, a) for a in e.args]
        want = 2 if name == "append" else 1
        if len(args) != want:
            return self.error(ctx, e, f"'{name}' takes {want} argument(s), got {len(args)}")
        for t in args:
            if is_poison(t):
                return t
        xs = args[0]
        if name == "len":
            if xs == STR or xs.kind == "list" or xs.kind == "vector":
                return INT
            return self.error(ctx, e.args[0], f"'len' needs str, list or vector, found {xs}")
        if xs.kind != "list":
            return self.error(ctx, e.args[0], f"'{name}' needs a list, found {xs}")
        if name == "pop":
            return self.element(ctx, e, xs)
        u = unify(xs.elem, args[1])
        if u is None:
            return self.error(ctx, e.args[1], f"cannot append {args[1]} to {xs}")
        if u != xs.elem:
            self.refine(ctx, e.args[0], list_of(u))
        return NONE

    def string_builtin(self, ctx: Ctx, e: A.Call) -> Type:
        """len(s), substr(s, a, b), chr(n), str(x)  (SPEC §7a)."""
        name = e.name
        params, result = STRING_BUILTINS[name]
        args = [self.value(ctx, a) for a in e.args]
        if len(args) != len(params):
            return self.error(ctx, e, f"'{name}' takes {len(params)} argument(s), got {len(args)}")
        for a, t, want in zip(e.args, args, params):
            if is_poison(t):
                return t
            if t not in want:
                return self.error(ctx, a, f"'{name}' needs {' or '.join(map(str, want))}, found {t}")
        return result

    def binary(self, ctx: Ctx, e: A.Binary) -> Type:
        op = e.op
        left = self.value(ctx, e.left)
        right = self.value(ctx, e.right)
        if is_poison(left) or is_poison(right):
            return ERROR if ERROR in (left, right) else UNKNOWN
        pair = f"{left} {op} {right}"
        if op in ("and", "or"):
            if left == BOOL and right == BOOL:
                return BOOL
            return self.error(ctx, e, f"'{op}' needs bool operands, found {pair}")
        if op in ("==", "!="):
            if ((is_number(left) and is_number(right)) or (left == BOOL and right == BOOL) or (left == STR == right)
                    or (left.kind == "list" and unify(left, right) is not None)     # lists, records:
                    or (left.kind == "record" and left == right)):                  # the same object?
                return BOOL
            return self.error(ctx, e, f"cannot compare {pair}")
        if op in ("<", ">", "<=", ">="):
            if (is_number(left) and is_number(right)) or left == STR == right:
                return BOOL
            if BOOL in (left, right):
                return self.error(ctx, e, "bool is not a number")
            return self.error(ctx, e, f"cannot compare {pair}")
        if STR in (left, right):
            if op == "+" and left == STR == right:
                return STR
            if op == "+":
                return self.error(ctx, e, f"cannot add {pair} (use str(x) to turn a number into a string)")
            return self.error(ctx, e, f"cannot use '{op}' on str")
        if BOOL in (left, right):
            return self.error(ctx, e, "bool is not a number")
        if left.kind == "model" or right.kind == "model":
            return self.error(ctx, e, f"cannot use '{op}' on a model")
        if op in ("//", "%"):
            if left == INT and right == INT:
                return INT
            return self.error(ctx, e, f"'{op}' needs int operands, found {pair}")
        if op == "@":
            return self.matmul(ctx, e, left, right)
        if is_number(left) and is_number(right):
            return FLOAT if op == "/" or FLOAT in (left, right) else INT
        if is_number(left):
            return right                                 # scalar broadcast
        if is_number(right):
            return left
        if left == right:
            return left
        if compatible(left, right):                      # a size is `?`: checked at run time
            return meet(left, right)
        return self.error(ctx, e, f"cannot {VERBS[op]} {pair} (shapes differ)")

    def matmul(self, ctx: Ctx, e: A.Binary, a: Type, b: Type) -> Type:
        if not is_array(a) or not is_array(b):
            return self.error(ctx, e, f"'@' needs vectors or matrices, found {a} @ {b}")
        k1 = a.dims[-1]
        k2 = b.dims[0]
        if k1 != k2 and ANY not in (k1, k2):              # `?`: checked at run time
            return self.error(ctx, e, f"cannot multiply {a} @ {b} ({k1} != {k2})")
        if a.kind == "matrix" and b.kind == "matrix":
            return matrix(a.dims[0], b.dims[1])
        if a.kind == "matrix":
            return vector(a.dims[0])
        if b.kind == "matrix":
            return vector(b.dims[1])
        return FLOAT

    def index(self, ctx: Ctx, e: A.Index) -> Type:
        base = self.value(ctx, e.base)
        if base.kind == "list":                   # xs[i] -> an element
            if len(e.items) != 1 or isinstance(e.items[0], A.Slice):
                return self.error(ctx, e, "a list takes one index (no slices)")
            t = self.value(ctx, e.items[0])
            if not is_poison(t) and t != INT:
                return self.error(ctx, e.items[0], f"index must be int, found {t}")
            return self.element(ctx, e, base)
        if base == STR:                           # s[i] -> the byte as an int
            if len(e.items) != 1:
                return self.error(ctx, e, "a string takes one index")
            item = e.items[0]
            if isinstance(item, A.Slice):
                return self.error(ctx, item, "slices do not work on strings; use substr(s, a, b)")
            t = self.value(ctx, item)
            if not is_poison(t) and t != INT:
                return self.error(ctx, item, f"index must be int, found {t}")
            return INT
        lengths: list[int | None] = []            # None = a plain index (removes that dimension)
        bad = False
        for i, item in enumerate(e.items):
            size = base.dims[i] if is_array(base) and i < len(base.dims) else None
            if isinstance(item, A.Slice):
                n = self.slice_len(ctx, item, size)
                bad = bad or n is None
                lengths.append(n)
            else:
                t = self.value(ctx, item)
                if not is_poison(t) and t != INT:
                    self.error(ctx, item, f"index must be int, found {t}")
                    bad = True
                k = literal_int(item)
                if k is not None and size is not None and size != ANY and not -size <= k < size:
                    self.error(ctx, item, f"index {k} is out of range for {base} (size {size})")
                    bad = True
                lengths.append(None)
        if is_poison(base):
            return base
        if not is_array(base):
            return self.error(ctx, e, f"cannot index {base}")
        if len(e.items) > len(base.dims):
            return self.error(ctx, e, f"{base} takes one index, not two")
        if bad:
            return ERROR
        dims = list(base.dims)
        out: list[int] = []
        for i in range(len(dims)):
            if i >= len(lengths):
                out.append(dims[i])               # m[i] keeps the columns
            elif lengths[i] is not None:
                out.append(lengths[i])
        if not out:
            return FLOAT
        return vector(out[0]) if len(out) == 1 else matrix(out[0], out[1])

    def slice_len(self, ctx: Ctx, s: A.Slice, size: int | None) -> int | None:
        bounds: list[int | None] = []
        for part in (s.start, s.stop, s.step):
            if part is None:
                bounds.append(None)
                continue
            k = literal_int(part)
            if k is None:
                self.expr(ctx, part)
                self.error(ctx, part, "slice bounds and steps must be int literals")
                return None
            bounds.append(k)
        if bounds[2] == 0:
            self.error(ctx, s.step, "slice step cannot be 0")
            return None
        if size is None:
            return 0                                 # base is not an array; reported by the caller
        if size == ANY:                              # size known only at run time (SPEC §7b)
            start, stop, step = bounds
            if (start or 0) < 0 or (stop is not None and stop < 0) or (step or 1) < 0 or (stop is None and (step or 1) != 1):
                self.error(ctx, s, "a slice of a `?` size needs bounds >= 0 and a step >= 1 (step 1 without an end)")
                return None
            if stop is None:
                return ANY                           # start.. : the rest, whatever its length
            return len(range(start or 0, stop, step or 1))   # checked at run time: stop <= size
        n = slice_length(size, bounds[0], bounds[1], bounds[2])
        return n

    def vector_lit(self, ctx: Ctx, e: A.VectorLit) -> Type:
        if not e.elements:
            return self.error(ctx, e, "empty vector literal []")
        ts = [self.value(ctx, x) for x in e.elements]
        for t in ts:
            if is_poison(t):
                return t
        if all(is_number(t) for t in ts):
            return vector(len(ts))
        if all(t.kind == "vector" for t in ts):
            if any(t.dims[0] == ANY for t in ts):
                return self.error(ctx, e, "the rows of a matrix literal need known sizes (not `?`)")
            n = ts[0].dims[0]
            for i, t in enumerate(ts):
                if t.dims[0] != n:
                    return self.error(ctx, e.elements[i],
                                      f"ragged matrix: row {i + 1} has {t.dims[0]} elements, expected {n}")
            return matrix(len(ts), n)
        if not any(is_number(t) for t in ts):          # a list literal (SPEC §7a): ["a", "b"]
            elem = ts[0]
            for x, t in zip(e.elements, ts):
                u = unify(elem, t)
                if u is None:
                    return self.error(ctx, x, f"list elements must all have one type: {elem} and {t}")
                elem = u
            return list_of(elem)
        return self.error(ctx, e, "cannot mix numbers and other values in one literal")


    def current(self, spec: Spec) -> Spec:
        """The live copy for spec's key. A call site records the copy it saw; with mutual recursion
        that copy may later be found provisional (built from a not-yet-known return type) and
        rebuilt, so the TAC generator must use the rebuilt one, never the stale one."""
        return self.memo.get((spec.fdef.name, spec.argtypes), spec)

    def runtime_spec(self, name: str, argtypes: tuple[Type, ...]) -> Spec:
        """The checked copy of a runtime.aql function for these argument types (used by the TAC
        generator). An error here is a bug in runtime.aql, not in the user's program."""
        ctx = Ctx(self.globals, None, True, [])
        spec = self.specialize(ctx, self.rt_funcs[name], argtypes, A.Call(0, 0, name, []))
        problems = (spec.errors if spec else []) + ctx.errors
        if spec is None or problems:
            raise AssertionError(f"runtime.aql {name}{argtypes}: " + "; ".join(
                f"line {d.line}: {d.message}" for d in problems))
        spec.used = True
        return spec


def unique_sorted(ds: list[Diagnostic]) -> list[Diagnostic]:
    seen: set[tuple[int, int, str]] = set()
    out: list[Diagnostic] = []
    for d in sorted(ds, key=lambda d: (d.line, d.col)):
        key = (d.line, d.col, d.message)
        if key not in seen:
            seen.add(key)
            out.append(d)
    return out


def check(program: A.Program) -> Result:
    return Analyzer(program).run()
