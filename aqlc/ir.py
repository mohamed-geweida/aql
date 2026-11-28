"""Three-address code (quadruples) and basic blocks (Phase 3a).

Each instruction is a quadruple (op, arg1, arg2, result), e.g. ("f*", "rate", "t1", "t2") printed as
`t2 = rate * t1`. Operands are variable names, temporaries (t1, t2, ...), constants (Python int
or float; true/false are 1/0), and in functions `@name` for a global the function reads.

Ops:  =  (copy)
      i+ i- i* i// i%  f+ f- f* f/        (typed arithmetic: i = int, f = float)
      i< i<= i> i>= i== i!=  f< ... f!=    (comparisons give 1 or 0)
      ineg fneg not itof ftoi sqrt         (unary)
      alloc load loadi store storei putc exit   (memory/output intrinsics)
      label goto iffalse param call return
Vector/matrix operations are single `call`s of runtime routines (`__matmul`, `__ew`, ...).
Each specialized function becomes one TAC function; the top-level program is `main`.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import cache

from . import ast_nodes as A
from .lexer import lex
from .ll1_parser import parse
from .semantic import DATA_BUILTINS, MATH_FUNCS, Analyzer, Spec, literal_int, model_kind, network_layers
from .symtab import Scope
from .types import ANY, BOOL, FLOAT, INT, NONE, STR, UNKNOWN, Type, has_any_size, is_array

RUNTIME_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runtime", "runtime.aql")
EW_OPS = {"+": 0, "-": 1, "*": 2, "/": 3}
REDUCE_KIND = {"sum": 0, "mean": 1, "std": 2}
PRINTERS = {"int": "__print_int", "float": "__print_float", "bool": "__print_bool",
            "vector": "__print_vector", "matrix": "__print_matrix", "str": "__print_str"}
STR_OF = {"int": "__str_int", "float": "__str_float", "bool": "__str_bool"}
INTRINSIC_OPS = {"__alloc": "alloc", "__load": "load", "__loadi": "loadi", "__store": "store",
                 "__storei": "storei", "__putc": "putc", "__exit": "exit", "__float": "itof",
                 "__trunc": "ftoi", "__sqrt": "sqrt", "__readf": "readf", "__writef": "writef",
                 "__cmdline": "cmdline", "__loadb": "loadb", "__storeb": "storeb"}
BIT_OPS = {"shl": "ishl", "shr": "ishr", "band": "iand", "bor": "ior", "bxor": "ixor"}


@dataclass
class Instr:
    op: str
    a1: object = None
    a2: object = None
    res: object = None

    def __str__(self) -> str:
        a1, a2, r, op = show(self.a1), show(self.a2), self.res, self.op
        if op == "=":
            return f"{r} = {a1}"
        if op[0] in "if" and op[1:] in ("+", "-", "*", "/", "//", "%", "<", "<=", ">", ">=", "==", "!="):
            return f"{r} = {a1} {op[1:]} {a2}"
        if op == "itof":
            return f"{r} = inttofloat({a1})"
        if op in ("ineg", "fneg"):
            return f"{r} = -{a1}"
        if op == "not":
            return f"{r} = not {a1}"
        if op in ("ishl", "ishr", "iand", "ior", "ixor"):
            return f"{r} = {op[1:]}({a1}, {a2})"
        if op == "cmdline":
            return f"{r} = cmdline()"
        if op == "writef":
            return f"{r} = writef({a1}, {a2})"
        if op in ("ftoi", "sqrt", "alloc", "load", "loadi", "loadb", "readf"):
            return f"{r} = {op}({a1})"
        if op in ("store", "storei", "storeb"):
            return f"{op}({a1}, {a2})"
        if op in ("putc", "exit"):
            return f"{op}({a1})"
        if op == "label":
            return f"{r}:"
        if op == "goto":
            return f"goto {r}"
        if op == "iffalse":
            return f"if_false {a1} goto {r}"
        if op == "param":
            return f"param {a1}"
        if op == "call":
            return f"{r} = call {self.a1}, {a2}" if r is not None else f"call {self.a1}, {a2}"
        if op == "return":
            return "return" if self.a1 is None else f"return {a1}"
        raise AssertionError(op)


def show(x: object) -> str:
    return repr(x) if isinstance(x, float) else str(x)


@dataclass
class TacFunction:
    name: str
    params: list[str]
    code: list[Instr] = field(default_factory=list)
    temps: set[str] = field(default_factory=set)
    runtime: bool = False
    param_kinds: list[str] = field(default_factory=list)   # "i" or "f" per parameter (register choice)
    ret_kind: str | None = None                             # "i", "f" or None (no value)


@dataclass
class TacProgram:
    functions: dict[str, TacFunction]      # "main" first


# ---------- the runtime, compiled by the same front end ----------

@cache
def load_runtime() -> A.Program:
    with open(RUNTIME_PATH, encoding="utf-8") as fh:
        source = fh.read()
    tokens, errors = lex(source)
    tree, syntax = parse(tokens)
    assert not errors and not syntax, f"runtime.aql: {errors + syntax}"
    program, errors = A.build_ast(tree)
    assert not errors, errors
    return program


# ---------- generation ----------

class FuncGen:
    """Generates the TAC of one function (or of main)."""

    def __init__(self, gen: TacGen, fn: TacFunction, types: dict[int, Type], callees: dict[int, Spec],
                 scope: Scope, is_main: bool) -> None:
        self.gen = gen
        self.fn = fn
        self.types = types
        self.callees = callees
        self.scope = scope
        self.is_main = is_main
        self.var_names = {s.name for s in scope.table.symbols()}
        self.n_temps = 0
        self.n_labels = 0

    def L(self, line: int) -> int:
        """The real line number for runtime error messages (imports use virtual line numbers)."""
        return self.gen.line_map(line)

    def emit(self, op: str, a1: object = None, a2: object = None, res: object = None) -> None:
        self.fn.code.append(Instr(op, a1, a2, res))

    def temp(self) -> str:
        while True:
            self.n_temps += 1
            name = f"t{self.n_temps}"
            if name not in self.var_names:
                self.fn.temps.add(name)
                return name

    def label(self) -> str:
        self.n_labels += 1
        return f"L{self.n_labels}"

    def op3(self, op: str, a: object, b: object) -> str:
        t = self.temp()
        self.emit(op, a, b, t)
        return t

    def to_float(self, x: object, t: Type) -> object:
        if t == INT:
            r = self.temp()
            self.emit("itof", x, None, r)
            return r
        return x

    def rt(self, name: str, *args: tuple[object, Type]) -> str | None:
        """Call a runtime.aql routine."""
        spec = self.gen.an.runtime_spec(name, tuple(t for _, t in args))
        return self.call_spec(spec, [a for a, _ in args])

    def call_spec(self, spec: Spec, args: list[object]) -> str | None:
        for a in args:
            self.emit("param", a)
        r = self.temp() if spec.ret != NONE else None
        self.emit("call", self.gen.name_of(spec), len(args), r)
        return r

    def var(self, name: str) -> str:
        if self.is_main or self.scope.lookup_local(name) is not None:
            return name
        return "@" + name                                 # a global read inside a function

    def var_type(self, name: str) -> Type:
        return self.scope.lookup_local(name).type

    # ---- statements ----

    def stmts(self, body: list[A.AST]) -> None:
        for s in body:
            self.stmt(s)

    def stmt(self, s: A.AST) -> None:
        if isinstance(s, A.Assign):
            v = self.copied(s.value)
            if self.var_type(s.target) == FLOAT:
                v = self.to_float(v, self.ty(s.value))
            self.emit("=", v, None, s.target)
        elif isinstance(s, A.IndexAssign):
            self.index_assign(s)
        elif isinstance(s, A.ExprStmt):
            self.expr(s.call)
        elif isinstance(s, A.FuncDef):
            pass
        elif isinstance(s, A.If):
            c = self.expr(s.cond)
            else_l = self.label()
            self.emit("iffalse", c, None, else_l)
            self.stmts(s.then)
            if s.orelse is None:
                self.emit("label", res=else_l)
            else:
                end = self.label()
                self.emit("goto", res=end)
                self.emit("label", res=else_l)
                self.stmts(s.orelse)
                self.emit("label", res=end)
        elif isinstance(s, A.While):
            top, end = self.label(), self.label()
            self.emit("label", res=top)
            c = self.expr(s.cond)
            self.emit("iffalse", c, None, end)
            self.stmts(s.body)
            self.emit("goto", res=top)
            self.emit("label", res=end)
        elif isinstance(s, A.For):
            self.emit("=", self.expr(s.start), None, s.var)
            stop = self.temp()
            self.emit("=", self.expr(s.stop), None, stop)
            top, end = self.label(), self.label()
            self.emit("label", res=top)
            c = self.op3("i<", s.var, stop)
            self.emit("iffalse", c, None, end)
            self.stmts(s.body)
            self.emit("i+", s.var, 1, s.var)
            self.emit("goto", res=top)
            self.emit("label", res=end)
        elif isinstance(s, A.Return):
            v = self.copied(s.value)
            if self.gen.current.ret == FLOAT:
                v = self.to_float(v, self.ty(s.value))
            self.emit("return", v)
        elif isinstance(s, A.ModelDecl) and s.ctor == "network":
            n, layers, _, _ = network_layers(s.args)
            m = self.rt("__net_new", (n, INT), (len(layers), INT))
            for j, (kind, units, size, h, w, c, act) in enumerate(layers):
                if kind == 0:
                    self.rt("__net_dense", (m, INT), (j, INT), (units, INT), (act, INT))
                elif kind == 1:
                    self.rt("__net_conv", (m, INT), (j, INT), (h, INT), (w, INT), (c, INT), (units, INT), (size, INT), (act, INT))
                else:
                    self.rt("__net_pool", (m, INT), (j, INT), (h, INT), (w, INT), (c, INT), (size, INT))
            self.emit("=", m, None, s.name)
        elif isinstance(s, A.ModelDecl):
            args = [(literal_int(a), INT) for a in s.args]
            routine = {"linear": "__linear", "logistic": "__linear", "softmax": "__softmax_new", "knn": "__knn_new",
                       "kmeans": "__kmeans_new", "naive_bayes": "__nb_new", "tree": "__tree_new"}[s.ctor]
            self.emit("=", self.rt(routine, *args), None, s.name)
        elif isinstance(s, A.Train):
            kind = model_kind(self.var_type(s.model))
            seed = self.expr(s.seed) if s.seed is not None else 42
            alpha = self.to_float(self.expr(s.alpha), self.ty(s.alpha)) if s.alpha is not None else None
            m, x = self.var(s.model), self.expr(s.x)
            y = self.expr(s.y) if s.y is not None else None
            line = self.L(s.line)
            if kind == "network":
                if has_any_size(self.ty(s.x)) or has_any_size(self.ty(s.y)):
                    self.rt("__check_train", (m, INT), (x, INT), (y, INT), (line, INT))
                batch = self.expr(s.batch) if s.batch is not None else 32
                self.rt("__train_network", (m, INT), (x, INT), (y, INT), (self.expr(s.epochs), INT), (alpha, FLOAT),
                        (seed, INT), (batch, INT), (1 if s.optimizer == "adam" else 0, INT), (line, INT))
            elif kind in ("linear", "logistic", "softmax"):
                if has_any_size(self.ty(s.x)) or has_any_size(self.ty(s.y)):
                    self.rt("__check_train", (m, INT), (x, INT), (y, INT), (line, INT))
                routine = {"linear": "__train", "logistic": "__train_logistic", "softmax": "__train_softmax"}[kind]
                more = [(line, INT)] if kind == "softmax" else []           # softmax checks its labels
                self.rt(routine, (m, INT), (x, INT), (y, INT), (self.expr(s.epochs), INT), (alpha, FLOAT), (seed, INT), *more)
            elif kind == "kmeans":
                epochs = self.expr(s.epochs) if s.epochs is not None else 100
                self.rt("__train_kmeans", (m, INT), (x, INT), (epochs, INT), (seed, INT), (line, INT))
            else:                                          # knn, naive_bayes, tree: rows of x = labels in y
                self.rt("__check_rows", (x, INT), (y, INT), (line, INT))
                routine = {"knn": "__train_knn", "naive_bayes": "__train_nb", "tree": "__train_tree"}[kind]
                self.rt(routine, (m, INT), (x, INT), (y, INT), (line, INT))
        elif isinstance(s, A.RecordDecl):
            pass
        elif isinstance(s, A.FieldAssign):                 # r.f = v
            r = self.expr(s.target)
            rname = self.ty(s.target).rname
            k = self.gen.an.records[rname].fields.index(s.field)
            self.store_field(r, k, self.gen.an.field_types[rname][k], self.copied(s.value), self.ty(s.value))
        elif isinstance(s, A.BlockStmt):
            self.stmts(s.body)
        else:
            raise AssertionError(s)

    def index_assign(self, s: A.IndexAssign) -> None:
        target = s.target
        base_t = self.ty(target.base)
        base = self.var(target.base.name)
        line = self.L(s.line)
        if base_t.kind == "list":                          # xs[i] = v
            i = self.expr(target.items[0])
            x = self.copied(s.value)
            if base_t.elem == FLOAT:
                self.rt("__list_setf", (base, INT), (i, INT), (x, FLOAT), (line, INT))
            else:
                self.rt("__list_set", (base, INT), (i, INT), (x, INT), (line, INT))
            return
        if self.is_element(target, base_t):
            x = self.to_float(self.expr(s.value), self.ty(s.value))
            idx = [self.expr(i) for i in target.items]
            if base_t.kind == "vector":
                self.rt("__set1", (base, INT), (idx[0], INT), (x, FLOAT), (line, INT))
            else:
                self.rt("__set2", (base, INT), (idx[0], INT), (idx[1], INT), (x, FLOAT), (line, INT))
            return
        src = self.expr(s.value)
        parts = self.block_parts(target, base, base_t, line)
        if has_any_size(base_t) or has_any_size(self.ty(s.value)):   # as many values as places
            self.rt("__check_count", (src, INT), (self.op3("i*", parts[2], parts[5]), INT), (line, INT))
        self.rt("__scatter", (base, INT), *[(p, INT) for p in parts], (src, INT))

    # ---- expressions ----

    def ty(self, e: A.AST) -> Type:
        return self.types[id(e)]

    def copied(self, e: A.AST) -> object:
        """Value of e; arrays read straight from a variable or a model are copied (copy semantics)."""
        v = self.expr(e)
        if not is_array(self.ty(e)):
            return v
        from_list = isinstance(e, A.Index) and self.ty(e.base).kind == "list"     # a vector kept in a list
        if (isinstance(e, A.Name) or from_list
                or (isinstance(e, A.Field) and e.name != "T")):
            return self.rt("__copy", (v, INT))
        return v

    def expr(self, e: A.AST) -> object:
        if isinstance(e, A.Num):
            return e.value
        if isinstance(e, A.Bool):
            return 1 if e.value else 0
        if isinstance(e, A.Str):                           # a new string: length, then 8 bytes per cell
            data = e.value.encode("utf-8")
            s = self.rt("__str_new", (len(data), INT))
            for w in range(0, len(data), 8):              # each cell as one 64-bit number (little-endian)
                cell = int.from_bytes(data[w:w + 8].ljust(8, b"\0"), "little", signed=True)
                self.emit("storei", self.op3("i+", s, 1 + w // 8), cell)
            return s
        if isinstance(e, A.Name):
            return self.var(e.name)
        if isinstance(e, A.Call):
            return self.call(e)
        if self.elementwise(e) and self.fusible(e):
            return self.fused(e)
        if isinstance(e, A.Binary):
            return self.binary(e)
        if isinstance(e, A.Unary):
            x = self.expr(e.operand)
            t = self.ty(e.operand)
            if e.op == "not":
                return self.op3("not", x, None)
            if is_array(t):
                return self.rt("__ews", (x, INT), (-1.0, FLOAT), (EW_OPS["*"], INT), (0, INT))
            return self.op3("ineg" if t == INT else "fneg", x, None)
        if isinstance(e, A.Predict):
            x = self.expr(e.x)
            m = self.var(e.model)
            vec = 1 if self.ty(e.x).kind == "vector" else 0
            kind = model_kind(self.var_type(e.model))
            if has_any_size(self.ty(e.x)) or self.var_type(e.model).dims[0] == ANY:
                self.rt("__check_predict", (m, INT), (x, INT), (vec, INT), (self.L(e.line), INT))
            if kind != "linear":                           # one routine per kind: rows in, labels out
                short = "nb" if kind == "naive_bayes" else kind
                q = self.rt("__predict_" + short, (m, INT), (x, INT))   # (a vector is a 1-row matrix)
                return self.op3("load", self.op3("i+", q, 2), None) if vec else q
            if self.ty(e.x).kind == "vector":
                return self.rt("__predict1", (m, INT), (x, INT))
            return self.rt("__predictm", (m, INT), (x, INT))
        if isinstance(e, A.Index):
            return self.index(e)
        if isinstance(e, A.Field):
            base = self.expr(e.base)
            base_t = self.ty(e.base)
            if base_t.kind == "record":                    # field k lives at r + k
                k = self.gen.an.records[base_t.rname].fields.index(e.name)
                is_float = self.gen.an.field_types[base_t.rname][k] == FLOAT
                return self.op3("load" if is_float else "loadi", self.op3("i+", base, k), None)
            if e.name == "T":
                return self.rt("__transpose", (base, INT))
            addr = self.op3("i+", base, 1 if e.name == "w" else 2)
            whole = e.name == "w" or model_kind(base_t) == "softmax"      # softmax's .b is a vector too
            return self.op3("loadi" if whole else "load", addr, None)
        if isinstance(e, A.VectorLit):
            return self.vector_lit(e)
        raise AssertionError(e)

    def binary(self, e: A.Binary) -> object:
        op = e.op
        if op in ("and", "or"):
            r = self.temp()
            self.emit("=", self.expr(e.left), None, r)
            skip = self.label()
            if op == "and":
                self.emit("iffalse", r, None, skip)
                self.emit("=", self.expr(e.right), None, r)
                self.emit("label", res=skip)
            else:
                do_right, end = self.label(), skip
                self.emit("iffalse", r, None, do_right)
                self.emit("goto", res=end)
                self.emit("label", res=do_right)
                self.emit("=", self.expr(e.right), None, r)
                self.emit("label", res=end)
            return r
        lt, rt_ = self.ty(e.left), self.ty(e.right)
        a = self.expr(e.left)
        b = self.expr(e.right)
        if lt.kind in ("list", "record"):                  # == / != : the same object?
            return self.op3("i" + op, a, b)
        if lt == STR:
            if op == "+":
                return self.rt("__str_cat", (a, INT), (b, INT))
            order = self.rt("__str_cmp", (a, INT), (b, INT))  # -1, 0 or 1
            return self.op3("i" + op, order, 0)
        if op == "@":
            if has_any_size(lt) or has_any_size(rt_):           # inner sizes checked at run time
                self.rt("__check_mm", (a, INT), (1 if lt.kind == "vector" else 0, INT), (b, INT),
                        (1 if rt_.kind == "vector" else 0, INT), (self.L(e.line), INT))
            if lt.kind == "vector" and rt_.kind == "vector":
                return self.rt("__dot", (a, INT), (b, INT))
            r_ = 1 if lt.kind == "vector" else self.size(a, lt, 0)
            k = self.size(a, lt, 1)
            c = 1 if rt_.kind == "vector" else self.size(b, rt_, 1)
            vec = 1 if self.ty(e).kind == "vector" else 0
            return self.rt("__matmul", (a, INT), (b, INT), (r_, INT), (k, INT), (c, INT), (vec, INT))
        if is_array(lt) and is_array(rt_):
            if has_any_size(lt) or has_any_size(rt_):           # equal shapes checked at run time
                self.rt("__check_same", (a, INT), (b, INT), (EW_OPS[op], INT),
                        (1 if lt.kind == "vector" else 0, INT), (self.L(e.line), INT))
            return self.rt("__ew", (a, INT), (b, INT), (EW_OPS[op], INT))
        if is_array(lt):
            return self.rt("__ews", (a, INT), (self.to_float(b, rt_), FLOAT), (EW_OPS[op], INT), (0, INT))
        if is_array(rt_):
            return self.rt("__ews", (b, INT), (self.to_float(a, lt), FLOAT), (EW_OPS[op], INT), (1, INT))
        if op in ("//", "%"):
            if not (isinstance(b, int) and b != 0):
                z = self.op3("i==", b, 0)
                ok = self.label()
                self.emit("iffalse", z, None, ok)
                self.rt("__div_zero", (self.L(e.line), INT))
                self.emit("label", res=ok)
            return self.op3("i" + op, a, b)
        if lt == BOOL or (op != "/" and lt == INT and rt_ == INT):
            return self.op3("i" + op, a, b)
        return self.op3("f" + op, self.to_float(a, lt), self.to_float(b, rt_))

    def call(self, e: A.Call) -> object:
        name = e.name
        if name == "print":
            for i, arg in enumerate(e.args):
                if i > 0:
                    self.emit("putc", 32)
                if isinstance(arg, A.Str):
                    self.write(arg.value)
                else:
                    t = self.ty(arg)
                    x = self.expr(arg)
                    if t.kind in ("list", "record"):           # a printer function generated for this type
                        self.emit("param", x)
                        self.emit("call", self.gen.printer_for(t), 1, None)
                    else:
                        self.rt(PRINTERS[t.kind], (x, BOOL if t == BOOL else t if t in (INT, FLOAT) else INT))
            self.emit("putc", 10)
            return None
        if name in BIT_OPS:
            a, b = (self.expr(x) for x in e.args)
            return self.op3(BIT_OPS[name], a, b)
        if name == "read_file":
            return self.rt("__read_file", (self.expr(e.args[0]), INT), (self.L(e.line), INT))
        if name == "file_exists":
            return self.rt("__file_exists", (self.expr(e.args[0]), INT))
        if name == "write_file":
            p, s = (self.expr(x) for x in e.args)
            self.rt("__write_file", (p, INT), (s, INT), (self.L(e.line), INT))
            return None
        if name == "args":
            return self.rt("__args")
        if name == "exit":
            self.emit("exit", self.expr(e.args[0]))
            return None
        if name == "__write":
            self.write(e.args[0].value)
            return None
        if name in ("__mmk", "__ewk"):                    # the kernels: `call __mmk, 6`, `call __ewk, 5`
            for x in [self.expr(a) for a in e.args]:      # (native rt_mmk, rt_ewk in the .exe)
                self.emit("param", x)
            self.emit("call", name, len(e.args), None)
            return None
        if name in INTRINSIC_OPS:
            op = INTRINSIC_OPS[name]
            args = [self.expr(a) for a in e.args]
            if op == "store":
                args[1] = self.to_float(args[1], self.ty(e.args[1]))
            if op in ("store", "storei", "storeb"):
                self.emit(op, args[0], args[1])
                return None
            if op in ("putc", "exit"):
                self.emit(op, args[0])
                return None
            if op == "cmdline":
                return self.op3(op, None, None)
            if op == "writef":
                return self.op3(op, args[0], args[1])
            return self.op3(op, args[0], None)
        if name == "list":
            return self.rt("__list_new")
        if name in ("append", "pop"):
            xs = self.expr(e.args[0])
            floats = self.ty(e.args[0]).elem == FLOAT
            if name == "pop":
                return self.rt("__list_popf" if floats else "__list_pop", (xs, INT), (self.L(e.line), INT))
            x = self.copied(e.args[1])
            self.rt("__list_appendf" if floats else "__list_append", (xs, INT), (x, FLOAT if floats else INT))
            return None
        if name == "len":                                  # str and list both keep their length at +0
            if self.ty(e.args[0]).kind == "vector":        # a vector's length is its columns, at +1
                return self.op3("loadi", self.op3("i+", self.expr(e.args[0]), 1), None)
            return self.op3("loadi", self.expr(e.args[0]), None)          # a string's length is at s+0
        if name in DATA_BUILTINS:
            return self.data_call(e)
        if name == "substr":
            s, a, b = (self.expr(x) for x in e.args)
            return self.rt("__substr", (s, INT), (a, INT), (b, INT), (self.L(e.line), INT))
        if name == "chr":
            return self.rt("__chr", (self.expr(e.args[0]), INT), (self.L(e.line), INT))
        if name == "str":
            t = self.ty(e.args[0])
            x = self.expr(e.args[0])
            return x if t == STR else self.rt(STR_OF[t.kind], (x, t))
        if name in REDUCE_KIND:
            v = self.expr(e.args[0])
            routine = "__vreduce" if self.ty(e.args[0]).kind == "vector" else "__mreduce"
            return self.rt(routine, (v, INT), (REDUCE_KIND[name], INT))
        if name == "dot":
            return self.rt("__dot", (self.expr(e.args[0]), INT), (self.expr(e.args[1]), INT))
        if name in ("normalize", "minmax"):
            return self.rt("__" + name, (self.expr(e.args[0]), INT))
        if name in self.gen.an.records and not self.gen.current_is_runtime:   # Name(e1, e2, ...)
            fields = self.gen.an.field_types[name]
            r = self.op3("alloc", max(1, len(fields)), None)    # one cell per field (never 0: identity)
            for k, arg in enumerate(e.args):
                self.store_field(r, k, fields[k], self.copied(arg), self.ty(arg))
            return r
        spec = self.gen.an.current(self.callees[id(e)])    # a user function (or runtime routine), live copy
        args = []
        for a, t in zip(e.args, spec.argtypes):
            args.append(self.copied(a))
        return self.call_spec(spec, args)

    def data_call(self, e: A.Call) -> object:
        """read_csv, rows, cols, exp log tanh abs sqrt, argmax, shuffle, accuracy, mse (Phase 9b)."""
        name, line = e.name, self.L(e.line)
        t = self.ty(e.args[0])
        x = self.expr(e.args[0])
        if name == "read_csv":
            return self.rt("__read_csv", (x, INT), (line, INT))
        if name == "rows":
            return self.op3("loadi", x, None)
        if name == "cols":
            return self.op3("loadi", self.op3("i+", x, 1), None)
        if name in MATH_FUNCS:
            if is_array(t):
                return self.rt("__emap", (x, INT), (MATH_FUNCS.index(name), INT))
            x = self.to_float(x, t)
            if name == "sqrt":
                return self.op3("sqrt", x, None)
            return self.rt("__" + name, (x, FLOAT))
        if name == "argmax":
            return self.rt("__argmax" if t.kind == "vector" else "__argmax_rows", (x, INT))
        y = self.expr(e.args[1])
        if name == "shuffle":
            return self.rt("__shuffle", (x, INT), (y, INT), (1 if t.kind == "vector" else 0, INT))
        return self.rt("__" + name, (x, INT), (y, INT), (line, INT))     # accuracy, mse

    # ---- element-wise chains (Phase 9f): one loop, no temporary arrays ----

    def elementwise(self, e: A.AST) -> bool:
        """Is e an element-wise operation giving an array (+ - * / with an array, or -array)?"""
        if isinstance(e, A.Binary):
            return e.op in EW_OPS and is_array(self.ty(e))
        return isinstance(e, A.Unary) and e.op == "-" and is_array(self.ty(e))

    def fusible(self, e: A.AST) -> bool:
        """Two or more element-wise operations in a row: worth one fused loop."""
        if isinstance(e, A.Unary):
            return self.elementwise(e.operand)
        return self.elementwise(e.left) or self.elementwise(e.right)

    def fused(self, e: A.AST) -> str:
        """`a * b + a - b` as one loop over the elements: q[i] = a[i] * b[i] + a[i] - b[i]. Every
        element gets the same float operations in the same order as the separate __ew/__ews calls
        (unary minus: x * -1.0), so the bits are identical. Operands and shape checks come first, in
        the order the separate calls would make them."""
        tree = self.ew_operands(e)
        first = self.ew_array(tree)
        q = self.rt("__new", (self.op3("loadi", first, None), INT), (self.op3("loadi", self.op3("i+", first, 1), None), INT))
        n = self.op3("i*", self.op3("loadi", q, None), self.op3("loadi", self.op3("i+", q, 1), None))
        bases: list[object] = []
        self.ew_bases(tree, bases)
        out = self.op3("i+", q, 2)
        i = self.temp()
        self.emit("=", 0, None, i)
        top, end = self.label(), self.label()
        self.emit("label", res=top)
        self.emit("iffalse", self.op3("i<", i, n), None, end)
        value = self.ew_element(tree, bases, i, [0])
        self.emit("store", self.op3("i+", out, i), value)
        self.emit("i+", i, 1, i)
        self.emit("goto", res=top)
        self.emit("label", res=end)
        return q

    def ew_operands(self, e: A.AST) -> tuple:
        """Evaluate the operands of an element-wise tree: ("op", op, left, right), ("arr", address)
        or ("num", float value); unary minus is ("op", "*", x, ("num", -1.0))."""
        if not self.elementwise(e):
            v = self.expr(e)
            t = self.ty(e)
            return ("arr", v) if is_array(t) else ("num", self.to_float(v, t))
        if isinstance(e, A.Unary):
            return ("op", "*", self.ew_operands(e.operand), ("num", -1.0))
        left, right = self.ew_operands(e.left), self.ew_operands(e.right)
        lt, rt_ = self.ty(e.left), self.ty(e.right)
        if is_array(lt) and is_array(rt_) and (has_any_size(lt) or has_any_size(rt_)):
            self.rt("__check_same", (self.ew_array(left), INT), (self.ew_array(right), INT), (EW_OPS[e.op], INT),
                    (1 if lt.kind == "vector" else 0, INT), (self.L(e.line), INT))
        return ("op", e.op, left, right)

    def ew_array(self, tree: tuple) -> object:
        """An array with the shape of this subtree's result: its first array operand."""
        if tree[0] == "arr":
            return tree[1]
        if tree[0] == "op":
            return self.ew_array(tree[2]) if self.ew_has_array(tree[2]) else self.ew_array(tree[3])
        return None

    def ew_has_array(self, tree: tuple) -> bool:
        if tree[0] == "op":
            return self.ew_has_array(tree[2]) or self.ew_has_array(tree[3])
        return tree[0] == "arr"

    def ew_bases(self, tree: tuple, bases: list[object]) -> None:
        """The address of element 0 of every array operand, left to right (computed before the loop)."""
        if tree[0] == "arr":
            bases.append(self.op3("i+", tree[1], 2))
        elif tree[0] == "op":
            self.ew_bases(tree[2], bases)
            self.ew_bases(tree[3], bases)

    def ew_element(self, tree: tuple, bases: list[object], i: str, k: list[int]) -> object:
        if tree[0] == "num":
            return tree[1]
        if tree[0] == "arr":
            k[0] += 1
            return self.op3("load", self.op3("i+", bases[k[0] - 1], i), None)
        left = self.ew_element(tree[2], bases, i, k)
        right = self.ew_element(tree[3], bases, i, k)
        return self.op3("f" + tree[1], left, right)

    def size(self, x: object, t: Type, axis: int) -> object:
        """Size `axis` (0 rows, 1 columns; a vector's length counts as columns) of array x: the
        number when it is known, otherwise read from the array's header at run time."""
        d = t.dims[0] if t.kind == "vector" else t.dims[axis]
        if d != ANY:
            return d
        if t.kind == "vector" or axis == 1:
            return self.op3("loadi", self.op3("i+", x, 1), None)
        return self.op3("loadi", x, None)

    def store_field(self, r: object, k: int, field_t: Type, value: object, value_t: Type) -> None:
        addr = self.op3("i+", r, k)
        if field_t == FLOAT:                               # look-ahead may have widened the field
            self.emit("store", addr, self.to_float(value, value_t))
        else:
            self.emit("storei", addr, value)

    def write(self, text: str) -> None:
        for byte in text.encode("utf-8"):
            self.emit("putc", byte)

    # ---- indexing ----

    def is_element(self, e: A.Index, base_t: Type) -> bool:
        return len(e.items) == len(base_t.dims) and not any(isinstance(i, A.Slice) for i in e.items)

    def part(self, item: A.AST | None, size: int, line: int) -> list[object]:
        """(start, step, count) of one dimension: a whole dimension, a slice, or one checked index."""
        if item is None:
            return [0, 1, size]
        if isinstance(item, A.Slice):
            bounds = [None if p is None else literal_int(p) for p in (item.start, item.stop, item.step)]
            if not isinstance(size, int):                  # a `?` size: bounds >= 0, checked at run time
                start, step = bounds[0] or 0, bounds[2] or 1
                if bounds[1] is None:                      # start.. : the rest
                    self.rt("__check_fit", (start, INT), (size, INT), (line, INT))
                    return [start, 1, self.op3("i-", size, start)]
                self.rt("__check_fit", (bounds[1], INT), (size, INT), (line, INT))
                return [start, step, len(range(start, bounds[1], step))]
            r = range(size)[slice(bounds[0], bounds[1], bounds[2])]
            return [r.start if len(r) else 0, r.step, len(r)]
        k = self.rt("__index", (self.expr(item), INT), (size, INT), (line, INT))
        return [k, 1, 1]

    def block_parts(self, e: A.Index, base: object, base_t: Type, line: int) -> list[object]:
        if base_t.kind == "vector":
            return [0, 1, 1] + self.part(e.items[0], self.size(base, base_t, 1), line)
        second = e.items[1] if len(e.items) > 1 else None
        return (self.part(e.items[0], self.size(base, base_t, 0), line)
                + self.part(second, self.size(base, base_t, 1), line))

    def index(self, e: A.Index) -> object:
        base_t = self.ty(e.base)
        base = self.expr(e.base)
        if base_t.kind == "list":
            i = self.expr(e.items[0])
            routine = "__list_getf" if base_t.elem == FLOAT else "__list_get"
            return self.rt(routine, (base, INT), (i, INT), (self.L(e.line), INT))
        if base_t == STR:
            return self.rt("__str_get", (base, INT), (self.expr(e.items[0]), INT), (self.L(e.line), INT))
        if self.is_element(e, base_t):
            idx = [self.expr(i) for i in e.items]
            if base_t.kind == "vector":
                return self.rt("__get1", (base, INT), (idx[0], INT), (self.L(e.line), INT))
            return self.rt("__get2", (base, INT), (idx[0], INT), (idx[1], INT), (self.L(e.line), INT))
        parts = self.block_parts(e, base, base_t, self.L(e.line))
        vec = 1 if self.ty(e).kind == "vector" else 0
        return self.rt("__gather", (base, INT), *[(p, INT) for p in parts], (vec, INT))

    def vector_lit(self, e: A.VectorLit) -> object:
        t = self.ty(e)
        if t.kind == "list":                               # ["a", "b"]: a new list, appended in order
            xs = self.rt("__list_new")
            floats = t.elem == FLOAT
            for el in e.elements:
                self.rt("__list_appendf" if floats else "__list_append", (xs, INT),
                        (self.copied(el), FLOAT if floats else INT))
            return xs
        if t.kind == "vector":
            q = self.rt("__new", (1, INT), (len(e.elements), INT))
            for i, el in enumerate(e.elements):
                x = self.to_float(self.expr(el), self.ty(el))
                addr = self.op3("i+", q, 2 + i)
                self.emit("store", addr, x)
            return q
        rows, cols = t.dims
        q = self.rt("__new", (rows, INT), (cols, INT))
        for i, el in enumerate(e.elements):
            row = self.expr(el)
            self.rt("__scatter", (q, INT), (i, INT), (1, INT), (1, INT), (0, INT), (1, INT), (cols, INT), (row, INT))
        return q


class TacGen:
    def __init__(self, an: Analyzer) -> None:
        self.an = an
        self.line_map = lambda line: line
        self.functions: dict[str, TacFunction] = {}
        self.names: dict[int, str] = {}
        self.todo: list[Spec] = []
        self.current: Spec | None = None

    @property
    def current_is_runtime(self) -> bool:
        return self.current is not None and self.current.runtime

    def name_of(self, spec: Spec) -> str:
        if id(spec) not in self.names:
            if spec.runtime:
                name = spec.fdef.name
                assert name not in self.names.values(), f"runtime routine {name} used with two type tuples"
            else:
                name = f"{spec.fdef.name}({', '.join(str(t) for t in spec.argtypes)})"
            self.names[id(spec)] = name
            self.todo.append(spec)
        return self.names[id(spec)]

    def printer_for(self, t: Type) -> str:
        """Name of a generated TAC function that prints a value of list or record type t
        (SPEC §7a, 8d): lists like ["a", 1.000000], records like Node(kind="num", kids=[]).
        The name is registered before the body is built, so recursive types terminate."""
        name = f"__show:{t}"
        if name in self.functions:
            return name
        fn = TacFunction(name, ["x"], runtime=True, param_kinds=["i"], ret_kind=None)
        self.functions[name] = fn
        g = FuncGen(self, fn, {}, {}, Scope(name), False)
        if t.kind == "list":
            g.emit("putc", 91)
            n = g.op3("loadi", "x", None)
            i = g.temp()
            g.emit("=", 0, None, i)
            top, end, no_sep = g.label(), g.label(), g.label()
            g.emit("label", res=top)
            g.emit("iffalse", g.op3("i<", i, n), None, end)
            g.emit("iffalse", g.op3("i>", i, 0), None, no_sep)
            g.write(", ")
            g.emit("label", res=no_sep)
            if t.elem != UNKNOWN:                          # list[?] has no elements: nothing to show
                getter = "__list_getf" if t.elem == FLOAT else "__list_get"
                self.show_value(g, g.rt(getter, ("x", INT), (i, INT), (0, INT)), t.elem)
            g.emit("i+", i, 1, i)
            g.emit("goto", res=top)
            g.emit("label", res=end)
            g.emit("putc", 93)
        else:
            decl = self.an.records[t.rname]
            g.write(t.rname + "(")
            for k, field in enumerate(decl.fields):
                g.write((", " if k else "") + field + "=")
                ft = self.an.field_types[t.rname][k]
                if ft is None or ft == UNKNOWN:
                    g.write("?")
                    continue
                v = g.op3("load" if ft == FLOAT else "loadi", g.op3("i+", "x", k), None)
                self.show_value(g, v, ft)
            g.write(")")
        g.emit("return")
        return name

    def show_value(self, g: FuncGen, v: object, t: Type) -> None:
        """Print one value inside a list or record (strings quoted there)."""
        if t.kind in ("list", "record"):
            g.emit("param", v)
            g.emit("call", self.printer_for(t), 1, None)
        elif t == STR:
            g.rt("__print_quoted", (v, INT))
        else:
            g.rt(PRINTERS[t.kind], (v, BOOL if t == BOOL else t if t in (INT, FLOAT) else INT))

    def generate(self, program: A.Program) -> TacProgram:
        main = TacFunction("main", [])
        g = FuncGen(self, main, self.an.main_types, self.an.main_callees, self.an.globals, True)
        g.stmts(program.body)
        g.emit("return")
        self.functions["main"] = main
        while self.todo:
            spec = self.todo.pop(0)
            fn = TacFunction(self.names[id(spec)], list(spec.fdef.params), runtime=spec.runtime,
                             param_kinds=["f" if t == FLOAT else "i" for t in spec.argtypes],
                             ret_kind=None if spec.ret == NONE else "f" if spec.ret == FLOAT else "i")
            self.current = spec
            g = FuncGen(self, fn, spec.types, spec.callees, spec.scope, False)
            for p, t in zip(spec.fdef.params, spec.argtypes):
                if t == INT and spec.scope.lookup_local(p).type == FLOAT:   # look-ahead widened it
                    g.emit("itof", p, None, p)
            g.stmts(spec.fdef.body)
            if spec.ret == NONE:
                g.emit("return")
            self.functions[fn.name] = fn
        user = {k: f for k, f in self.functions.items() if not f.runtime}
        rest = {k: f for k, f in self.functions.items() if f.runtime}
        return TacProgram({**user, **rest})


def generate(program: A.Program, an: Analyzer, line_map=None) -> TacProgram:
    gen = TacGen(an)
    if line_map is not None:
        gen.line_map = line_map
    return gen.generate(program)


# ---------- basic blocks ----------

def basic_blocks(code: list[Instr]) -> list[list[Instr]]:
    """Split at leaders: the first instruction, every label, and every instruction after a jump,
    a return or an exit."""
    blocks: list[list[Instr]] = []
    cur: list[Instr] = []
    for ins in code:
        if ins.op == "label" and cur:
            blocks.append(cur)
            cur = []
        cur.append(ins)
        if ins.op in ("goto", "iffalse", "return", "exit"):
            blocks.append(cur)
            cur = []
    if cur:
        blocks.append(cur)
    return blocks


def format_tac(prog: TacProgram, include_runtime: bool = False) -> str:
    out: list[str] = []
    for fn in prog.functions.values():
        if fn.runtime and not include_runtime:
            continue
        out.append(f"function {fn.name}" + (f"  params: {', '.join(fn.params)}" if fn.params else ""))
        for i, block in enumerate(basic_blocks(fn.code)):
            out.append(f"  B{i + 1}:")
            for ins in block:
                out.append(("    " if ins.op != "label" else "  ") + str(ins))
        out.append("")
    used = sorted(f.name for f in prog.functions.values() if f.runtime)
    if not include_runtime and used:
        out.append("runtime routines used: " + ", ".join(used))
    return "\n".join(out)
