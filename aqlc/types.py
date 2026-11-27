"""Aql types: int, float, bool, vector[n], matrix[r,c], model[n] (+ helper kinds).

Helper kinds used only inside the compiler:
  str     - a string literal (allowed only as a print argument)
  none    - "no value" (print, or a function without return)
  unknown - not inferred yet (during look-ahead / recursion); never reported
  error   - an error was already reported for this expression; never reported again
`unknown` and `error` are "poison": any operation on them gives them back silently, so one
mistake produces one message instead of a cascade.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Type:
    kind: str
    dims: tuple[int, ...] = ()      # vector: (n,), matrix: (r, c), model: (n,) features
    elem: "Type | None" = None      # list: the element type (UNKNOWN until something is added)
    rname: str = ""                 # record: the record's name (its field types live in the analyzer)

    def __str__(self) -> str:
        if self.kind == "record":
            return self.rname
        if self.kind == "list":
            return f"list[{'?' if self.elem == UNKNOWN else self.elem}]"
        if self.kind == "vector" or self.kind == "model":
            return f"{self.kind}[{self.dims[0]}]"
        if self.kind == "matrix":
            return f"matrix[{self.dims[0]},{self.dims[1]}]"
        return self.kind


INT = Type("int")
FLOAT = Type("float")
BOOL = Type("bool")
STR = Type("str")
NONE = Type("none")
UNKNOWN = Type("unknown")
ERROR = Type("error")


def vector(n: int) -> Type:
    return Type("vector", (n,))


def matrix(r: int, c: int) -> Type:
    return Type("matrix", (r, c))


def model(n: int) -> Type:
    return Type("model", (n,))


def list_of(elem: Type) -> Type:
    return Type("list", elem=elem)


def record_type(name: str) -> Type:
    return Type("record", rname=name)


def has_unknown(t: Type) -> bool:
    """True for UNKNOWN itself or a list whose element type is (partly) not inferred yet."""
    return t == UNKNOWN or (t.kind == "list" and has_unknown(t.elem))


def unify(a: Type, b: Type) -> Type | None:
    """Fill in unknown list element types: list[?] and list[int] -> list[int]. None = conflict."""
    if a == b:
        return a
    if a == UNKNOWN:
        return b
    if b == UNKNOWN:
        return a
    if a.kind == "list" and b.kind == "list":
        e = unify(a.elem, b.elem)
        return None if e is None else list_of(e)
    return None


def is_poison(t: Type) -> bool:
    return t.kind == "unknown" or t.kind == "error"


def is_number(t: Type) -> bool:
    return t.kind == "int" or t.kind == "float"


def is_array(t: Type) -> bool:
    return t.kind == "vector" or t.kind == "matrix"


def merge(old: Type | None, new: Type) -> Type | None:
    """Combine two assignments to one variable (look-ahead rule).
    Returns the variable's type, or None if they conflict (only int -> float may widen)."""
    if old is None or is_poison(old):
        return new
    if is_poison(new) or old == new:
        return old
    if is_number(old) and is_number(new):
        return FLOAT
    return unify(old, new)


def can_assign(var: Type, value: Type) -> bool:
    return (is_poison(var) or is_poison(value) or var == value or (var == FLOAT and value == INT)
            or unify(var, value) == var)


def slice_length(n: int, start: int | None, stop: int | None, step: int | None) -> int:
    """Number of elements of a Python-style slice of a length-n sequence."""
    # shortcut: uses Python's own slice rules; rewrite as explicit clamping when self-hosting.
    return len(range(n)[slice(start, stop, step)])
