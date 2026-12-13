"""The four textbook symbol table organizations, for the IDE (SPEC §9).

The compiler itself only uses the hash table in symtab.py. These classes are filled with the same
symbols so the organizations can be compared: `lookup` also returns how many names it compared.
"""
from __future__ import annotations

from dataclasses import fields

from . import ast_nodes as A
from .symtab import HashTable, Scope, Symbol, hash_name


class UnorderedTable:
    """A list in arrival order; linear search."""

    def __init__(self) -> None:
        self.items: list[Symbol] = []

    def lookup(self, name: str) -> tuple[Symbol | None, int]:
        count = 0
        for sym in self.items:
            count += 1
            if sym.name == name:
                return sym, count
        return None, count

    def insert(self, sym: Symbol) -> None:
        if self.lookup(sym.name)[0] is None:
            self.items.append(sym)


class OrderedTable:
    """A list kept sorted by name; binary search."""

    def __init__(self) -> None:
        self.items: list[Symbol] = []

    def _search(self, name: str) -> tuple[bool, int, int]:
        """(found, index of the name or where it belongs, names compared)."""
        low = 0
        high = len(self.items) - 1
        count = 0
        while low <= high:
            mid = (low + high) // 2
            count += 1
            if self.items[mid].name == name:
                return True, mid, count
            if self.items[mid].name < name:
                low = mid + 1
            else:
                high = mid - 1
        return False, low, count

    def lookup(self, name: str) -> tuple[Symbol | None, int]:
        found, i, count = self._search(name)
        return (self.items[i] if found else None), count

    def insert(self, sym: Symbol) -> None:
        found, i, _ = self._search(sym.name)
        if not found:
            self.items.insert(i, sym)


class CountingHashTable:
    """The compiler's own hash table (chaining), counting the names compared in the chain."""

    def __init__(self) -> None:
        self.table = HashTable()

    def lookup(self, name: str) -> tuple[Symbol | None, int]:
        count = 0
        for sym in self.table.buckets[hash_name(name, self.table.size)]:
            count += 1
            if sym.name == name:
                return sym, count
        return None, count

    def insert(self, sym: Symbol) -> None:
        self.table.insert(sym)


class TreeNode:
    def __init__(self, sym: Symbol) -> None:
        self.sym = sym
        self.left: TreeNode | None = None
        self.right: TreeNode | None = None


class TreeTable:
    """A binary search tree on the name. Not balanced: names added in A-Z order give a chain."""

    def __init__(self) -> None:
        self.root: TreeNode | None = None

    def lookup(self, name: str) -> tuple[Symbol | None, int]:
        node = self.root
        count = 0
        while node is not None:
            count += 1
            if node.sym.name == name:
                return node.sym, count
            node = node.left if name < node.sym.name else node.right
        return None, count

    def insert(self, sym: Symbol) -> None:
        if self.root is None:
            self.root = TreeNode(sym)
            return
        node = self.root
        while node.sym.name != sym.name:
            if sym.name < node.sym.name:
                if node.left is None:
                    node.left = TreeNode(sym)
                    return
                node = node.left
            else:
                if node.right is None:
                    node.right = TreeNode(sym)
                    return
                node = node.right


# ---- the columns of the printed table ----

SLOT = 8            # every variable is one 8-byte slot: the value itself, or a pointer to its data
STORED = ("variable", "parameter", "model")


def references(program: A.Program) -> dict[tuple[str, str], set[tuple[int, int]]]:
    """(owner, name) -> every (line, col) where the name appears. Owner: a function name or "global"."""
    found: dict[tuple[str, str], set[tuple[int, int]]] = {}

    def children(node: A.AST) -> list[A.AST]:
        out: list[A.AST] = []
        for f in fields(node):
            value = getattr(node, f.name)
            for item in value if isinstance(value, list) else [value]:
                if isinstance(item, A.AST):
                    out.append(item)
        return out

    def assigned(node: A.AST, names: set[str]) -> None:
        if isinstance(node, A.Assign):
            names.add(node.target)
        elif isinstance(node, A.For):
            names.add(node.var)
        elif isinstance(node, A.ModelDecl):
            names.add(node.name)
        for child in children(node):
            assigned(child, names)

    def walk(node: A.AST, function: str, local: set[str]) -> None:
        if isinstance(node, A.FuncDef):
            found.setdefault(("global", node.name), set()).add((node.line, node.col))
            inner = set(node.params)
            assigned(node, inner)
            for child in node.body:
                walk(child, node.name, inner)
            return
        name = None
        if isinstance(node, (A.Name, A.Call, A.ModelDecl, A.RecordDecl)):
            name = node.name
        elif isinstance(node, A.Assign):
            name = node.target
        elif isinstance(node, A.For):
            name = node.var
        elif isinstance(node, (A.Train, A.Predict)):
            name = node.model
        if name is not None:
            owner = function if name in local else "global"
            found.setdefault((owner, name), set()).add((node.line, node.col))
        for child in children(node):
            walk(child, function, local)

    walk(program, "global", set())
    return found


def dimensions(sym: Symbol) -> str:
    t = sym.type
    if t is None:
        return "-"
    if t.kind in ("vector", "matrix"):
        sizes = " x ".join("?" if d < 0 else str(d) for d in t.dims)
        return f"{len(t.dims)}D: {sizes}"
    if t.kind in ("int", "float", "bool"):
        return "0 (scalar)"
    return "-"


def symbol_rows(scope: Scope, refs: dict, place=str) -> dict[str, tuple[str, ...]]:
    """name -> (name, address, type, dimensions, declared, referenced). `place` turns a line into text.

    The address is the offset of the variable's slot inside its scope, in declaration order (the
    textbook "relative address"); the real .exe may keep the variable in a register instead."""
    owner = "global" if scope.name in ("global", "builtins") else scope.name.split("(")[0]
    rows: dict[str, tuple[str, ...]] = {}
    offset = 0
    for sym in sorted(scope.table.symbols(), key=lambda s: (s.line, s.col)):
        address = "-"
        if sym.kind in STORED:
            address = f"0x{offset:04X}"
            offset += SLOT
        used = refs.get((owner, sym.name), set()) - {(sym.line, sym.col)}
        lines = sorted({line for line, _ in used})
        rows[sym.name] = (sym.name, address, str(sym.type) if sym.type else sym.kind, dimensions(sym),
                          place(sym.line) if sym.line else "built-in",
                          ", ".join(place(line) for line in lines) or "-")
    return rows


def build_tables(symbols: list[Symbol]) -> tuple[UnorderedTable, OrderedTable, CountingHashTable, TreeTable]:
    """Fill all four with one scope's symbols, in the order they appear in the source."""
    tables = (UnorderedTable(), OrderedTable(), CountingHashTable(), TreeTable())
    for sym in sorted(symbols, key=lambda s: (s.line, s.col)):
        for table in tables:
            table.insert(sym)
    return tables
