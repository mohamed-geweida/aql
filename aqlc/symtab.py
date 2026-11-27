"""Symbol table: our own hash table with separate chaining, and nested scopes (textbook Ch. 4).

No Python dict is used for the table: `buckets` is a fixed list of lists ("chains"). The hash
function is a plain loop (h = h * 31 + character code, modulo the bucket count), so the bucket
of every name is the same on every run, and the code is easy to rewrite in Aql later.

Scopes: builtins -> global -> one scope per specialized function. Blocks do not create scopes.
`lookup` walks outward through the parent scopes.
"""
from __future__ import annotations

from dataclasses import dataclass

from .types import Type

BUCKETS = 13


@dataclass
class Symbol:
    name: str
    kind: str                 # builtin, function, variable, parameter, model
    type: Type | None = None  # None = not known yet (filled in by the semantic phase)
    line: int = 0
    col: int = 0


def hash_name(name: str, size: int = BUCKETS) -> int:
    h = 0
    for c in name:
        h = (h * 31 + ord(c)) % size
    return h


class HashTable:
    def __init__(self, size: int = BUCKETS) -> None:
        self.size = size
        self.buckets: list[list[Symbol]] = []
        for _ in range(size):
            self.buckets.append([])

    def lookup(self, name: str) -> Symbol | None:
        for sym in self.buckets[hash_name(name, self.size)]:
            if sym.name == name:
                return sym
        return None

    def insert(self, sym: Symbol) -> bool:
        """Add at the end of its chain; False if the name is already there."""
        if self.lookup(sym.name) is not None:
            return False
        self.buckets[hash_name(sym.name, self.size)].append(sym)
        return True

    def symbols(self) -> list[Symbol]:
        out: list[Symbol] = []
        for chain in self.buckets:
            for sym in chain:
                out.append(sym)
        return out


class Scope:
    def __init__(self, name: str, parent: Scope | None = None) -> None:
        self.name = name
        self.parent = parent
        self.table = HashTable()

    def insert(self, sym: Symbol) -> bool:
        return self.table.insert(sym)

    def lookup_local(self, name: str) -> Symbol | None:
        return self.table.lookup(name)

    def lookup(self, name: str) -> Symbol | None:
        scope: Scope | None = self
        while scope is not None:
            sym = scope.table.lookup(name)
            if sym is not None:
                return sym
            scope = scope.parent
        return None

    def format(self) -> str:
        t = self.table
        used = 0
        longest = 0
        count = 0
        for chain in t.buckets:
            if chain:
                used += 1
            longest = max(longest, len(chain))
            count += len(chain)
        parent = self.parent.name if self.parent else "-"
        lines = [f"scope {self.name} (parent: {parent}): {count} symbols, "
                 f"{used}/{t.size} buckets used, longest chain {longest}"]
        for i, chain in enumerate(t.buckets):
            if chain:
                entries = " -> ".join(f"[{s.name} : {s.kind} {s.type or '?'}]" for s in chain)
                lines.append(f"  bucket {i:2}: {entries}")
        return "\n".join(lines)
