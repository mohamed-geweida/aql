"""Token kinds and the keyword table (SPEC section 4, "Lexical notes").

A token's `kind` is exactly the terminal name used in the grammar (SPEC section 5), so the
parser can look up its table with `token.kind` directly:
  id, num, str, $ (end of file), PIPE (|>), DOTDOT (..), DOT (.),
  every keyword spelled as itself ("if", "while", ...),
  every other operator spelled as itself ("+", "//", "==", "(", ...).
"""
from __future__ import annotations

from dataclasses import dataclass

KEYWORDS = frozenset(
    "if else while for in return model train on epochs alpha seed batch optimizer predict and or not true false record import".split()
)

# Operators whose kind is a name instead of their own spelling.
NAMED_OPERATORS = {"|>": "PIPE", "..": "DOTDOT", ".": "DOT"}

OPERATORS = frozenset(
    "|> .. // == != <= >= = + - * / % @ < > ( ) [ ] { } , : .".split()
)

EOF = "$"


@dataclass
class Token:
    kind: str
    lexeme: str
    line: int
    col: int
    value: int | float | str | None = None   # number value, or string contents after escapes

    def __str__(self) -> str:
        return f"{self.line}:{self.col}\t{self.kind}\t{self.lexeme!r}"
