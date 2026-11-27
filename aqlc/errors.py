"""Diagnostics shared by every phase: file:line:col, the source line, and a caret."""
from __future__ import annotations

from dataclasses import dataclass

KINDS = ("lexical", "syntax", "semantic", "runtime")


@dataclass
class Diagnostic:
    kind: str       # one of KINDS
    message: str
    line: int       # 1-based
    col: int        # 1-based
    severity: str = "error"   # or "warning" (does not stop compilation or change the exit code)

    def format(self, filename: str, source: str) -> str:
        """`prog.aql:7:7: error: msg` (or `warning:`) + the source line + `^` under the column."""
        lines = source.splitlines()
        text = lines[self.line - 1] if 0 < self.line <= len(lines) else ""
        caret = " " * (self.col - 1) + "^"
        return f"{filename}:{self.line}:{self.col}: {self.severity}: {self.message}\n{text}\n{caret}"
