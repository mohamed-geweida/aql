"""Loading a program and the files it imports (SPEC §7a "Imports", Phase 8e).

    import "lexer.aql"        # at the top of a file, before any other statement

Like C's #include, imports are handled *before* parsing: the tokens of the imported file are put
where the import was, so the grammar does not change. Like Python's import, each file is included
at most once. A path is relative to the importing file.

Every file gets its own range of "virtual" line numbers (the main file keeps 1, 2, 3, ...), so
all later phases can keep using plain line numbers; `SourceMap` turns a virtual line back into
(file, real line) for error messages.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, replace

from .errors import Diagnostic
from .lexer import lex
from .tokens import EOF, Token


@dataclass
class SourceFile:
    path: str          # as written by the user / in the import (for messages)
    text: str
    base: int          # virtual line = base + real line


class SourceMap:
    def __init__(self) -> None:
        self.files: list[SourceFile] = []

    def locate(self, vline: int) -> tuple[SourceFile, int]:
        """The file and real line of a virtual line number."""
        best = self.files[0]
        for f in self.files:
            if f.base < vline and f.base >= best.base:
                best = f
        return best, vline - best.base

    def where(self, vline: int) -> str:
        """`line 6` in the main file, `lib/util.aql line 6` in an imported one (for messages)."""
        f, line = self.locate(vline)
        return f"line {line}" if f is self.files[0] else f"{f.path} line {line}"

    def real_line(self, vline: int) -> int:
        return self.locate(vline)[1] if self.files else vline

    def format(self, d: Diagnostic) -> str:
        f, line = self.locate(d.line)
        return replace(d, line=line).format(f.path, f.text)


def count_lines(text: str) -> int:
    return text.count("\n") + 1


def load_program(path: str) -> tuple[list[Token], list[Diagnostic], SourceMap]:
    """Lex the main file and everything it imports. Returns (tokens, lexical/import errors, map)."""
    smap = SourceMap()
    seen: set[str] = set()
    errors: list[Diagnostic] = []
    next_base = [0]

    def load(file_path: str, shown: str, at: Token | None) -> list[Token]:
        key = os.path.normcase(os.path.abspath(file_path))
        if key in seen:
            return []                                     # each file at most once
        try:
            with open(file_path, encoding="utf-8", newline="") as fh:
                text = fh.read()
        except OSError:
            if at is None:
                raise
            errors.append(Diagnostic("syntax", f"cannot import \"{shown}\": file not found", at.line, at.col))
            return []
        seen.add(key)
        base = next_base[0]
        next_base[0] += count_lines(text) + 1
        smap.files.append(SourceFile(shown, text, base))
        toks, errs = lex(text)
        for t in toks:
            t.line += base
        for e in errs:
            e.line += base
        errors.extend(errs)
        out: list[Token] = []
        i = 0
        at_top = True
        while toks[i].kind != EOF:
            t = toks[i]
            if t.kind == "import":
                if i + 1 < len(toks) and toks[i + 1].kind == "str":
                    if at_top:
                        target = toks[i + 1].value
                        sub = os.path.join(os.path.dirname(file_path), target)
                        out += load(sub, os.path.join(os.path.dirname(shown), target).replace("\\", "/"), t)
                    else:
                        errors.append(Diagnostic("syntax", "import must come before all other statements",
                                                 t.line, t.col))
                    i += 2
                    continue
                errors.append(Diagnostic("syntax", "import needs a file name in quotes", t.line, t.col))
                i += 1
                continue
            at_top = False
            out.append(t)
            i += 1
        if at is None:
            out.append(toks[i])                           # only the main file keeps its end-of-file token
        return out

    tokens = load(path, path, None)
    return tokens, errors, smap


def single_source(path: str, text: str) -> SourceMap:
    smap = SourceMap()
    smap.files.append(SourceFile(path, text, 0))
    return smap
