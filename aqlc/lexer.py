"""Hand-written DFA lexer (textbook Ch. 3).

The automaton is plain data so the report can draw it:
  * `char_class(c)` groups characters into input classes (letter, digit, '=', ...);
  * `TRANSITIONS[(state, class)] -> state` is the transition function (a missing entry, or
    `None`, means "no move"); the special class ANY is a default for a state;
  * `ACCEPTING` lists the final states.
Scanning uses the longest-match rule: run the DFA as far as it goes, remember the last
accepting state seen, and cut the token there. That is why `0..10` gives `0` `..` `10`
(after `0.` a digit is required; without one we back up to the accepting `0`).
"""
from __future__ import annotations

from .errors import Diagnostic
from .tokens import EOF, KEYWORDS, NAMED_OPERATORS, Token

ANY = "ANY"
SINGLE_OPS = "+-*%@()[]{},:"

STATES = [
    "START", "ID", "INT", "INT_DOT", "FLOAT", "WS", "COMMENT", "STR", "STR_ESC", "STR_END",
    "EQ", "EQEQ", "BANG", "NE", "LT", "LE", "GT", "GE", "SLASH", "SLASHSLASH",
    "DOT", "DOTDOT", "BAR", "PIPE", "OP",
]


def char_class(c: str) -> str:
    if c == "":
        return "eof"
    if c == "_" or (c.isascii() and c.isalpha()):
        return "letter"
    if c.isascii() and c.isdigit():
        return "digit"
    if c in " \t\r":                    # \r is plain whitespace, so CRLF files work
        return "space"
    if c == "\n":
        return "newline"
    if c in SINGLE_OPS or c in '=!<>/.|#"\\':
        return c
    return "other"


def _build_transitions() -> dict[tuple[str, str], str | None]:
    t: dict[tuple[str, str], str | None] = {
        ("START", "letter"): "ID", ("ID", "letter"): "ID", ("ID", "digit"): "ID",
        ("START", "digit"): "INT", ("INT", "digit"): "INT",
        ("INT", "."): "INT_DOT", ("INT_DOT", "digit"): "FLOAT", ("FLOAT", "digit"): "FLOAT",
        ("START", "space"): "WS", ("START", "newline"): "WS",
        ("WS", "space"): "WS", ("WS", "newline"): "WS",
        ("START", "#"): "COMMENT", ("COMMENT", ANY): "COMMENT",
        ("COMMENT", "newline"): None, ("COMMENT", "eof"): None,
        ("START", '"'): "STR", ("STR", ANY): "STR", ("STR", '"'): "STR_END",
        ("STR", "\\"): "STR_ESC", ("STR", "newline"): None, ("STR", "eof"): None,
        ("STR_ESC", ANY): "STR", ("STR_ESC", "newline"): None, ("STR_ESC", "eof"): None,
        ("START", "="): "EQ", ("EQ", "="): "EQEQ",
        ("START", "!"): "BANG", ("BANG", "="): "NE",
        ("START", "<"): "LT", ("LT", "="): "LE",
        ("START", ">"): "GT", ("GT", "="): "GE",
        ("START", "/"): "SLASH", ("SLASH", "/"): "SLASHSLASH",
        ("START", "."): "DOT", ("DOT", "."): "DOTDOT",
        ("START", "|"): "BAR", ("BAR", ">"): "PIPE",
    }
    for c in SINGLE_OPS:
        t[("START", c)] = "OP"
    return t


TRANSITIONS = _build_transitions()

# Final states. BANG, BAR, INT_DOT, STR and STR_ESC are not final: `!`, `|`, `5.` and an
# unclosed string cannot end a token.
ACCEPTING = {
    "ID", "INT", "FLOAT", "WS", "COMMENT", "STR_END",
    "EQ", "EQEQ", "NE", "LT", "LE", "GT", "GE", "SLASH", "SLASHSLASH",
    "DOT", "DOTDOT", "PIPE", "OP",
}
SKIPPED = {"WS", "COMMENT"}


def move(state: str, cls: str) -> str | None:
    """The DFA transition function."""
    if (state, cls) in TRANSITIONS:
        return TRANSITIONS[(state, cls)]
    return TRANSITIONS.get((state, ANY))


def _token_kind(state: str, lexeme: str) -> str:
    if state == "ID":
        return lexeme if lexeme in KEYWORDS else "id"
    if state in ("INT", "FLOAT"):
        return "num"
    if state == "STR_END":
        return "str"
    return NAMED_OPERATORS.get(lexeme, lexeme)


def _unescape(lexeme: str, line: int, col: int, errors: list[Diagnostic]) -> str:
    out = []
    i = 1
    while i < len(lexeme) - 1:
        c = lexeme[i]
        if c == "\\":
            e = lexeme[i + 1]
            if e in '"\\':
                out.append(e)
            elif e == "n":
                out.append("\n")
            else:
                errors.append(Diagnostic("lexical", f"unknown escape '\\{e}' in string", line, col + i))
                out.append(e)
            i += 2
        else:
            out.append(c)
            i += 1
    return "".join(out)


def lex(source: str) -> tuple[list[Token], list[Diagnostic]]:
    """Return all tokens (ending with `$`) and every lexical error found."""
    tokens: list[Token] = []
    errors: list[Diagnostic] = []
    n = len(source)
    pos, line, col = 0, 1, 1

    while pos < n:
        state, i, last = "START", pos, None
        while True:
            nxt = move(state, char_class(source[i] if i < n else ""))
            if nxt is None:
                break
            state, i = nxt, i + 1
            if state in ACCEPTING:
                last = (state, i)

        if last is None:
            if state in ("STR", "STR_ESC"):
                errors.append(Diagnostic("lexical", "unterminated string", line, col))
                end = i                      # drop the rest of the line
            else:
                errors.append(Diagnostic("lexical", f"unexpected character {source[pos]!r}", line, col))
                end = pos + 1
        else:
            state, end = last
            lexeme = source[pos:end]
            if state not in SKIPPED:
                kind = _token_kind(state, lexeme)
                value: int | float | str | None = None
                if state == "INT":
                    value = int(lexeme)
                elif state == "FLOAT":
                    value = float(lexeme)
                elif state == "STR_END":
                    value = _unescape(lexeme, line, col, errors)
                tokens.append(Token(kind, lexeme, line, col, value))

        for c in source[pos:end]:
            if c == "\n":
                line, col = line + 1, 1
            else:
                col += 1
        pos = end

    tokens.append(Token(EOF, "", line, col))
    return tokens, errors
