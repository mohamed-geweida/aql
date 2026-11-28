"""Generate the course report from the real compiler.

    python tools/make_report.py          # writes report/report.md, report/*.svg, report/appendix_*.txt

Every table, trace and listing is produced by running the compiler, so the report is always up to
date. The explanatory text is a DRAFT for the student to rewrite in their own words.
Run tools/benchmark.py first if you want fresh benchmark numbers (report/benchmark.md).
"""
from __future__ import annotations

import os
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from aqlc import grammar, lexer, slr_generator  # noqa: E402
from aqlc.lexer import lex  # noqa: E402

REPORT = os.path.join(ROOT, "report")
EXAMPLE = os.path.join("examples", "phases.aql")


def aql(*args: str) -> str:
    """Run the CLI; return stdout + stderr (errors are part of some outputs)."""
    r = subprocess.run([sys.executable, "aql.py", *args], capture_output=True, text=True,
                       encoding="utf-8", cwd=ROOT)
    return (r.stdout + r.stderr).replace("\r\n", "\n").rstrip()


def code(text: str, lang: str = "") -> str:
    return f"```{lang}\n{text.rstrip()}\n```"


def read(path: str) -> str:
    with open(os.path.join(ROOT, path), encoding="utf-8") as fh:
        return fh.read()


def write(name: str, text: str) -> None:
    with open(os.path.join(REPORT, name), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


# ---------------- diagrams ----------------

DFA_LAYOUT = {   # state -> (column, row); the edges come from lexer.TRANSITIONS
    "START": (0, 6.6),
    "ID": (1, 0), "INT": (1, 1), "WS": (1, 2), "COMMENT": (1, 3), "STR": (1, 4.3), "EQ": (1, 5.6),
    "BANG": (1, 6.6), "LT": (1, 7.6), "GT": (1, 8.6), "SLASH": (1, 9.6), "DOT": (1, 10.6), "BAR": (1, 11.6),
    "OP": (1, 12.6), "INT_DOT": (2, 1), "FLOAT": (3, 1), "STR_END": (2, 3.85), "STR_ESC": (2, 4.75),
    "EQEQ": (2, 5.6), "NE": (2, 6.6), "LE": (2, 7.6), "GE": (2, 8.6), "SLASHSLASH": (2, 9.6), "DOTDOT": (2, 10.6),
    "PIPE": (2, 11.6),
}
CLASS_TEXT = {"letter": "letter _", "digit": "digit", "space": "space tab \\r", "newline": "\\n", "ANY": "other"}


def dfa_svg() -> str:
    assert set(DFA_LAYOUT) == set(lexer.STATES), set(lexer.STATES) ^ set(DFA_LAYOUT)
    def pos(s: str) -> tuple[float, float]:
        c, r = DFA_LAYOUT[s]
        return 70 + c * 250, 60 + r * 58

    def rx(s: str) -> float:
        return max(22, 4 + 3.6 * len(s))

    edges: dict[tuple[str, str], list[str]] = {}
    for (src, cls), dst in lexer.TRANSITIONS.items():
        if dst is not None:
            edges.setdefault((src, dst), []).append(CLASS_TEXT.get(cls, cls))
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="880" font-family="Arial" font-size="11">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
             'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#333"/></marker></defs>',
             '<text x="20" y="25" font-size="14" font-weight="bold">Aql lexer DFA (from aqlc/lexer.py TRANSITIONS; '
             'double ellipse = accepting state)</text>']
    for (src, dst), labels in sorted(edges.items()):
        label = esc(" ".join(sorted(set(labels))))
        x1, y1 = pos(src)
        x2, y2 = pos(dst)
        if src == dst:                                    # self loop above the state
            r = rx(src)
            parts.append(f'<path d="M{x1 - 8},{y1 - 16} C{x1 - 24},{y1 - 46} {x1 + 24},{y1 - 46} {x1 + 8},{y1 - 16}" '
                         f'fill="none" stroke="#333" marker-end="url(#a)"/>')
            parts.append(f'<text x="{x1 + r + 2}" y="{y1 - 20}" fill="#0645ad">{label}</text>')
            continue
        if x2 < x1:                                       # back edge (STR_ESC -> STR): curve below
            parts.append(f'<path d="M{x1 - rx(src)},{y1 + 6} Q{(x1 + x2) / 2},{y1 + 30} {x2 + rx(dst)},{y2 + 8}" '
                         f'fill="none" stroke="#333" marker-end="url(#a)"/>')
            parts.append(f'<text x="{(x1 + x2) / 2 - 12}" y="{y1 + 28}" fill="#0645ad">{label}</text>')
            continue
        sx, ex = x1 + rx(src), x2 - rx(dst)
        parts.append(f'<line x1="{sx}" y1="{y1}" x2="{ex}" y2="{y2}" stroke="#333" marker-end="url(#a)"/>')
        if src == "START":                                # fan-out: label just left of the target state
            parts.append(f'<text x="{ex - 14}" y="{y2 - 7}" text-anchor="end" fill="#0645ad">{label}</text>')
        else:
            parts.append(f'<text x="{(sx + ex) / 2}" y="{(y1 + y2) / 2 - 5}" fill="#0645ad">{label}</text>')
    for s in lexer.STATES:
        x, y = pos(s)
        r = rx(s)
        parts.append(f'<ellipse cx="{x}" cy="{y}" rx="{r}" ry="16" fill="#fff8dc" stroke="#333"/>')
        if s in lexer.ACCEPTING:
            parts.append(f'<ellipse cx="{x}" cy="{y}" rx="{r - 3}" ry="13" fill="none" stroke="#333"/>')
        parts.append(f'<text x="{x}" y="{y + 4}" text-anchor="middle" font-size="9">{s}</text>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def pipeline_svg() -> str:
    top = ["source .aql", "Lexer (DFA)", "LL(1) parser", "AST", "Semantic", "TAC", "Optimizer -O1"]
    native = ["x86-64 codegen", "Encoder", "PE writer", "prog.exe"]
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1010" height="265" font-family="Arial" font-size="12">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
             'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#333"/></marker></defs>']

    def box(x: float, y: float, text: str, fill: str = "#e8f0fe") -> None:
        parts.append(f'<rect x="{x}" y="{y}" width="120" height="38" rx="6" fill="{fill}" stroke="#333"/>')
        parts.append(f'<text x="{x + 60}" y="{y + 24}" text-anchor="middle">{esc(text)}</text>')

    def arrow(x1: float, y1: float, x2: float, y2: float) -> None:
        parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#333" marker-end="url(#a)"/>')

    for i, t in enumerate(top):
        box(10 + i * 142, 20, t)
        if i:
            arrow(10 + i * 142 - 22, 39, 10 + i * 142, 39)
    box(10 + 6 * 142, 110, "Interpreter (aql run)", "#e6f4ea")
    arrow(70 + 6 * 142, 58, 70 + 6 * 142, 110)
    for i, t in enumerate(native):
        x = 10 + (3 + i) * 142 - 142 * 3 + 142 * 2
        box(x, 190, t, "#fde8e8" if t != "prog.exe" else "#fff4d6")
        if i:
            arrow(x - 22, 209, x, 209)
    arrow(60 + 6 * 142, 58, 70 + 2 * 142, 190)
    parts.append('<text x="10" y="255" fill="#555">runtime/runtime.aql goes through the same pipeline '
                 'and is linked into both back ends</text>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


# ---------------- tables ----------------

def first_follow_table() -> str:
    g = grammar.aql_grammar()

    def fmt(s: set[str]) -> str:
        items = sorted(s, key=lambda x: (x in (grammar.EPS, grammar.END), x))
        return " ".join(f"`{x}`" if x not in ("|",) else "`\\|`" for x in items).replace("|>", "\\|>")
    rows = ["| Non-terminal | FIRST | FOLLOW |", "|---|---|---|"]
    for a in g.nonterminals:
        rows.append(f"| {a} | {fmt(g.first[a])} | {fmt(g.follow[a])} |")
    return "\n".join(rows)


def token_table() -> str:
    rows = ["| Token kind | Pattern (regular expression) | Example |", "|---|---|---|",
            "| `id` | `[A-Za-z_][A-Za-z0-9_]*` (not a keyword) | `position` |",
            "| keywords | the identifier pattern, matched against the keyword table | `if`, `train` |",
            "| `num` | `[0-9]+` or `[0-9]+\\.[0-9]+` | `60`, `2.5` |",
            '| `str` | `"` ( any char but `"` `\\` newline, or `\\"` `\\\\` `\\n` )* `"` | `"total:"` |',
            "| operators | `\\|> .. // == != <= >= = + - * / % @ < > ( ) [ ] { } , : .` | `\\|>` |",
            "| (skipped) | whitespace `[ \\t\\r\\n]+`, comments `#[^\\n]*` | |"]
    return "\n".join(rows)


def test_summary() -> str:
    suite = unittest.TestLoader().discover(os.path.join(ROOT, "tests"), top_level_dir=os.path.join(ROOT, "tests"))
    counts: dict[str, int] = {}

    def walk(s: unittest.TestSuite) -> None:
        for t in s:
            if isinstance(t, unittest.TestSuite):
                walk(t)
            else:
                mod = type(t).__module__
                counts[mod] = counts.get(mod, 0) + 1
    walk(suite)
    r = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests"], capture_output=True,
                       text=True, cwd=ROOT)
    tail = [line for line in r.stderr.strip().splitlines() if line.startswith("Ran") or line.strip() in ("OK",)
            or line.startswith("FAILED")]
    rows = ["| Test file | Tests |", "|---|---|"]
    rows += [f"| `tests/{m}.py` | {n} |" for m, n in sorted(counts.items())]
    rows.append(f"| **total** | **{sum(counts.values())}** |")
    return "\n".join(rows) + "\n\nResult of `python -m unittest discover -s tests`: " + " ".join(tail) + \
        "\n\n(test methods; many of them loop over dozens of programs as sub-tests)"


def asm_function(listing: str, name: str) -> str:
    out, on = [], False
    for line in listing.splitlines():
        if line.startswith(f"fn:{name}:"):
            on = True
        elif on and line.startswith("fn:"):
            break
        if on:
            out.append(line)
    return "\n".join(out)


# ---------------- the report ----------------

def main() -> None:
    write("dfa.svg", dfa_svg())
    write("pipeline.svg", pipeline_svg())

    slr = slr_generator.build()
    trace_ok, trace = slr_generator.parse(slr, lex("a + b * c")[0])
    write("appendix_slr.txt", slr_generator.format_tables(slr) + "\n")
    write("appendix_ll1_table.txt", grammar.format_ll1_table(grammar.aql_grammar()) + "\n")
    slr_text = slr_generator.format_tables(slr)
    first_states = slr_text.split("\nACTION")[0].split("\nI6:")[0]
    benchmark = read("report/benchmark.md") if os.path.exists(os.path.join(REPORT, "benchmark.md")) else \
        "(run `python tools/benchmark.py` to create report/benchmark.md)"
    benchmark = "\n".join(benchmark.splitlines()[1:])           # drop its title
    asm = aql("--asm", EXAMPLE)
    book = "initial = 10.0\nrate = 2.5\nposition = initial + rate * 60"
    exe_path = os.path.join("build", "phases.exe")
    aql("build", EXAMPLE)
    exe_out = subprocess.run([os.path.join(ROOT, exe_path)], capture_output=True, text=True).stdout.rstrip()
    g = grammar.aql_grammar()

    sections = [
        "# Aql — a compiler for a small numeric/ML language",
        "",
        "> **DRAFT generated by `python tools/make_report.py`.** Every table, trace and listing below is real "
        "compiler output. The explanatory text is a draft: rewrite it in your own words before handing in.",
        "",
        "## 1. Introduction",
        "",
        "Aql (Arabic عقل, \"mind\") is a small language for numeric and machine-learning style computation: ints, "
        "floats, vectors and matrices with checked shapes, and a built-in linear model that can be trained and "
        "used for prediction. The compiler is written by hand in Python (standard library only) and follows the "
        "textbook's phases. It has two back ends that share one front end and one intermediate representation:",
        "",
        "* `aql run` interprets the three-address code;",
        "* `aql build` produces a native Windows x64 `.exe` with our own x86-64 encoder and PE writer — no "
        "C compiler, assembler, linker or C library is used; the program imports only `kernel32.dll`.",
        "",
        "Both back ends must print byte-for-byte the same output for every program; the test suite checks this.",
        "",
        "![Compiler pipeline](pipeline.svg)",
        "",
        "Honest scope: Aql is much faster than Python for loops and function calls, but it does not try to beat "
        "NumPy's optimized matrix multiply (section 10).",
        "",
        "## 2. The language",
        "",
        "No statement terminators, no type annotations, Python-style variables, math-style functions "
        "`f(x) = expr`. Types are inferred: `int`, `float`, `bool`, `vector[n]`, `matrix[r,c]` and models. Shapes "
        "are checked at compile time (`matrix[3,4] @ matrix[5,2]` is a compile error). Functions are generic: each "
        "call with new argument types/shapes gets its own checked copy (specialization). Example programs:",
        "",
        "**fact.aql**", "", code(read("examples/fact.aql")), "",
        "**vectors.aql**", "", code(read("examples/vectors.aql")), "",
        "**linreg.aql**", "", code(read("examples/linreg.aql")), "",
        "## 3. Lexical analysis",
        "",
        "Tokens are described by regular expressions; the lexer is a hand-written DFA whose transition function "
        "is a table in `aqlc/lexer.py` (no `re` module). It uses the longest-match rule: it runs the automaton as "
        "far as possible, remembers the last accepting state, and cuts the token there. That is why `0..10` "
        "becomes `0` `..` `10` (after `0.` a digit is required, so it backs up) and `m.T` becomes `m` `.` `T`.",
        "",
        token_table(), "",
        "![Lexer DFA](dfa.svg)", "",
        "Every token carries its line and column. A bad character or an unterminated string is reported and "
        "the lexer continues, so all lexical errors are found in one run. Output of `--tokens` for the book "
        "example is in section 11.",
        "",
        "## 4. Syntax analysis (LL(1))",
        "",
        "### 4.1 Grammar",
        "",
        f"The grammar has {len(g.nonterminals)} non-terminals, {len(g.terminals)} terminals and "
        f"{len(g.productions)} productions. It is stored once, as data, in `aqlc/grammar.py`:",
        "",
        code(grammar.format_grammar(g)), "",
        "### 4.2 Removing left recursion and left factoring",
        "",
        "An LL(1) parser cannot use left-recursive rules such as `Add -> Add + Mul` (it would expand `Add` "
        "forever). The rule `A -> A α | β` is rewritten as `A -> β A'`, `A' -> α A' | ε`. Rules whose "
        "alternatives start with the same symbol are left-factored. The compiler performs these steps on the "
        "natural expression grammar and a test checks that the result is exactly the grammar above:",
        "",
        code(grammar.format_transformation()), "",
        "### 4.3 FIRST and FOLLOW",
        "",
        "Computed with the textbook fixed-point algorithms (`--first-follow`):",
        "",
        first_follow_table(), "",
        "### 4.4 Predictive parsing table",
        "",
        "`M[A, a]` is the production to use when `A` is on top of the stack and `a` is the next token. A cell "
        "with two productions would be a conflict; Aql's grammar has none "
        f"({len(g.conflicts())} conflicts). The full table is in `appendix_ll1_table.txt`; the first rows:",
        "",
        code("\n".join(grammar.format_ll1_table(g).splitlines()[:14])), "",
        "### 4.5 Parsing the book example",
        "",
        "The parser is table-driven with an explicit stack (no recursion). Trace for `position = initial + "
        "rate * 60` (`--trace`; stack top is on the right):",
        "",
        code("\n".join(aql_trace(book).splitlines()[:40]) + "\n..."), "",
        "### 4.6 Panic-mode error recovery",
        "",
        "On a syntax error the parser reports it, skips tokens until a synchronizing token "
        "(`if while for return model train }` or end of file), pops the stack back to the start-of-statement "
        "state and continues — so every syntax error in a file is reported in one run:",
        "",
        code(read("examples/errors/many_syntax.aql")), "",
        code(stderr_only("--tree", os.path.join("examples", "errors", "many_syntax.aql"))), "",
        "Each error is reported at the token where the parser got stuck: the missing operand after `+` on "
        "line 2 is only noticed at `if` on line 3.",
        "",
        "## 5. LR parsing: SLR(1)",
        "",
        "For comparison, `aqlc/slr_generator.py` builds an SLR(1) parser for the expression grammar in its "
        "natural left-recursive form — LR parsing handles left recursion directly, so no rewriting is needed. "
        f"Steps: augmented grammar, LR(0) items, closure, goto, the canonical collection ({len(slr.states)} "
        f"states), then ACTION/GOTO with reduce entries placed on FOLLOW sets. Conflicts: {len(slr.conflicts)}.",
        "",
        "First item sets (all states, ACTION and GOTO are in `appendix_slr.txt`):",
        "",
        code(first_states), "",
        f"Shift-reduce trace for `a + b * c` (accepted: {trace_ok}); the multiplication is reduced first, "
        "which is how the grammar encodes precedence:",
        "",
        code("\n".join(trace)), "",
        "LL(1) vs SLR(1): LL(1) decides which production to use *before* reading it (top-down), so the grammar "
        "must be rewritten; SLR(1) decides *after* seeing the whole right-hand side (bottom-up), so it accepts "
        "the natural grammar but needs much bigger tables.",
        "",
        "## 6. Semantic analysis",
        "",
        "* **Symbol table**: our own hash table with separate chaining (`aqlc/symtab.py`; no Python `dict`). "
        "Scopes: built-ins → global → one scope per specialized function; blocks do not create scopes.",
        "* **Types**: inferred. A variable keeps one type for life, except that a look-ahead rule makes it float "
        "if any assignment is float (`total = 0` … `total = total + 0.5`).",
        "* **Shapes**: every vector/matrix operation is checked at compile time.",
        "* **Specialization**: functions have no annotations; each distinct tuple of argument types gets its own "
        "checked copy, e.g. `double(vector[3]) -> vector[3]`.",
        "",
        "Symbol table for `fact.aql` (`--symbols`):",
        "",
        code(aql("--symbols", os.path.join("examples", "fact.aql"))), "",
        "Semantic errors are reported with file, line, column, the source line and a caret:",
        "",
        code(stderr_only("--symbols", os.path.join("examples", "errors", "shape_mismatch.aql"))), "",
        code(stderr_only("--symbols", os.path.join("examples", "errors", "types.aql"))), "",
        "## 7. Intermediate code and optimization",
        "",
        "The IR is three-address code (quadruples). Vector and matrix operations are single calls of routines in "
        "`runtime/runtime.aql`, which is itself written in Aql and compiled by the same compiler. Code is split "
        "into basic blocks at leaders (first instruction, labels, instructions after a jump).",
        "",
        "Book example without optimization (`--tac -O0`):",
        "",
        code(aql("--tac", "-O0", EXAMPLE)), "",
        "With `-O1` (constant propagation and folding inside basic blocks, dead-code elimination, copy merging). "
        "Because `initial` and `rate` are known constants, the whole expression folds to `160.0`:",
        "",
        code(aql("--tac", EXAMPLE)), "",
        "A program with loops and calls, `fact.aql` (`--tac`):",
        "",
        code(aql("--tac", os.path.join("examples", "fact.aql"))), "",
        "## 8. Back ends",
        "",
        "### 8.1 Interpreter",
        "",
        "`aqlc/interpreter.py` executes the TAC on a small machine: a flat heap of 8-byte cells (vectors and "
        "matrices are addresses), an explicit stack of call frames, and output only through `putc`. Integer and "
        "float arithmetic follow the CPU exactly (64-bit wrap-around, floor division, inf/nan) via `aqlc/arith.py`, "
        "which the optimizer's constant folding also uses.",
        "",
        "### 8.2 Native code",
        "",
        "* **Encoder** (`x64_encoder.py`): REX prefix, ModRM and SIB bytes, displacements and immediates, "
        "labels and jump fix-ups; RIP-relative references to data and the import table.",
        "* **Code generation** (`codegen_x64.py`): Windows x64 calling convention (arguments in RCX RDX R8 R9 / "
        "XMM0–3, 32-byte shadow space, 16-byte stack alignment). Values live in stack slots or, after linear-scan "
        "register allocation (`regalloc.py`), in the callee-saved registers RBX RSI RDI R12 R13.",
        "* **Linker** (`pe_writer.py`): writes the PE32+ file: DOS header and stub, COFF and optional headers, "
        "sections `.text .rdata .data .idata`, and the import table for `GetStdHandle`, `WriteFile`, "
        "`ExitProcess` and `VirtualAlloc`. The Windows loader fills in the real addresses at start-up.",
        "",
        "Machine code of the book example's `main` (`--asm`):",
        "",
        code(asm_function(asm, "main")), "",
        "## 9. Testing",
        "",
        "Every module has unit tests (standard library `unittest`). The most important test runs every example "
        "and a set of edge-case programs through the interpreter and as native `.exe` (with and without register "
        "allocation, at `-O0` and `-O1`) and requires identical output and exit codes. Golden outputs of the "
        "examples are stored in `tests/golden/`.",
        "",
        test_summary(), "",
        "## 10. Benchmark",
        "",
        benchmark, "",
        "Register allocation gave no measurable speed-up: each TAC instruction still moves its operands through "
        "scratch registers, so the allocator replaces `mov rax, [slot]` with `mov rax, rbx` — the same number of "
        "instructions — and a modern out-of-order CPU forwards recently stored stack values almost as fast as "
        "registers. The time goes into instruction count and into the latency of `idiv` and floating-point "
        "additions. Better instruction selection (operating on the allocated registers directly) would be the "
        "next step.",
        "",
        "## 11. Every phase for one program",
        "",
        "Source (`examples/phases.aql`, the textbook's running example):",
        "",
        code(read(EXAMPLE)), "",
        "**Tokens** (`--tokens`)", "", code(aql("--tokens", EXAMPLE)), "",
        "**Parse tree** (`--tree`)", "", code(aql("--tree", EXAMPLE)), "",
        "**AST** (`--ast`)", "", code(aql("--ast", EXAMPLE)), "",
        "**Symbol table** (`--symbols`)", "", code(aql("--symbols", EXAMPLE)), "",
        "**Three-address code** (`--tac -O0`, then `--tac`)", "", code(aql("--tac", "-O0", EXAMPLE)), "",
        code(aql("--tac", EXAMPLE)), "",
        "**Interpreter** (`python aql.py run examples/phases.aql`)", "", code(aql("run", EXAMPLE)), "",
        f"**Native** (`python aql.py build examples/phases.aql`, then `{exe_path}`)", "", code(exe_out), "",
        "## 12. Self-hosting: the compiler compiles itself",
        "",
        "The Python compiler is stage 0. Phase 8 added what a compiler needs to be written in Aql (byte "
        "strings, growable lists, records, file input/output, command-line arguments, bit operations, imports) "
        "and then rewrote every phase in Aql: `selfhost/` holds the lexer, the LL(1) parser, the AST, the "
        "symbol table and type checker, the three-address code generator, the optimizer (with exact "
        "decimal/float conversion on big numbers), the x86-64 encoder with linear-scan register allocation, "
        "and the PE writer. Each phase prints exactly what the Python phase prints, which the tests check "
        "byte for byte.",
        "",
        "`tools\\bootstrap.ps1` bootstraps it: stage 0 (Python) builds `build\\aqlc.exe` from "
        "`selfhost\\aqlc.aql`; that `aqlc.exe` builds its own source again, and the two files are identical. "
        "From then on `build\\aqlc.exe` is the official compiler; Python is only needed to build it the first "
        "time and for the interpreter (`run`) and the grammar listings.",
        "",
    ]
    write("report.md", "\n".join(sections))
    print("wrote report/report.md, report/dfa.svg, report/pipeline.svg, report/appendix_slr.txt, "
          "report/appendix_ll1_table.txt")


def aql_trace(source: str) -> str:
    path = os.path.join(ROOT, "build", "report_book.aql")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(source + "\n")
    return aql("--trace", path)


def stderr_only(*args: str) -> str:
    r = subprocess.run([sys.executable, "aql.py", *args], capture_output=True, text=True, encoding="utf-8", cwd=ROOT)
    return r.stderr.replace("\r\n", "\n").replace(ROOT + os.sep, "").rstrip()


if __name__ == "__main__":
    main()
