# Aql — Claude Code project guide

Aql (Arabic عقل, "mind") is a small language for numeric and ML-style computation, with a
hand-written compiler in Python. University Compiler Design course project, solo, due ~14 Dec 2026.

- Full language spec and every agreed decision: `docs/SPEC.md` (source of truth)
- Phased implementation plan with checklists: `docs/PLAN.md` (find the current phase here)
- Example programs used as test inputs: `examples/`

## How to work on this project

1. **Read `docs/PLAN.md` first.** Work only on the current phase (the first one not marked done).
   Tick checklist items in `docs/PLAN.md` as you finish them.
2. **Never change a design decision silently.** If something in `docs/SPEC.md` is missing, ambiguous or
   turns out not to work, stop and ask the student (use multiple-choice questions, batched, with a
   recommended option first). After agreement, update `docs/SPEC.md`.
3. **Explain in plain language.** The student is learning; avoid jargon or define it.
4. **Mirror the textbook.** Each phase maps to a chapter (see SPEC §8). Prefer the textbook's
   algorithms and terminology (FIRST/FOLLOW, predictive parsing table, panic mode, LR(0) items,
   closure/goto, three-address code, basic blocks).
5. **Small, tested steps.** Every module gets unit tests before moving on.

## Long-term goal: self-hosting

This Python compiler is **stage 0**. After the course deadline the compiler will be rewritten in Aql
and bootstrapped (PLAN Phase 8). Write the Python code so it can be translated later: plain loops,
explicit tables and data structures, no clever Python-only tricks.

## Hard constraints (never break these)

- No gcc, clang, LLVM, NASM or any existing compiler/assembler/linker as a backend.
- No parser generators or lexer libraries (no lex/yacc/ANTLR/PLY/re-based tokenizer shortcuts for the
  main lexer — the lexer is a hand-written DFA). Python's `re` may be used in tests/tools only.
- Python 3.11+, **standard library only** (no pip dependencies) so it runs on any Windows machine.
- The native backend writes its own x86-64 machine code and its own PE `.exe`, importing only
  `kernel32.dll` (`WriteFile`, `GetStdHandle`, `ExitProcess`, `VirtualAlloc`; Phase 8 adds `CreateFileA`,
  `ReadFile`, `CloseHandle`, `GetCommandLineA`). No C runtime.
- The interpreter (`aql run`) and the native `.exe` (`aql build`) must print **identical output**
  for every example. Any difference is a bug.

## Layout

```
aql.py                 CLI entry point
ide.py                 tkinter IDE (SPEC §9); symbol table views in aqlc/symtab_views.py
aqlc/                  the compiler package
  lexer.py             hand-written DFA lexer (tokens with line + column)
  tokens.py            token kinds and keyword table
  grammar.py           grammar as data, FIRST/FOLLOW, LL(1) table, conflict report
  ll1_parser.py        table-driven predictive parser + panic-mode recovery -> parse tree
  slr_generator.py     LR(0) items, closure, goto, SLR(1) ACTION/GOTO tables
  ast_nodes.py         AST classes; parse tree -> AST
  symtab.py            own hash table with chaining, scoped symbol table
  types.py             Int, Float, Bool, Vector(n), Matrix(r, c), Model
  semantic.py          type inference, shape checking, per-call specialization
  errors.py            diagnostics: file:line:col + source line + caret
  sources.py           loads a program and its imports (virtual line numbers per file)
  ir.py                three-address code (quadruples), basic blocks
  arith.py             exact int/float arithmetic shared by interpreter and optimizer
  optimize.py          constant folding + propagation, dead code elimination (-O1)
  interpreter.py       runs TAC
  x64_encoder.py       x86-64 instruction encoder (our assembler)
  codegen_x64.py       TAC -> x86-64, Windows x64 calling convention
  regalloc.py          liveness + linear-scan register allocation (Phase 6 stretch)
  pe_writer.py         PE32+ .exe writer (our linker)
runtime/runtime.aql    runtime written in Aql (printing, matrix ops, train, RNG)
selfhost/             the compiler rewritten in Aql (Phase 8e): aqlc.aql (driver: --tokens --tree --ast --symbols --tac --asm build [-O0|-O1])
                       imports lexer, parser, floats, ast, sources, types, symtab, semantic, ir, optimize, x64, pe
examples/              .aql programs (also test inputs)
tests/                 unittest suites; tests/golden/ holds expected outputs
tools/                 benchmark.py, make_report.py (report material)
docs/                  SPEC.md, PLAN.md
report/                course report material
build/                 generated .exe files (git-ignored)
```

## Commands

```
python aql.py run   examples/hello.aql          # interpret
python aql.py build examples/hello.aql          # -> build/hello.exe
python aql.py --tokens|--grammar|--first-follow|--ll1-table|--tree|--trace|--slr|--ast|--symbols|--tac|--asm [-O0|-O1] file.aql
python -m unittest discover -s tests -v         # all tests
powershell -ExecutionPolicy Bypass -File tools\bootstrap.ps1   # official compiler build\aqlc.exe:
                                                # stage 0 (Python) builds it, it rebuilds itself, files compared
build\aqlc.exe build|--tokens|--tree|--ast|--symbols|--tac|--asm [-O0|-O1] file.aql   # the official compiler
powershell -ExecutionPolicy Bypass -File tools\demo.ps1 [-NoPause] [-RunBenchmark]   # the demo
python tools/benchmark.py; python tools/make_report.py   # report material
```

(Flags appear as their phase is implemented.)

## Code conventions

- Type hints everywhere; dataclasses for tokens, AST nodes, TAC instructions.
- Every error goes through `errors.py` (`Diagnostic(kind, message, line, col)`); kinds are
  `lexical`, `syntax`, `semantic`, `runtime`. Message format:
  `prog.aql:7:7: error: cannot multiply matrix[3,4] @ matrix[5,2] (4 != 5)` + source line + `^`.
- Keep printing of each phase's output (tables, trees, TAC) readable: it goes straight into the report.
- Windows paths and CRLF line endings must both work.
