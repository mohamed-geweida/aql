"""Aql command-line entry point.

Phase 1 flags (each prints one front-end phase, for the report):
  --tokens       token list from the DFA lexer
  --grammar      the LL(1) grammar + left-recursion removal / left-factoring steps
  --first-follow FIRST and FOLLOW sets
  --ll1-table    LL(1) predictive parsing table and conflict report
  --tree         parse tree from the LL(1) parser
  --trace        LL(1) parser steps: stack | input | action
  --slr          SLR(1) item sets + ACTION/GOTO; with a file, an SLR parse of each assignment's expression
Phase 2 flags:
  --ast          abstract syntax tree
  --symbols      symbol table: every scope's hash buckets and entries
Semantic checks run whenever the file parses without errors.
Phase 3:
  python aql.py run file.aql     interpret the program (three-address code + runtime.aql)
  --tac          three-address code split into basic blocks; -O0 unoptimized, -O1 optimized (default);
                 -Ofast = -O1 plus fused multiply-add in the native matrix kernel (results not bit-exact)
Phase 4:
  python aql.py build file.aql   compile to a native Windows x64 program: build/file.exe
  --asm          machine-code listing (address, bytes, instruction) of the .exe
"""
from __future__ import annotations

import argparse
import sys

from aqlc import grammar, slr_generator
from aqlc.ast_nodes import build_ast, format_ast
from aqlc.sources import load_program
from aqlc.semantic import Analyzer
from aqlc import interpreter
from aqlc.ir import format_tac, generate, load_runtime
from aqlc.optimize import optimize
from aqlc.codegen_x64 import build_exe
import os
from aqlc.ll1_parser import Node, parse

FLAGS = ["tokens", "grammar", "first-follow", "ll1-table", "tree", "trace", "slr", "ast", "symbols", "tac", "asm"]
NEEDS_FILE = {"tokens", "tree", "trace", "ast", "symbols", "tac", "asm"}


def assignment_exprs(node: Node) -> list[Node]:
    """Expr nodes on the right of `id = Expr` statements, in source order."""
    found: list[Node] = []
    if node.symbol == "IdRest" and node.children and node.children[0].symbol == "=":
        found.append(node.children[1])
    for child in node.children:
        found += assignment_exprs(child)
    return found


def main(argv: list[str]) -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")   # the Windows console default (cp1252) has no ε or •

    ap = argparse.ArgumentParser(prog="aql", description="The Aql compiler.")
    for f in FLAGS:
        ap.add_argument(f"--{f}", action="store_true")
    ap.add_argument("-O", dest="opt", choices=["0", "1", "fast"], default="1",
                    help="-O0, -O1 (default), or -Ofast (-O1 + fused multiply-add kernels: not bit-exact)")
    ap.add_argument("words", nargs="*", metavar="[run] file.aql")
    args = ap.parse_intermixed_args(argv)            # allows `run -O0 file.aql`
    words = args.words
    command = words.pop(0) if words and words[0] in ("run", "build") else None
    if len(words) > 1 and command != "run":
        ap.error("give one .aql file")
    args.file = words[0] if words else None
    program_args = words[1:]                         # `aql run prog.aql a b`: a, b go to the program
    chosen = [f for f in FLAGS if getattr(args, f.replace("-", "_"))]
    if not chosen and not command:
        ap.error("choose a command (run) or at least one flag")
    if not args.file and (command or any(f in NEEDS_FILE for f in chosen)):
        ap.error("this flag needs a .aql file")

    g = grammar.aql_grammar()
    if "grammar" in chosen:
        print(grammar.format_grammar(g))
        print()
        print(grammar.format_transformation())
    if "first-follow" in chosen:
        print(grammar.format_first_follow(g))
    if "ll1-table" in chosen:
        print(grammar.format_ll1_table(g))
    slr = slr_generator.build() if "slr" in chosen else None
    if slr is not None:
        print(slr_generator.format_tables(slr))
    if not args.file:
        return 0

    # newline="" keeps CRLF as-is: the lexer itself treats \r as whitespace.
    tokens, errors, smap = load_program(args.file)     # the file plus everything it imports
    if "tokens" in chosen:
        print("line:col\tkind\tlexeme")
        for t in tokens:
            f, line = smap.locate(t.line)
            where = "" if f is smap.files[0] else f.path + ":"     # imported tokens name their file
            print(f"{where}{line}:{t.col}\t{t.kind}\t{t.lexeme!r}")
    steps: list[str] | None = [] if "trace" in chosen else None
    tree, syntax_errors = parse(tokens, steps)
    errors += syntax_errors
    if steps is not None:
        print(f"{'Stack':>60} | {'Input':<40} | Action")
        print("\n".join(steps))
    if "tree" in chosen:
        print(tree.format())
    if slr is not None and not errors:
        for expr in assignment_exprs(tree):
            toks = expr.leaves() + [tokens[-1]]
            print("\nSLR(1) parse of: " + " ".join(t.lexeme for t in toks[:-1]))
            print("\n".join(slr_generator.parse(slr, toks)[1]))
    tac = None
    if not errors:                       # semantic phase only after a clean lex + parse
        program, errors = build_ast(tree)
        if "ast" in chosen:
            print(format_ast(program))
        if not errors:
            analyzer = Analyzer(program, load_runtime(), smap.where)
            result = analyzer.run()
            errors = result.warnings + result.errors
            if "symbols" in chosen:
                print("\n\n".join(scope.format() for scope in result.scopes))
            if not result.errors and ("tac" in chosen or "asm" in chosen or command):
                tac = generate(program, analyzer, smap.real_line)
                if args.opt != "0":
                    optimize(tac)
                if "tac" in chosen:
                    print(format_tac(tac))

    for e in errors:
        print(smap.format(e), file=sys.stderr)
    count = sum(1 for e in errors if e.severity == "error")
    if count:
        print(f"{count} error(s)", file=sys.stderr)
        return 1
    if command == "run" and tac is not None:
        sys.stdout.flush()
        output, code = interpreter.run(tac, argv=program_args, program=args.file)
        sys.stdout.buffer.write(output)
        sys.stdout.flush()
        return code
    if (command == "build" or "asm" in chosen) and tac is not None:
        exe = os.path.join("build", os.path.splitext(os.path.basename(args.file))[0] + ".exe")
        os.makedirs("build", exist_ok=True)
        listing = build_exe(tac, exe, fast=args.opt == "fast")
        if "asm" in chosen:
            print(listing)
        if command == "build":
            print(f"wrote {exe}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
