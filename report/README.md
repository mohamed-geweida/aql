# Report outline

1. Introduction: Aql, goals, honest scope
2. Language definition: examples, types, shape rules
3. Lexical analysis: token regexes, DFA diagram, lexical errors
4. Syntax analysis: grammar, left recursion removal + left factoring, FIRST/FOLLOW, LL(1) table,
   parse trace, panic-mode recovery
5. LR parsing: SLR(1) item sets, ACTION/GOTO, comparison with LL(1)
6. Semantic analysis: hash-table symbol table, scopes, type inference, shape checking, specialization
7. Intermediate code: three-address code, basic blocks, optimizer before/after
8. Back ends: interpreter; x86-64 encoding, calling convention, PE format
9. Testing: both-modes results
10. Benchmark vs Python (and honest NumPy comparison)
11. Every phase's output for one example program
12. Future work: bootstrapping — stage 0 (Python) compiles compiler.aql, then Aql compiles itself

## Generated material

    python tools/benchmark.py      # report/benchmark.md (Aql .exe vs Python vs NumPy)
    python tools/make_report.py    # report/report.md + dfa.svg, pipeline.svg, appendix_*.txt

`report.md` is a DRAFT: all tables, traces and listings are real compiler output, but the
explanations must be rewritten in the student's own words before handing in.
