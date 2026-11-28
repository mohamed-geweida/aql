# Aql

A small language for numeric and ML-style computation (Arabic عقل, "mind"), with a hand-written
compiler: a table-driven LL(1) front end, an interpreter, and a native Windows x64 backend that
writes its own machine code and `.exe` files — no gcc, LLVM or assembler.

Compiler Design course project.

## The official compiler: `build\aqlc.exe`

The compiler is written in Aql itself ([selfhost/](selfhost/)) and compiled by itself. Build it
once (about 25 seconds):

```
powershell -ExecutionPolicy Bypass -File tools\bootstrap.ps1
```

This is the bootstrap: the Python compiler (stage 0) builds `build\aqlc.exe` from
`selfhost\aqlc.aql`; then that `aqlc.exe` builds its own source again and the script checks that
the new file is byte-for-byte the same. Then:

```
build\aqlc.exe build examples\hello.aql          # -> build\hello.exe
build\aqlc.exe --tokens|--tree|--ast|--symbols|--tac|--asm [-O0|-O1] examples\hello.aql
```

## The Python compiler (stage 0)

It builds `aqlc.exe`, and it has what `aqlc.exe` does not: the interpreter (`run`) and the
grammar listings (`--grammar`, `--first-follow`, `--ll1-table`, `--trace`, `--slr`).

```
python aql.py run   examples/hello.aql
python aql.py build examples/hello.aql     # -> build/hello.exe (the same file aqlc.exe writes)
```

- Language spec: [docs/SPEC.md](docs/SPEC.md)
- Implementation plan: [docs/PLAN.md](docs/PLAN.md)
- Demo: `powershell -ExecutionPolicy Bypass -File tools\demo.ps1`
