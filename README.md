# Aql

A small language for numeric and ML-style computation (Arabic عقل, "mind"), with a hand-written
compiler: a table-driven LL(1) front end, an interpreter, and a native Windows x64 backend that
writes its own machine code and `.exe` files — no gcc, LLVM or assembler.

Compiler Design course project.

```
python aql.py run   examples/hello.aql
python aql.py build examples/hello.aql     # -> build/hello.exe
```

- Language spec: [docs/SPEC.md](docs/SPEC.md)
- Implementation plan: [docs/PLAN.md](docs/PLAN.md)
