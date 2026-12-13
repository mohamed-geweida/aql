# Aql — Implementation plan

Planned to finish by **14 Dec 2026**. Native backend covers everything
(no cut-off checkpoint). Tick items as they are done. A phase is done when all its acceptance checks pass.

| Phase | Dates | Goal | Status |
|---|---|---|---|
| 0 | 27 Nov | Project setup | done |
| 1 | 27–29 Nov | Front end: lexer, grammar tools, LL(1) parser, panic mode, SLR(1) | done |
| 2 | 30 Nov–3 Dec | Semantic analysis: AST, symbol table, types, shapes, specialization | done |
| 3 | 4–5 Dec | TAC, optimizer, runtime.aql, interpreter — **`aql run` works end to end** | done |
| 4 | 6–9 Dec | Native scalars: x86-64 encoder, PE writer, codegen | done |
| 5 | 10–11 Dec | Native memory, vectors, matrices, models | done |
| 6 | 12–13 Dec | Tests in both modes, benchmark vs Python, report | done |
| 7 | 14 Dec | Buffer, demo rehearsal | done |
| 8 | 27–28 Nov | Self-hosting: Aql compiles itself, Python retired | done |
| 9 | 28 Nov–14 Dec | Fast kernels, runtime sizes, datasets, built-in ML models up to CNNs | in progress |

---

## Phase 0 — Setup (27 Nov) ✅

- [x] Project folder, `CLAUDE.md`, `docs/SPEC.md`, `docs/PLAN.md`, examples, `.gitignore`
- [x] `git init` and first commit (from Windows)

---

## Phase 1 — Front end (27–29 Nov) ✅

### 1a. Lexer (`aqlc/tokens.py`, `aqlc/lexer.py`, `aqlc/errors.py`)
- [x] Token kinds and keyword table exactly as SPEC §4 "Lexical notes"
- [x] Hand-written DFA: explicit states + transition function (so the report can draw it)
- [x] Numbers: `digits` or `digits.digits` (so `0..10` → `0 .. 10`, `m.T` → `m . T`)
- [x] Longest match for `|>`, `..`, `//`, `==`, `!=`, `<=`, `>=`; `::` is two `:` tokens
- [x] Strings `"..."` (no escapes except `\"`, `\\`, `\n`); unterminated string = lexical error
- [x] `#` comments; line + column on every token; CRLF safe
- [x] Lexical errors reported (all of them), lexer continues after a bad character
- [x] CLI: `--tokens`
- [x] Tests: every token kind, `0..10`, `1.5`, `m.T`, `v[::2]`, comments, error positions

### 1b. Grammar tools (`aqlc/grammar.py`)
- [x] Grammar (SPEC §5) stored as data, one place only
- [x] Compute FIRST and FOLLOW (fixed-point algorithm); print as tables
- [x] Build LL(1) predictive parsing table; report any conflicting cell (non-terminal, terminal, both productions)
- [x] Assert: 45 non-terminals, zero conflicts
- [x] Also keep the *original* left-recursive expression grammar and show the left-recursion removal /
      left-factoring steps (for the report)
- [x] CLI: `--grammar`, `--first-follow`, `--ll1-table`
- [x] Tests: FIRST/FOLLOW of key non-terminals; a deliberately non-LL(1) grammar is rejected with the cell

### 1c. LL(1) parser + panic mode (`aqlc/ll1_parser.py`)
- [x] Table-driven predictive parser with explicit stack (not recursive descent)
- [x] Builds a parse tree; CLI `--tree` prints it indented
- [x] Optional `--trace` prints stack / input / action per step (table format)
- [x] Panic mode: on error, skip to a sync token (`if while for return model train }` or EOF), pop stack
      to a matching state, continue; report **every** syntax error
- [x] Tests: all examples parse; the running example `position = initial + rate * 60`; several errors in one file
      all reported with correct line:col

### 1d. SLR(1) generator (`aqlc/slr_generator.py`)
- [x] Runs on the expression grammar written with natural left recursion (SPEC §5 note)
- [x] Augmented grammar, LR(0) items, closure, goto, canonical collection
- [x] SLR(1) ACTION/GOTO table using FOLLOW; report shift/reduce or reduce/reduce conflicts
- [x] Shift-reduce driver that parses an expression and prints the trace
- [x] CLI: `--slr` (prints item sets + tables)
- [x] Tests: no conflicts on the expression grammar; parse trace for `a + b * c`

**Acceptance:** `--tokens`, `--tree`, `--first-follow`, `--ll1-table`, `--slr` all work on `examples/`;
multi-error file reports every syntax error; all Phase 1 tests pass.

---

## Phase 2 — Semantic analysis (30 Nov–3 Dec) ✅

### 2a. AST (`aqlc/ast_nodes.py`)
- [x] Dataclasses for every construct; parse tree → AST (drop the `...Rest` helper nodes)
- [x] Definitions vs calls: `f(x) = ...` must have plain identifiers as parameters
- [x] CLI: `--ast`

### 2b. Symbol table (`aqlc/symtab.py`)
- [x] Own hash table with separate chaining (no Python `dict` for the table itself); show bucket stats
- [x] Scopes: global + one per function (blocks do not create scopes); lookup walks outward
- [x] CLI: `--symbols` prints each scope's buckets and entries

### 2c. Types, shapes, rules (`aqlc/types.py`, `aqlc/semantic.py`)
- [x] Types: int, float, bool, vector[n], matrix[r,c], model
- [x] Variable typing "look ahead" rule: collect all assignments; any float → variable is float; other kind/shape change = error
- [x] Definite assignment check (assigned in only one `if` branch → error)
- [x] Functions read globals, never assign them (assignment inside makes a local)
- [x] Operators: `/` → float, `//` `%` ints only, int+float → float, comparisons → bool,
      `and or not` need bool, conditions must be bool
- [x] Shape rules (SPEC §4): `@` variants, element-wise ops need equal shapes, scalar broadcast,
      `.T`, reductions per column, indexing, slicing with literal bounds/steps, slice/element assignment
- [x] Constant indexes checked at compile time; literal ragged matrix = error
- [x] Per-call specialization: each distinct argument type/shape tuple → one checked copy; recursion
      infers return type from non-recursive returns; errors point at the call site
- [x] Models: `linear(n)`, `train` shapes (`matrix[k,n]`, `vector[k]`), `predict` both forms, `m.w`, `m.b`
- [x] `str` only inside `print`; `|>` target must be a function name
- [x] Typo warning for new variables close to existing names ("did you mean")
- [x] Semantic phase runs only if lexing/parsing had no errors
- [x] Tests: one passing and one failing program per rule (error text checked)

**Acceptance:** all valid examples pass checking; `examples/errors/*.aql` each produce their expected message.

---

## Phase 3 — IR, optimizer, interpreter (4–5 Dec) · code generation overview ✅

### 3a. TAC (`aqlc/ir.py`)
- [x] Quadruples `(op, arg1, arg2, result)`; temps `t1, t2…`; labels; `if_false x goto L`; `param`, `call f n`, `return`
- [x] Vector/matrix ops are single instructions that call runtime routines (`matmul`, `ew_add`, …) with shapes noted
- [x] One TAC function per specialized function; `main` for top level
- [x] Basic block construction (leaders) — printed for the report
- [x] CLI: `--tac` (the running example reads like the classic three-address code listing)

### 3b. Optimizer (`aqlc/optimize.py`)
- [x] Constant folding + constant propagation within basic blocks
- [x] Dead code elimination (unused temps, code after `return`, `if false` branches)
- [x] `-O0` / `-O1` (default `-O1`); `--tac -O0` vs `-O1` shows before/after
- [x] Tests: folding, propagation, DCE; optimized and unoptimized programs give identical output

### 3c. Runtime (`runtime/runtime.aql`)
- [x] Internal intrinsics (only callable from the runtime, prefixed `__`): `__alloc(n)`, `__putc(c)`, `__load`, `__store` — exact set decided here, recorded in SPEC
- [x] Printing: int, float with 6 decimals (correct rounding), `inf`, `nan`, `-`, strings, spaces between args, newline
- [x] Vector/matrix routines: element-wise ops, scalar broadcast, `@` (all variants), transpose, sum/mean/std (per column on matrices), slicing copies, bounds-check helper
- [x] Park–Miller RNG; `linear`, `train` (full-batch gradient descent, MSE), `predict`
- [x] Runtime errors: index out of range, int division/modulo by zero → `runtime error line N: ...`, exit code 1

### 3d. Interpreter (`aqlc/interpreter.py`)
- [x] Executes TAC (not the AST) including the compiled runtime
- [x] `aql run file.aql`
- [x] Golden tests: each `examples/*.aql` output saved to `tests/golden/*.out`

**Acceptance (milestone):** every example runs with `aql run` and matches its golden output.

---

## Phase 4 — Native scalars (6–9 Dec) ✅

### 4a. Encoder (`aqlc/x64_encoder.py`)
- [x] REX, ModRM, SIB, displacement, immediate encoding
- [x] Integer: `mov`, `lea`, `add`, `sub`, `imul`, `idiv`, `cqo`, `neg`, `cmp`, `test`, `setcc`, `movzx`, `jmp`, `jcc`, `call`, `ret`, `push`, `pop`
- [x] SSE2: `addsd`, `subsd`, `mulsd`, `divsd`, `sqrtsd`, `cvtsi2sd`, `cvttsd2si`, `ucomisd`; floats move as bit patterns with `movq` (instead of `movsd`), negation flips the sign bit with integer `xor` (instead of `xorpd`)
- [x] Labels + fix-ups (forward jumps); RIP-relative addressing for `.rdata` / `.data`
- [x] Tests: byte-exact encodings checked against known reference bytes

### 4b. PE writer (`aqlc/pe_writer.py`)
- [x] DOS header + stub, PE signature, COFF header, PE32+ optional header, data directories
- [x] Sections `.text`, `.rdata`, `.data`, `.idata`; alignment (file 0x200, section 0x1000)
- [x] Import table for `kernel32.dll`: `GetStdHandle`, `WriteFile`, `ExitProcess`, `VirtualAlloc`
- [x] First milestone: hand-built `.exe` that prints "hello" and exits 0 — **run on Windows**
- [x] `--asm` listing (address, bytes, mnemonic) for the report

### 4c. Codegen (`aqlc/codegen_x64.py`)
- [x] Stack frame per function; variables and temps in stack slots, fixed scratch registers (SPEC "Registers", changed 27 Nov)
- [x] Windows x64 ABI: 16-byte alignment, 32-byte shadow space, `RCX RDX R8 R9` / `XMM0–3`, return in `RAX`/`XMM0`
- [x] ints, floats, bools, short-circuit `and`/`or`, if/else if/while/for, calls, recursion
- [x] Runtime compiled to native too (printing works natively)
- [x] `aql build file.aql` → `build/file.exe`
- [x] Tests: scalar examples give identical output in both modes (run on Windows)

**Acceptance:** `hello`, `phases`, `fact`, scalar loop examples print identical output natively.

---

## Phase 5 — Native vectors, matrices, models (10–11 Dec) ✅

- [x] Heap via `VirtualAlloc` (bump allocator = the `__alloc` intrinsic, in the native startup code and the interpreter, same 64 MB limit); vector/matrix layout: header (rows, cols) + row-major floats
- [x] Native intrinsics `__alloc`, `__load`, `__store`, bounds-check calls with line numbers
- [x] Runtime matrix routines, slicing, `.T`, reductions, `train`/`predict` all compiled natively
- [x] Runtime errors natively: message to stdout + `ExitProcess(1)` (index, division by zero, out of memory, stack overflow)
- [x] Tests: every example identical in both modes

**Acceptance:** the full example set (including `linreg.aql`) matches golden outputs as `.exe`.

---

## Phase 6 — Tests, benchmark, report (12–13 Dec) ✅

- [x] `tests/test_both_modes.py`: run every example both ways, diff outputs
- [x] Benchmark: loop-heavy program in Aql (`.exe`) vs equivalent Python; also matmul vs NumPy (honest result)
- [x] Report (in `report/`): grammar + transformations, DFA diagram, FIRST/FOLLOW + LL(1) table,
      SLR(1) items/tables, every phase's output for one example, optimizer before/after, test results, benchmark
- [x] Stretch: linear-scan register allocation (`aqlc/regalloc.py`; measured: no speed-up, see report §10)

## Phase 7 — Buffer and demo (14 Dec) ✅

- [x] Demo script: `--tokens → --tree → --symbols → --tac → run → build → run .exe` on one example,
      then a shape error, then multi-error panic-mode output, then benchmark
- [x] Rehearse; fix anything left (`tools/demo.ps1 -NoPause` runs all 19 steps cleanly; fixed: PowerShell 5.1 error-stream noise, float constants shown in `--asm`)

---

## Phase 8 — Self-hosting (started 27 Nov)

Goal: the Aql compiler is written in Aql; the Python version (stage 0) is used once to bootstrap and
then retired. See SPEC §7 and §7a.

- [x] Design + agree language additions (SPEC §7a, agreed 27 Nov): shared lists/records, byte
      strings, records, bit functions, files/args/exit, 4 GB heap

### 8a. Strings (`str` as a real type) ✅
- [x] Semantic: `str` values anywhere; `len`, `s[i]`, `substr`, `+`, comparisons, `chr`, `str(x)`
- [x] Runtime layout + routines in `runtime.aql`; interpreter and native identical
- [x] Tests: one passing and one failing program per rule; both-modes programs

### 8b. Lists ✅
- [x] Semantic: `list[T]`, `list()` with look-ahead element type, non-number literals, `append`,
      `pop`, `len`, index read/write; shared-reference rule; identity `==`
- [x] Runtime: growable storage (capacity doubling) in `runtime.aql`
- [x] Tests (both modes)

### 8c. Records ✅
- [x] Grammar: keyword `record`, statement rule, field assignment `id . id = Expr`; recheck LL(1)
      (zero conflicts) and SLR; update the non-terminal count everywhere it is asserted
- [x] Semantic: field types by look-ahead, recursive records via lists, identity `==`
- [x] Runtime layout; tests (both modes)

### 8d. Bits, files, arguments, exit, memory ✅
- [x] `shl shr band bor bxor`; `read_file`, `write_file`, `args`, `exit`
- [x] Native: kernel32 `CreateFileA`, `ReadFile`, `CloseHandle`, `GetCommandLineA`
- [x] Heap: 4 GB reserved, committed in chunks; same limit in the interpreter
- [x] Decide and record what `print` shows for lists and records

### 8e. The compiler in Aql
- [x] `selfhost/lexer.aql` → tokenizes any `.aql` file, output identical to `--tokens` (plus lexical errors
      on standard output; tests/test_selfhost.py compares it with the Python lexer on every file)
- [x] `selfhost/parser.aql`: grammar text, FIRST/FOLLOW, LL(1) table and the predictive parser with
      panic mode, all in Aql; `aqlc --tree` prints exactly what `aql --tree` prints (plus errors)
- [x] Imports (SPEC §7a): `selfhost/aqlc.aql` is the driver; it imports `lexer.aql` and `parser.aql`
- [x] `selfhost/ast.aql`: parse tree -> AST; `aqlc --ast` prints exactly what `aql --ast` prints
- [x] `selfhost/types.aql`, `symtab.aql` (own hash table, scopes) and `semantic.aql` (types, shapes,
      specialization); `aqlc --symbols` identical, same semantic errors and warnings (every file and
      the whole semantic rule table). Runtime-only parts (intrinsics, expression types for TAC) come
      with the IR step. Found and fixed a Python-compiler bug on the way: with long mutual recursion
      the TAC generator could use a stale provisional function copy (`Analyzer.current`)
- [x] `selfhost/ir.aql`: `--tac -O0` identical to Python on every program, runtime routines included,
      and on the compiler's own source (~53,000 TAC lines). Found/fixed Python bug: recursive
      functions without `return` stayed provisional forever, so stale copies were used.
- [x] `selfhost/optimize.aql` (-O1) and `selfhost/floats.aql` (exact float(text), repr(x), sqrt,
      float -> int with a small big-number library): `--tac` identical at -O0 and -O1, also on the
      compiler's own source; long float literals now print exactly like Python
- [x] `selfhost/x64.aql` (encoder, linear-scan register allocation, code generation, linked
      rip addresses): `--asm` identical at -O0 and -O1 on every program and on the compiler's own
      source (~190,000 listing lines); the sign bit of folded nan constants is tracked like Python
- [x] `selfhost/pe.aql` (headers, import table, writing the .exe): `aqlc build` writes the same
      .exe as `aql build`, byte for byte, on every program; on the compiler's own source (joined
      into one file, imports removed) stage 2 == stage 1 already
- [x] `selfhost/sources.aql`: `import` in the Aql compiler (same tokens, errors with file and real
      line, runtime error lines, .exe as Python on programs with imports); new built-in
      `file_exists(path)` (SPEC §7a) so a missing import is a normal error
- [x] Bootstrap: stage 0 (Python) builds `aqlc.exe` from `selfhost/aqlc.aql`; that `aqlc.exe`
      builds itself into the same file (stage 1 == Python's build, stage 2 == stage 1), tested
- [x] `build\aqlc.exe`, built by itself, is the official compiler (agreed 28 Nov):
      `tools\bootstrap.ps1` builds it and checks stage 2 == stage 1; the demo and README use it;
      the Python compiler stays as stage 0 (and for `run` and the grammar listings)

---

## Phase 9 — Fast numerics, datasets, built-in models (28 Nov–14 Dec)

Decisions: SPEC §7b. Every feature goes into both compilers (`aqlc/` and `selfhost/`); each step
keeps interpreter == .exe (bit for bit, default mode), Python == Aql compiler, stage 2 == stage 1.
Cut line if late: 9e (CNN) moves after 14 Dec.

### 9a — Exact fast matrix kernel
- [x] Measure: start-up 5 ms, literals 2 ms, each 200x200 multiply 22 ms: the kernel is everything
- [x] VEX (AVX) and packed SSE2 encoding in `x64_encoder.py` and `selfhost/x64.aql`
- [x] Native kernel `rt_mmk` behind the new intrinsic `__mmk` (same summation order, no FMA), CPUID/XGETBV
      check, SSE2 fallback; 200x200: 22 ms -> 0.38 ms per multiply (NumPy ~0.4 ms), bit-identical
- [x] Threads (`CreateThread`, `WaitForSingleObject`) splitting block rows (up to 8, for r*k*c >= 2M);
      500x500: 3.0 ms (NumPy 1.5 ms)
- [x] `-Ofast`: FMA kernel (500x500: 2.45 ms), compared with a tolerance
- [x] Packed strings, 8 bytes per heap cell (agreed 28 Nov): the compiler building itself needed 4.0 GB
      of the 4 GB heap; now 1.9 GB, and faster
- [x] Tests (`tests/test_kernel.py`: AVX / SSE2 / threads == interpreter; -Ofast), both compilers
      byte-identical (also -Ofast), bootstrap, benchmark re-run

### 9b — Runtime sizes, data loading, math
- [x] `matrix[?, n]` / `vector[?]`; runtime shape checks where a size is unknown (only there: programs
      with known sizes compile to exactly the same code as before)
- [x] `read_csv`, `rows`, `cols`, `len(v)`, `exp log tanh abs sqrt`, `argmax`, `shuffle`, `accuracy`, `mse`
      (splitting = slicing, e.g. `x[0:120, :]`)
- [x] CSV numbers exact on the usual path (<= 15 digits, 10^+-22), math within 2 ulp of Python (tested)
- [x] `data/`: Iris and optical digits, both CC BY 4.0 (checked on UCI), attribution in `data/README.md`;
      `examples/iris.aql`; `tests/test_data.py`; both compilers byte-identical, bootstrap unchanged

### 9c — Model framework and classic models
- [x] `train m on x [, y]` with options in any order (`epochs alpha seed`; `batch` moves to 9d);
      grammar 48 non-terminals, LL(1) re-checked (0 conflicts)
- [x] `logistic`, `softmax`, `knn`, `kmeans`, `naive_bayes`, `tree` (+ `linear` unchanged); Iris: softmax and
      knn 1.0, naive_bayes 0.97, tree 0.93 on a 30-flower test; knn/naive_bayes/tree predictions equal to
      scikit-learn's; `examples/classify.aql`, `tests/test_models.py`; both compilers byte-identical

### 9d — Dense neural networks
- [x] `network(input(n), dense(k), relu, ..., softmax)` (no grammar change); `batch` and `optimizer sgd|adam`
      train options (two keywords; still 48 non-terminals, 0 conflicts); backprop, mini-batch SGD and Adam in
      `runtime.aql`; both compilers byte-identical
- [x] Gradient check (plain-Python reference vs finite differences, then Aql == reference to 1e-9), XOR,
      Iris 0.97, digits 0.96 (sgd) / 0.98 (adam) in 0.5 s; `examples/network.aql`, `tests/test_networks.py`
      (two-spirals left out: XOR already needs the hidden layer)

### 9e — Convolutional networks
- [x] `input(h, w, c)`, `conv(f, k)` (valid, stride 1), `maxpool(p)`, `flatten` (required before dense);
      im2col + col2im on the fast kernel; both compilers byte-identical
- [x] Gradient check and Aql == reference for conv/maxpool; digits CNN 0.99 (>= 0.97 tested);
      `examples/cnn.aql` on `data/digits_small.csv` (first 250 rows, so the interpreter runs it quickly)

### 9f — Benchmark, docs, demo
- [x] `tools/benchmark.py`: kernel 200/500/1000 (exact and `-Ofast`, per product by subtracting a run
      with none) vs NumPy: 0.8x / 0.5x / 0.44x NumPy's speed, `-Ofast` 10-25% faster; element-wise chain
      0.66x; whole-process training on digits vs `tools/bench_models_numpy.py`: dense net 0.17 s vs 0.36 s,
      CNN 2.40 s vs 2.15 s (accuracies 0.972 / 0.994 vs 0.964 / 0.986); results in `report/benchmark.md`
- [x] Element-wise operations: one loop per operator in `runtime.aql` (no call per element): 17 ms -> 9 ms
      for `a * b + a - b` at 1000x1000, same bits
- [x] Element-wise fusion (both compilers): a chain of two or more `+ - * /` / unary minus on arrays
      becomes one loop in the TAC (no temporaries; operands and `?`-shape checks first, in the same
      order); 9 ms -> 3.9 ms, NumPy 6.0 ms. `tests/test_fusion.py`: fused == separate, bit for bit, in
      both back ends; `tests/programs/fusion.aql` in the compiler byte-identity tests
- [x] Element-wise kernel `__ewk` (both compilers): `__ew`/`__ews` call it; the interpreter runs a Python
      loop, the .exe a native `rt_ewk` (AVX 4 at a time, the rest one at a time, 8 threads from
      131,072 elements). Same bits (each element one IEEE operation, operands in the same order).
      1000x1000 `a * b`: 2.8 ms -> 1.4 ms (NumPy 1.9 ms); `a * 2.0` 1.1 ms (NumPy 1.8 ms).
      `tests/test_kernel.py` (interpreter == AVX == one-at-a-time, nan/inf, threads). Fused chains stay
      scalar single-threaded loops (about as fast as three kernel calls, a third of the memory)
- [x] Faster `@` (both compilers): cache blocking (columns in panels of 256, t in slices of 128 so b's
      piece stays in L2; partial sums reloaded and continued in t order: same bits) and as many threads
      as logical processors (`GetSystemInfo`, up to 32; at least 2M multiply-adds per thread, so 200x200
      uses 4). 1000x1000 exact: 17 ms -> 9.5 ms, `-Ofast` 13.5 ms -> 7.6 ms, NumPy 7.3 ms; 200x200
      exact 0.31 ms, `-Ofast` 0.27 ms, NumPy 0.28 ms. Measured: one exact thread runs at the core's limit for separate multiply
      and add, so exact mode cannot pass BLAS's fused multiply-add on this CPU; `-Ofast` ties it.
      Tried and dropped (no gain here): 4x12 FMA blocks, packing b, dynamic row scheduling.
      Not done: a persistent thread pool (needs kernel32 event functions; Aql starts its threads per product)
- [x] README (machine learning, performance against NumPy, tests), demo steps for models, networks and the
      CNN (`tools/demo.ps1`)

---

## Phase 10 — IDE (13–14 Dec)

Decisions: SPEC §9.

- [x] `aqlc/symtab_views.py`: unordered, ordered, hash, binary tree + comparison counts; unit tests
- [x] `ide.py`: editor, open/save, error list, Run (with stop), Build .exe
- [x] Phase tabs: tokens, grammar tools, AST, TAC, assembly
- [x] Parse tree: outline + drawn diagram
- [x] Symbol table tab: the four tables side by side with lookup comparisons
- [x] Symbol table as a table: name, address, type, dimensions, declaration line, reference lines
