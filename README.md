# Aql: a self-hosting compiler for a small numeric language

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![Platform: Windows x64](https://img.shields.io/badge/platform-Windows%20x64-0078D6?logo=windows&logoColor=white)
![Target: native x86-64](https://img.shields.io/badge/target-native%20x86--64%20PE32%2B-444444)
![Dependencies: none](https://img.shields.io/badge/dependencies-none-brightgreen)
![Self-hosting](https://img.shields.io/badge/compiler-self--hosting-blueviolet)
![Tests: 151](https://img.shields.io/badge/tests-151-success)

Write numeric and machine-learning programs in a small language, and compile them straight to
standalone Windows executables with no C toolchain involved.

**Aql** (Arabic **عقل**, "mind") is a small programming language for numeric and ML-style
computation — vectors, matrices, shape-checked linear algebra, CSV data and built-in machine
learning up to convolutional networks — with a compiler written entirely by hand. It turns `.aql` programs into **native Windows x64 `.exe`
files**, using its own x86-64 assembler and its own PE linker. It uses no gcc, LLVM, NASM, parser
generator or C runtime.

The compiler is **self-hosting**. It is written in Aql, and the official compiler
`build\aqlc.exe` was compiled by itself.

```text
python (stage 0) ──builds──▶ aqlc.exe ──builds itself──▶ aqlc.exe   (byte-for-byte identical)
```

Every phase uses a classic, well-documented algorithm, written from scratch and printable for
inspection: a DFA lexer, FIRST/FOLLOW sets, an LL(1) predictive parsing table with panic-mode
recovery, SLR(1) tables, hash-table symbol tables, three-address code and basic blocks.

---

## Contents

- [Highlights](#highlights)
- [Quick start](#quick-start)
- [A taste of Aql](#a-taste-of-aql)
- [The language at a glance](#the-language-at-a-glance)
- [How the compiler works](#how-the-compiler-works)
- [Self-hosting and the bootstrap](#self-hosting-and-the-bootstrap)
- [Command reference](#command-reference)
- [Performance](#performance)
- [Testing](#testing)
- [Project layout](#project-layout)
- [Documentation](#documentation)

---

## Highlights

- **Every part written by hand:**
  - a DFA lexer;
  - a table-driven LL(1) parser that reports every syntax error in a file (panic mode);
  - an SLR(1) table generator, for the report;
  - type and **shape checking** at compile time: `matrix[3,4] @ matrix[5,2]` is a compile error,
    not a crash.
- **Two back ends that print identical output:**
  - a three-address-code interpreter;
  - a native x86-64 code generator with linear-scan register allocation that follows the
    Windows x64 calling convention.
- **Its own assembler and linker.** It writes the machine-code bytes and the PE32+ `.exe` itself.
  The program imports only `kernel32.dll`.
- **An optimizer.** Constant folding and propagation, dead-code removal and copy merging. Float
  folding is exact: it prints the shortest decimal that reads back as the same number, and is
  tested against Python on thousands of values.
- **Self-hosting:**
  - about 6,500 lines of Aql in [`selfhost/`](selfhost/) rebuild the whole compiler;
  - each phase prints exactly what the Python compiler prints, checked byte for byte;
  - the compiler then rebuilds itself into an identical file.
- **Machine learning built in:**
  - `read_csv`, sizes known only at run time (`matrix[?, 4]`), math and data built-ins;
  - seven classic models (linear, logistic, softmax, kNN, k-means, naive Bayes, decision tree);
  - dense and convolutional networks trained with mini-batch SGD or Adam: a CNN reaches 0.99 on
    handwritten digits in 2.4 s;
  - a native matrix kernel (AVX, threads) that stays bit-identical to the interpreter.
- **No dependencies.** Python 3.11+ standard library only, on any Windows x64 machine.

## Quick start

**Requirements:** Windows 10/11 x64 and Python 3.11 or newer. No packages to install.

```powershell
git clone https://github.com/mohamed-geweida/aql.git
cd aql

# Build the official compiler (about 25 s): Python builds it, then it rebuilds itself
powershell -ExecutionPolicy Bypass -File tools\bootstrap.ps1

# Compile and run a program
build\aqlc.exe build examples\hello.aql
build\hello.exe
```

```text
hello from Aql
3 3.500000 3 2
```

To run a program without compiling it, use the interpreter in the Python compiler:

```powershell
python aql.py run examples\hello.aql
```

## The IDE

```powershell
python ide.py examples\linreg.aql
```

A window with an editor, error list, Run, Stop and Build .exe, and one tab per compiler phase: tokens,
grammar tools, parse tree (outline and diagram), AST, symbol tables, three-address code and assembly.
The symbol table tab shows name, address, type, dimensions, declaration line and reference lines, in any
of four organizations (unordered list, ordered list, hash table, binary search tree).

![The Aql IDE after running a linear regression: output below, symbol table (hash organization) on the right](docs/screenshots/ide-overview.png)

Compile errors are listed with file, line and column, and the offending line is highlighted in the editor:

![The Aql IDE showing a matrix shape error on line 4](docs/screenshots/ide-errors.png)

## A taste of Aql

**Vectors and matrices, with shapes known at compile time** ([`examples/vectors.aql`](examples/vectors.aql)):

```text
double(v) = v * 2
w = [1, 2, 3]
m = [[1, 2, 3], [4, 5, 6]]
print(m @ w)                        # [14.000000, 32.000000]
print(m.T)                          # [[1.000000, 4.000000], [2.000000, 5.000000], [3.000000, 6.000000]]
print(w[-1], w[::-1], w[1:])        # 3.000000 [3.000000, 2.000000, 1.000000] [2.000000, 3.000000]
print(w |> double |> mean)          # 4.000000
```

**A linear model trained by gradient descent** ([`examples/linreg.aql`](examples/linreg.aql)):

```text
x = [[1, 2], [2, 1], [3, 4], [4, 3], [5, 5]]
y = [9, 8, 19, 18, 26]
model lr = linear(2)
train lr on x, y epochs 2000 alpha 0.01 seed 42
print("weights:", lr.w)
print("predict:", predict lr on [6, 6])
```

```text
weights: [2.000063, 3.000063]
predict: 31.000305
```

**A convolutional network on handwritten digits** ([`examples/cnn.aql`](examples/cnn.aql); more in
[`examples/classify.aql`](examples/classify.aql) and [`examples/network.aql`](examples/network.aql)):

```text
data = read_csv("data/digits_small.csv")    # 8 x 8 images, one per row, label last
images = data[:, 0:64] / 16.0
digits = data[:, 64]
model cnn = network(input(8, 8, 1), conv(4, 3), relu, maxpool(2), flatten, dense(10), softmax)
train cnn on images[0:200, :], digits[0:200] epochs 4 alpha 0.01 batch 16 optimizer adam seed 1
print("test accuracy:", accuracy(predict cnn on images[200:, :], digits[200:]))
```

**Errors point at the exact spot** ([`examples/errors/shape_mismatch.aql`](examples/errors/shape_mismatch.aql)):

```text
examples/errors/shape_mismatch.aql:4:7: error: cannot multiply matrix[3,4] @ matrix[5,2] (4 != 5)
c = a @ b
      ^
```

## The language at a glance

| Area | What Aql has |
|---|---|
| Types | `int` (64-bit), `float`, `bool`, `vector[n]`, `matrix[r,c]` (a size may be `?`), byte strings, growable lists, records, `model`. All inferred: no type annotations |
| Functions | `f(x) = x * 2` or a block. Recursion is allowed, and each call gets a copy specialized to its argument types |
| Control flow | `if / else if / else`, `while`, `for i in 0..n`, `return` |
| Linear algebra | `@`, `.T`, element-wise `+ - * /`, slicing `m[:, 1]`, `w[::-1]`, `sum mean std dot normalize minmax` |
| Machine learning | `model m = linear(n)` / `logistic(n)` / `softmax(n, classes)` / `knn(k)` / `kmeans(k)` / `naive_bayes()` / `tree(depth)`; `network(input(64), dense(32), relu, dense(10), softmax)`, `network(input(8, 8, 1), conv(16, 3), relu, maxpool(2), flatten, dense(10), softmax)`; `train m on x, y epochs E alpha A seed S batch B optimizer adam` (options in any order); `predict m on x`; `accuracy`, `mse`, `argmax`, `shuffle` |
| Datasets | `read_csv("data/iris.csv")` gives a `matrix[?,?]`: sizes known only at run time are written `?` and checked when the program runs |
| Math | `exp log tanh abs sqrt` on numbers, or element by element on vectors and matrices |
| Pipelines | `w \|> double \|> mean` |
| Data | `record Point(x, y)`, `list()`, `append`, `pop`, `len`, strings with `substr`, `chr`, `str` |
| System | `read_file`, `write_file`, `file_exists`, `args()`, `exit`, bit functions `shl shr band bor bxor` |
| Modules | `import "lib.aql"`. Each file is included once, and errors name the right file and line |

No semicolons, and newlines don't matter. The full grammar (LL(1), 48 non-terminals, no conflicts)
and every design decision are in [`docs/SPEC.md`](docs/SPEC.md).

## How the compiler works

```mermaid
flowchart LR
    A[".aql source<br/>+ imports"] --> B["DFA lexer"]
    B --> C["LL(1) parser<br/>panic mode"]
    C --> D["AST"]
    D --> E["Semantic analysis<br/>types · shapes · symbol tables"]
    E --> F["Three-address code"]
    F --> G["Optimizer (-O1)"]
    G --> H["Interpreter<br/>(aql run)"]
    G --> I["x86-64 codegen<br/>linear-scan registers"]
    I --> J["Own assembler"]
    J --> K["Own PE32+ linker"]
    K --> L[".exe"]
```

| Phase | Python (stage 0) | Aql (official) |
|---|---|---|
| Lexer: a hand-written DFA with line and column numbers | `aqlc/lexer.py` | `selfhost/lexer.aql` |
| Grammar, FIRST/FOLLOW, LL(1) table, conflict check | `aqlc/grammar.py` | `selfhost/parser.aql` |
| Predictive parser with panic-mode recovery | `aqlc/ll1_parser.py` | `selfhost/parser.aql` |
| LR(0) items, closure/goto, SLR(1) tables | `aqlc/slr_generator.py` | — (report only) |
| Symbol table: own hash table with chaining | `aqlc/symtab.py` | `selfhost/symtab.aql` |
| Type and shape inference, per-call specialization | `aqlc/semantic.py` | `selfhost/semantic.aql` |
| Three-address code (quadruples), basic blocks | `aqlc/ir.py` | `selfhost/ir.aql` |
| Optimizer with exact float folding | `aqlc/optimize.py` | `selfhost/optimize.aql`, `floats.aql` |
| x86-64 encoder, linear-scan allocation, code generator | `aqlc/x64_encoder.py`, `regalloc.py`, `codegen_x64.py` | `selfhost/x64.aql` |
| PE32+ linker (imports only `kernel32.dll`) | `aqlc/pe_writer.py` | `selfhost/pe.aql` |

The runtime library (printing, matrix operations, training, random numbers) is itself written in
Aql: [`runtime/runtime.aql`](runtime/runtime.aql).

## Self-hosting and the bootstrap

[`tools/bootstrap.ps1`](tools/bootstrap.ps1) builds the official compiler:

1. **Stage 0:** the Python compiler builds `build\aqlc.exe` from [`selfhost/aqlc.aql`](selfhost/aqlc.aql)
   and the 12 files it imports.
2. **Stage 1:** that `aqlc.exe` (run from a copy, because Windows won't let a running `.exe`
   overwrite itself) builds the same source again.
3. The script compares the two files. They are **byte-for-byte identical**, so the compiler
   reproduces itself exactly.

The test suite goes further. For every example and test program, the Aql compiler must give the
same tokens, parse tree, AST, symbol table, three-address code (at `-O0` and `-O1`), machine-code
listing and `.exe` bytes as the Python compiler. It checks the same for the compiler's own source,
about 190,000 lines of machine-code listing.

What still needs Python: the interpreter (`run`), the grammar listings (`--grammar`,
`--first-follow`, `--ll1-table`, `--trace`, `--slr`), and building `aqlc.exe` the first time.

## Command reference

**Official compiler** (`build\aqlc.exe`):

```text
aqlc build [-O0|-O1|-Ofast] prog.aql   compile to build\prog.exe (the build folder must exist);
                                       -Ofast: fused multiply-add in @ (faster, not bit-exact)
aqlc --tokens  prog.aql            token list
aqlc --tree    prog.aql            LL(1) parse tree and all syntax errors
aqlc --ast     prog.aql            abstract syntax tree
aqlc --symbols prog.aql            every scope's hash buckets, then warnings and errors
aqlc --tac     [-O0|-O1] prog.aql  three-address code in basic blocks (-O1 = optimized, default)
aqlc --asm     [-O0|-O1] prog.aql  machine-code listing: address, bytes, instruction
```

**Python compiler** (`python aql.py`): the same flags, plus:

```text
python aql.py run prog.aql [args]   interpret the program
python aql.py --grammar             grammar + left-recursion removal and left-factoring steps
python aql.py --first-follow        FIRST and FOLLOW sets
python aql.py --ll1-table           predictive parsing table and conflict report
python aql.py --trace prog.aql      parser steps: stack | input | action
python aql.py --slr [prog.aql]      LR(0) item sets, SLR(1) ACTION/GOTO tables
```

## Performance

Full results and method: [`report/benchmark.md`](report/benchmark.md); re-run them with
`python tools/benchmark.py` (about a minute; NumPy is optional and used only there). Numbers below
are from one Intel laptop (20 threads), whole process, best of 3; they vary by about 15% between runs.

**Against plain Python** (the same program in CPython 3.11):

| Workload | Aql `.exe` | Python | Speed-up |
|---|---|---|---|
| Loops, 20 million iterations | 0.055 s | 1.442 s | **26×** |
| Recursion, `fib(30)` | 0.014 s | 0.147 s | **11×** |
| Matrix multiply 200×200, 10 times | 0.011 s | 5.727 s | **500×** |

**Against NumPy** (OpenBLAS, all cores). Aql's `@` runs a native kernel: AVX on 4×8 blocks, threads for
big products, and every element summed in the same order as the interpreter, so results stay
bit-identical. `-Ofast` allows fused multiply-add (not bit-exact).

| One `a @ b` | Aql (exact) | Aql `-Ofast` | NumPy |
|---|---|---|---|
| 200×200 | 0.31 ms | **0.27 ms** | 0.28 ms |
| 500×500 | 2.4 ms | 2.1 ms | 1.4 ms |
| 1000×1000 | 9.5 ms | 7.6 ms | 7.3 ms |

| Whole program: train on 1,300 digits, test on 497 | Aql `.exe` | Python + NumPy |
|---|---|---|
| Dense network 64-32-10, 30 epochs (Adam) | **0.17 s** (0.972) | 0.36 s (0.964) |
| CNN conv16-conv16-pool-dense10, 40 epochs (Adam) | 2.40 s (0.994) | 2.15 s (0.986) |

| Element-wise, 1000×1000 | Aql `.exe` | NumPy |
|---|---|---|
| `a * b` | **1.4 ms** | 1.9 ms |
| `a * 2.0` | **1.1 ms** | 1.8 ms |
| `a * b + a - b` | **3.9 ms** (one fused loop) | 6.2 ms (three passes) |

Honestly: on large matrix products NumPy's BLAS is still ahead in exact mode (about 1.3× at
1000×1000) and `-Ofast` is about even with it. The products use cache blocking and as many threads as
the machine has, and one exact thread already runs at the core's limit for separate multiply and add,
which is what bit-identical results require (BLAS uses fused multiply-add). Element-wise operations are
faster in Aql: a single one runs a native kernel (AVX, and 8 threads for big arrays), and a chain
compiles to one loop with one result array. Both give exactly the interpreter's bits. Aql also wins
whole programs of small and medium size, because it has no interpreter to start or library to import
(an Aql `.exe` starts in 5 ms, a NumPy script in about 0.3 s). On the CNN the two are about even.

## Testing

```powershell
python -m unittest discover -s tests -v
```

151 tests cover:
- every phase, through table-driven rule tests for the semantic checks;
- the interpreter and the `.exe` printing the same output (with and without register allocation);
- programs with imports, data files and `?` sizes;
- the float conversions and the math functions;
- the models: knn, naive Bayes and the tree give exactly scikit-learn's predictions on Iris;
- the networks: a plain-Python reference whose gradients are checked against finite differences,
  and Aql's trained networks equal to it within 1e-9;
- the self-hosted compiler against the Python compiler at every phase;
- the bootstrap: stage 2 must equal stage 1.

The full run takes about 10 minutes.

A guided demo of the whole pipeline (with pauses for explaining each step):

```powershell
powershell -ExecutionPolicy Bypass -File tools\demo.ps1 [-NoPause] [-RunBenchmark]
```

## Project layout

```text
aql.py               command line of the Python compiler (stage 0)
aqlc/                the Python compiler, one module per phase
selfhost/            the compiler written in Aql; aqlc.aql is the driver
runtime/runtime.aql  the runtime library, written in Aql
examples/            example programs (also test inputs); examples/errors/ shows diagnostics
data/                Iris and handwritten digits (CC BY 4.0, see data/README.md)
tests/               unittest suites and golden outputs
tools/               bootstrap.ps1, demo.ps1, benchmark.py (+ bench_models_numpy.py), make_report.py
docs/                SPEC.md (language and decisions), PLAN.md (phased plan)
report/              technical report, generated from the real compiler output
build/               generated files (git-ignored)
```

## Documentation

- [`docs/SPEC.md`](docs/SPEC.md): the language, its grammar and every agreed design decision.
- [`docs/PLAN.md`](docs/PLAN.md): the phased implementation plan and checklists.
- [`report/report.md`](report/report.md): a technical write-up of every phase. Every table, trace and listing in it
  comes from the real compiler (`python tools/make_report.py`).

## Design rules

- No existing compiler, assembler or linker as a back end. No parser or lexer generators.
- Python standard library only. The generated `.exe` imports only `kernel32.dll` and has no C runtime.
- The interpreter and the native `.exe` must print identical output. Any difference is a bug.
- Windows paths and CRLF line endings both work.

