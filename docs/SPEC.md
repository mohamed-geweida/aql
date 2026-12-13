# Aql — Language and compiler specification

Source of truth for every agreed design decision (agreed 26–27 Nov 2026). A decision changes
only by agreement; after agreement, update this file.

## 1. Context

- A compiler written from scratch, where every phase uses a classic, well-documented algorithm
  and can print its work: regex/DFA lexing, panic-mode error recovery, hash-table symbol tables
  with scopes, left-recursion removal and left factoring, FIRST/FOLLOW, LL(1) predictive
  parsing, LR(0) items and SLR(1) tables, three-address code, an assembler and a linker.
- Runs on Windows (no WSL/gcc/clang/NASM assumed).

## 2. Vision and hard constraints

A small DSL for numeric and ML-style computation with a real hand-written compiler and two back
ends sharing one front end and IR: interpreter (`aql run`) and native Windows x64 `.exe` (`aql build`).
Faster than Python for loops/scalar code; not faster than NumPy/BLAS on big matrix multiply (say so).

1. No gcc, clang, LLVM or any existing compiler as backend.
2. Hand-written front end (no lex/yacc/ANTLR/PLY).
3. Compiler written in Python (stdlib only).
4. `python aql.py build prog.aql` → `prog.exe` on Windows.
5. No statement terminators; newlines not significant.

## 3. Decisions

| Area | Decision |
|---|---|
| Back ends | Interpreter + native Windows x64 `.exe`, one front end and IR. Not a JIT. |
| Native independence | Own x86-64 encoder and PE writer; imports only `kernel32.dll`; no C library. |
| Native scope | Everything native: scalars, functions, recursion, vectors, matrices, train, predict. No cut-off. |
| Runtime | Written in Aql (`runtime/runtime.aql`), compiled by our compiler; both back ends run it. |
| Parser | LL(1) table-driven predictive parser + SLR(1) table generator. |
| Terminators | None. Safe because no statement starts with `(`, `[`, `-`, `not` or a literal. |
| Variables | Python style, no `let`. Typo warning: `'totl' is a new variable; did you mean 'total'?` |
| Functions | Math style `f(x) = expr` or `f(x) = { ... return ... }`. No annotations. |
| Function placement | Definitions at top level only (not in blocks or other functions). All function names are collected first, so a function may be called before its definition; mutual recursion works. (agreed 27 Nov) |
| Globals in functions | A global read inside a function must be definitely assigned at every call site of that function (checked per specialized call). (agreed 27 Nov) |
| Returns | A block function without `return` has no value: it may only be called as a statement. All returns of a function must agree (int with float → float); returning on only some paths = error. (agreed 27 Nov) |
| Phase 2 defaults | (agreed 27 Nov) 1. `[a, b]` of equal-length vector values = matrix. 2. Empty `[]` literal = error. Zero-length slices are allowed and give `vector[0]` / `matrix[0,c]`, so recursion on `v[1:]` stops at size 0 (changed 27 Nov; later phases must handle empty vectors). 3. At most 50 specializations per function. 4. `linear(n)`: `n` is an int literal. 5. `model` only at top level; same model twice = error. 6. Element/slice assignment to a global inside a function = error. 7. Assigning to a built-in or function name = error. 8. `== !=` on two numbers or two bools; `< > <= >=` on numbers; no vector/matrix comparison. 9. Unary `-` is element-wise on vectors/matrices. 10. Typo warning: new name of 4+ chars at edit distance 1 from a name already in scope; printed as `warning:`, exit code unchanged. ALL_CAPS names (constants such as `S_LE`) never warn (agreed 27 Nov, Phase 8e). 11. `for` bounds must be int; loop variable is int. |
| Generics | Per-call specialization (monomorphization), one copy per argument type/shape tuple. |
| Recursion | Allowed; return type inferred from non-recursive returns. |
| Types | `int` (64-bit), `float` (64-bit double), `bool`, `vector[n]`, `matrix[r,c]`, model. |
| Division | `/` always float (`7 / 2` = 3.5); `//` integer division; `%` int remainder, Python sign rule (`-7 % 3` = 2). |
| Mixing | int with float → float. |
| Int→float variables | Look-ahead: if any assignment to a variable is float, it is float throughout (`total = 0` stores 0.0). Only int→float; number↔vector or size change = error. |
| Bool | `true false and or not`. Conditions must be bool; bools are not numbers; `and`/`or` short-circuit. |
| Annotations | None (`x: float = 5` removed). |
| Vector elements | Always float. |
| Vectors vs matrices | Vectors are 1-D. `m @ v` → vector, `v @ m` → vector, `v @ w` → float (dot). `v.T` is an error. |
| Element-wise | `+ - * /` on equal shapes; unequal = compile error. |
| Broadcasting | Scalar with anything only; vector with matrix = error. |
| Transpose | `m.T` → `matrix[c,r]`. |
| Reductions | `sum mean std`: vector → scalar; `matrix[r,c]` → `vector[c]` (per column). |
| Indexing | 0-based; `m[i, j]` element, `m[i]` row (vector). |
| Slicing | NumPy style with `:`: omitted bounds, negative indexes, steps; bounds/steps must be number literals; step 0 = error; slices are copies. |
| Assign into | `v[0] = 5`, `m[1, 2] = 0`, `v[0:2] = [1, 2]`, `m[:, 0] = v`; shapes checked. |
| Bounds | Constant indexes checked at compile time; variable indexes at runtime. |
| Ranges | `for i in 0..10` → 0..9. |
| Models | `linear(n)`: n input features. `train` needs `x: matrix[k,n]`, `y: vector[k]`. Since Phase 9c also logistic, softmax, knn, kmeans, naive_bayes, tree (§7b). |
| Weights | Random in [-0.1, 0.1], Park–Miller `x = x * 48271 mod 2147483647`, seed 42 default, optional `seed N`. |
| Training | Full-batch gradient descent on MSE. Silent (loss printing postponed). Learning rate keyword is `alpha` (not `rate`, so the running example `position = initial + rate * 60` stays valid; agreed 27 Nov). |
| Predict | `matrix[k,n]` → `vector[k]`; `vector[n]` → float. |
| Model fields | `m.w` (vector[n]), `m.b` (float); softmax: `m.w` matrix[n,classes], `m.b` vector[classes]; other kinds have no fields. |
| Strings | Real byte-string values since Phase 8a (see §7a); originally literals only, as `print` arguments. |
| Float printing | Fixed 6 decimals (`0.100000`), `inf`, `-inf`, `nan`; done in `runtime.aql`. |
| Division by zero | int `//`/`%` by 0 → runtime error; float → inf/nan. |
| Error recovery | Panic mode; sync tokens: `if while for return model train` and `}`. |
| Error reporting | Every lexical/syntax error reported (no cap); semantic checks only if parsing clean. |
| Error format | `prog.aql:7:7: error: ...` + source line + `^` under the column. |
| IR | Three-address code (quadruples); vector/matrix ops = single steps calling runtime routines. |
| Optimizer | Constant folding + propagation, dead code elimination on basic blocks; `-O0`/`-O1`. |
| Registers | (changed 27 Nov) v1: every variable and temporary has an 8-byte stack slot; each TAC instruction loads operands into fixed scratch registers (RAX/RCX/RDX/R8, XMM0/XMM1), computes, stores back. R15 = heap base, R14 = main's frame (globals). Linear-scan allocation added in Phase 6 (callee-saved RBX RSI RDI R12 R13; main's globals read by functions stay in slots). |
| Official compiler | (agreed 28 Nov, Phase 8e) `build\aqlc.exe`: the compiler written in Aql (`selfhost/`), built by `tools\bootstrap.ps1` (the Python compiler builds it, then it rebuilds itself and the two files must be identical). The demo and README use it. The Python compiler stays as stage 0 and is still the only one with the interpreter (`run`) and the grammar listings. A running .exe cannot overwrite itself, so stage 1 runs from a copy. |
| Recursion limit | (agreed 27 Nov) Both back ends count call depth; more than 100000 nested calls → `runtime error: stack overflow`, exit 1. The .exe reserves at least 1 GB of stack (more if a function has a very large frame: 100000 × largest frame), so the limit is always hit first. |
| Tests | Every example in both modes; identical output required. |
| Arrays at run time | (agreed 27 Nov) Copy semantics: `b = a` and passing an argument copy a vector/matrix, so `b[0] = 9` never changes `a` and a function never changes a caller's array. |
| Runtime model | (agreed 27 Nov) A vector/matrix is an int address into one flat heap of 8-byte cells: `addr+0` rows (1 for a vector), `addr+1` cols, `addr+2…` elements row-major. A model is `addr+0` n, `addr+1` address of `w`, `addr+2` `b`. `runtime.aql` sees addresses as ints and uses intrinsics (runtime only): `__alloc(n)` (zeroed cells), `__load(p)`/`__store(p, x)` float cells, `__loadi(p)`/`__storei(p, i)` int cells, `__putc(c)`, `__exit(code)`, `__float(i)`, `__trunc(x)` (toward 0; nan/out of range → minimum int), `__sqrt(x)`, `__write("text")` (prints a literal, no spaces/newline). User code may not define or call names starting with `__`. |
| Print format | (agreed 27 Nov) int `3`; float `3.500000`; bool `true`/`false`; vector `[1.000000, 2.000000]`; matrix on one line `[[1.000000, 2.000000], [3.000000, 4.000000]]`; empty vector `[]`; `print(model)` = compile error. Arguments separated by one space, then newline. Strings printed one character at a time via `__putc`. |
| Phase 3 defaults | (agreed 27 Nov) 1. int is 64-bit and wraps on overflow. 2. `//` rounds toward minus infinity (`-7 // 2` = -4). 3. Floats print like Python `'%.6f'` (incl. `-0.000000`, `inf`, `-inf`, `nan`) for magnitude < 9e12 (exact rounding via Dekker's product; tested against Python on thousands of values); beyond that the far digits may differ from Python. 4. Empty vector: `sum` = 0.0, `mean`/`std` = nan. 5. Heap: 64 MB fixed until Phase 8d, now 4 GB committed in chunks (see §7a), bump allocator, never frees; out of space → `runtime error: out of memory`; same limit in both back ends. 6. Runtime errors print `runtime error line N: msg`, flush output, exit code 1. 7. Names starting with `__` are reserved for the runtime. 8. `print("...")` strings go through `__putc`. |
| Statistics | (agreed 27 Nov) `std` = population standard deviation (divide by n, like NumPy). `normalize(v)` = unit length `v / sqrt(sum of squares)` (zero vector → nan). `minmax(v)` = `(v - min) / (max - min)` into [0, 1] (constant vector → nan). Both take a vector. |
| Training rules | (27 Nov: true MSE gradient) `linear(n)` starts with w = zeros, b = 0. `train … seed S` (default 42): x = S; for each weight in order x = x * 48271 mod 2147483647, w[i] = x / 2147483647 * 0.2 - 0.1; b = 0.0. Each epoch over the k rows: err = x @ w + b - y; w = w - alpha * (2/k) * (x.T @ err); b = b - alpha * (2/k) * sum(err). Training again restarts from fresh random weights. |

## 4. Language

```
# comment
age = 25                      # int
price = 9.5                   # float
ok = age > 18 and price < 10  # bool
w = [1, 2, 3]                 # vector[3], stored as floats
m = [[1, 2, 3], [4, 5, 6]]    # matrix[2,3]

double(v) = v * 2
fact(n) = {
    if n < 0 { return 0 } else if n <= 1 { return 1 }
    return n * fact(n - 1)
}
standardize(v) = {
    mu = mean(v)
    return (v - mu) / std(v)
}

total = 0                     # float: a later assignment is a float
for i in 0..10 { total = total + 0.5 }   # i = 0..9
print("total:", total)        # total: 5.000000

print(7 / 2, 7 // 2, -7 % 3)  # 3.500000 3 2
c = m @ w                     # vector[2]
t = m.T                       # matrix[3,2]
col = m[:, 1]                 # vector[2]
last = w[-1]                  # float
rev = w[::-1]                 # vector[3]
m[0, 0] = 9
w[0:2] = [7, 8]
s = sum(m)                    # vector[3], per column
z = w |> double |> mean       # x |> f == f(x);  x |> f(2) == f(x, 2)

model lr = linear(2)
train lr on x, y epochs 500 alpha 0.01 seed 7   # x: matrix[k,2], y: vector[k]
p = predict lr on x           # vector[k]
one = predict lr on [1, 2]    # float
print(lr.w, lr.b)
```

### Scope and variable rules
1. First assignment creates a variable; later ones update it.
2. Only functions create a scope; `if`/`while`/`for` blocks do not.
3. Functions read globals but cannot change them; assigning inside a function makes a local.
4. A variable keeps its kind and shape for life, except the int→float look-ahead rule.
5. Use before definite assignment (e.g. assigned in only one `if` branch) = compile error.

### Shape rules
- `matrix[r,k] @ matrix[k,c]` → `matrix[r,c]`; `matrix[r,k] @ vector[k]` → `vector[r]`;
  `vector[k] @ matrix[k,c]` → `vector[c]`; `vector[k] @ vector[k]` → float. Mismatch:
  `prog.aql:7:7: error: cannot multiply matrix[3,4] @ matrix[5,2] (4 != 5)`.
- Errors inside specialized functions point at the call site, with the line inside the function:
  `product(a, b), line 4: cannot multiply matrix[1,2] @ vector[3] (2 != 3)`; nested calls chain
  (`outer(a), line 5: product(a, b), line 4: ...`). (agreed 27 Nov)
- `[a, b, c]` → `vector[3]`; nested literal → matrix; ragged rows = error.
- Slice shapes from literal bounds/steps (Python semantics): `vector[5]` `[1:4]` → `vector[3]`, `[::2]` → `vector[3]`.

### Built-ins
`print sum mean std dot normalize minmax linear`; operators `+ - * / // % @`, unary `-`,
`== != < > <= >=`, `and or not`, `|>`, indexing, slicing, `.T`, `.w`, `.b`. Since Phase 8 and 9b
also the string, list, file, bit and data built-ins of §7a and §7b.

### Lexical notes
- `#` comment to end of line.
- Numbers: `digits` or `digits.digits` (`0..10` → `0 .. 10`; `m.T` → `m . T`).
- Strings `"..."`, only valid as `print` arguments.
- Keywords: `if else while for in return model train on epochs alpha seed batch optimizer predict and or not true false record import` (`record` since Phase 8c, `import` since 8e, `batch optimizer` since 9d).
- Multi-char operators: `|>` (PIPE), `..` (DOTDOT), `//`, `==`, `!=`, `<=`, `>=`.
  Single: `= + - * / % @ < > ( ) [ ] { } , : .` (DOT). `::` = two `:` tokens.

## 5. Grammar (LL(1); 48 non-terminals since Phase 9c's train options (46 since 8c's `Record`); verified no conflicts)

Precedence low→high: `|>` < `or` < `and` < `not` < comparison < `+ -` < `* / // % @` <
unary `-` and `predict` < indexing, `.field`, call.

```
Program   -> StmtList
StmtList  -> Stmt StmtList | ε
Stmt      -> IdStmt | If | While | For | Return | Model | Train | Record | Block
IdStmt    -> id IdRest
IdRest    -> = Expr | ( ArgList ) CallRest | [ IndexList ] = Expr | DOT id = Expr
CallRest  -> = FnBody | ε
FnBody    -> Expr | Block
Block     -> { StmtList }
If        -> if Expr Block ElsePart
ElsePart  -> else ElseBody | ε
ElseBody  -> Block | If
While     -> while Expr Block
For       -> for id in Expr DOTDOT Expr Block
Return    -> return Expr
Model     -> model id = id ( ArgList )
Train     -> train id on Expr TrainY TrainOpts
TrainY    -> , Expr | ε
TrainOpts -> TrainOpt TrainOpts | ε
TrainOpt  -> epochs Expr | alpha Expr | seed Expr | batch Expr | optimizer id
Record    -> record id ( ArgList )
ArgList   -> Expr ArgTail | ε
ArgTail   -> , Expr ArgTail | ε
Expr      -> Or PipeRest
PipeRest  -> PIPE id CallOpt PipeRest | ε
CallOpt   -> ( ArgList ) | ε
Or        -> And OrRest
OrRest    -> or And OrRest | ε
And       -> Not AndRest
AndRest   -> and Not AndRest | ε
Not       -> not Not | Cmp
Cmp       -> Add CmpRest
CmpRest   -> RelOp Add | ε
RelOp     -> == | != | < | > | <= | >=
Add       -> Mul AddRest
AddRest   -> + Mul AddRest | - Mul AddRest | ε
Mul       -> Unary MulRest
MulRest   -> * Unary MulRest | / Unary MulRest | // Unary MulRest
           | % Unary MulRest | @ Unary MulRest | ε
Unary     -> - Unary | predict id on Unary | Postfix
Postfix   -> Primary PostRest
PostRest  -> [ IndexList ] PostRest | DOT id PostRest | ε
IndexList -> Index IndexTail
IndexTail -> , Index | ε
Index     -> Expr SliceRest | : SliceEnd
SliceRest -> : SliceEnd | ε
SliceEnd  -> Expr StepOpt | : StepExpr | ε
StepOpt   -> : StepExpr | ε
StepExpr  -> Expr | ε
Primary   -> num | str | true | false | id CallOpt | ( Expr ) | [ ArgList ]
```

Left to the semantic phase: definition parameters must be plain names; at most two indexes;
slice bounds/steps must be number literals; `.` allows only `T`, `w`, `b`; `str` only in `print`;
`|>` right side must be a function name. Comparison does not chain (`a < b < c` = syntax error).
`predict m on x[0]` means `predict m on (x[0])`.

For the SLR(1) generator, the expression part is written with natural left recursion
(`Add -> Add + Mul | Mul`, etc.) — to compare LL and LR parsing.

## 6. Architecture

```
source.aql → Lexer (DFA) → LL(1) parser (+ SLR(1) generator) → parse tree → AST
  → semantic (hash-table symtab, scopes, types, shapes, specialization)
  → TAC → optimizer (-O1) ─┬→ interpreter            (aql run)
                           └→ x86-64 codegen → encoder → PE writer → .exe   (aql build)
runtime/runtime.aql goes through the same pipeline and is linked into both.
```

Native: SSE2 for floats; Windows x64 ABI (16-byte alignment, 32-byte shadow space,
`RCX RDX R8 R9` / `XMM0–3`); sections `.text .rdata .data .idata`; memory via `VirtualAlloc`,
output via `WriteFile`.

## 7. Postponed past v1

Loss printing in `train`, CSV/file loading, string variables, common-subexpression elimination,
loop-invariant code motion, linear-scan register allocation (stretch).

### Self-hosting (agreed 27 Nov)

The Python compiler is **stage 0**: used once to bootstrap, then retired.

```
stage 0:  python aql.py build compiler.aql  ->  aqlc1.exe
stage 1:  aqlc1.exe compiler.aql            ->  aqlc2.exe
check:    aqlc1.exe and aqlc2.exe give identical output  ->  Python no longer needed
```

Language additions needed first (agreed 27 Nov, see §7a), then `compiler.aql` is written phase
by phase (lexer first).

Keep the Python compiler simple and close to what Aql can express (plain loops, explicit tables,
own hash table) so translating it to Aql is straightforward.

### 7a. Language additions for self-hosting (agreed 27 Nov)

**Sharing.** Lists and records are *shared references* (like Python): `b = a` names the same
object; a function may append to a list or set a field of a record it receives, and the caller
sees it. Functions still cannot reassign globals. Vectors and matrices keep copy semantics.
`==` / `!=` on lists and records compare *identity* (same object, like Python's `is`).

**Strings.** `str` is a real immutable type of bytes. Literals `"..."` anywhere (no longer only in
`print`). `len(s)`; `s[i]` → int (the byte, 0–255; bounds-checked, negative counts from the end);
`substr(s, a, b)` → str with variable bounds (slice syntax keeps its literal-only rule);
`a + b` concatenates; `== != < > <= >=` compare by content (byte order); `chr(n)` → 1-byte string;
`str(x)` formats an int/float/bool exactly like `print` (`str` of a str is the same str). `print` accepts str
values. Clarified 27 Nov while implementing: slice syntax on a string is a compile error (use
`substr`; string lengths are not known at compile time); `substr(s, a, b)` needs
`0 <= a <= b <= len(s)`, otherwise a runtime error; strings cannot be changed (`s[0] = 65` is a
compile error); storage: `s+0` length, then the bytes packed 8 per heap cell, little-endian (byte i
at byte address `s*8 + 8 + i`; bytes past the end are 0). Changed 28 Nov (Phase 9a, agreed): one byte
per cell made the self-hosted compiler need 4 GB to build itself; packed, it needs about 2 GB.
Runtime-only intrinsics `__loadb(addr)` / `__storeb(addr, b)` read and write one byte.

**Lists.** `list[T]`, homogeneous, any element type (int, float, bool, str, vector, matrix,
record, list). `list()` creates an empty list whose element type is inferred from later uses
(look-ahead rule, like int→float). A bracket literal whose elements are not numbers is a list
(`["a", "b"]` → `list[str]`); number literals stay vectors. `append(xs, x)`, `pop(xs)` (removes
and returns the last element), `len(xs)`, `xs[i]` read/write (bounds-checked, `-1` = last).
Mixing element types = compile error (also int with float: `append(fs, 1)` on a `list[float]`).
Clarified 27 Nov while implementing (Phase 8b): the element type is also learned through calls
(`add(ts, "k")` makes `ts` a `list[str]`) and through indexes (`append(grid[1], "x")` makes `grid`
a `list[list[str]]`); a function may change a global *list* (`append(g, x)`, `g[i] = x`), because
passing it as an argument would allow that anyway, but still never reassigns a global; vectors
and matrices are copied when stored in or read from a list (copy semantics); lists take one int
index, no slices; `pop` on an empty list is a runtime error; `print(list)` is a compile error
until Phase 8d. Layout: `l+0` length, `l+1` capacity (doubles when full), `l+2` address of the
element cells.

**Records.** Top-level statement `record Name(field1, field2, ...)`; construct with
`Name(e1, e2, ...)`; read `r.field`; assign `r.field = e`. Field types are inferred from all
constructions and assignments (look-ahead); records may contain themselves through lists
(e.g. `record Node(kind, text, kids)` with `kids: list[Node]`). Grammar: keyword `record`, one new
statement rule, and field assignment `id . id = Expr` (the grammar now has 46 non-terminals, still no
LL(1) conflicts). Clarified 27 Nov while implementing (Phase 8c): records are declared at top level
and may be used before their declaration, like functions; a field type may widen int → float like
a variable; a function may set fields of any record it can see (like changing a list); vectors and
matrices are copied into and out of fields; `print(record)` is a compile error until Phase 8d.
Nested targets such as `a.b.c = x` are not in the grammar: write `t = a.b` then `t.c = x` (shared
references make that change `a.b`). Layout: one 8-byte cell per field, field k at `r + k`.

**Imports** (27 Nov, Phase 8e).
`import "lexer.aql"` at the top of a file, before any other statement. Handled *before* parsing,
like C's `#include`: the imported file's tokens are put where the import was, so the grammar does
not change (still 46 non-terminals). Like Python's `import`, each file is included at most once.
The path is relative to the importing file. No namespaces: all top-level names share one space,
like C. `import` is a keyword. Errors keep their own file and line: every file gets its own range
of line numbers inside the compiler, mapped back for messages (`lib.aql:7:1: error: ...`; a
function's error relocated to its call names `f(x), lib.aql line 6: ...`). Runtime error
messages show the line inside the file where the code is (without the file name). Errors:
`cannot import "x": file not found`, `import must come before all other statements`,
`import needs a file name in quotes`. `aqlc/sources.py` implements it.

**Bits.** Built-in functions, no new operators (the expression grammar is unchanged):
`shl(a, n)`, `shr(a, n)` (arithmetic, keeps the sign, like `sar`), `band`, `bor`, `bxor`.

**Files, arguments, exit.** `read_file(path)` → str (runtime error if missing),
`file_exists(path)` → bool (agreed 27 Nov, Phase 8e: lets the self-hosted compiler report a missing
import as a normal error; written in runtime.aql on `__readf`, so it reads the file once),
`write_file(path, s)` (raw bytes, used to write `.exe` files), `args()` → `list[str]` (program
arguments, parsed from the command line like Windows does), `exit(code)`. Native: kernel32
`CreateFileA`, `ReadFile`, `WriteFile`, `CloseHandle`, `GetCommandLineA`. No dictionary type:
hash tables are written in Aql.

**Memory.** The heap grows to 4 GB: the .exe reserves 4 GB of address space and commits it in
chunks as needed (`VirtualAlloc` MEM_RESERVE, then MEM_COMMIT); the interpreter uses the same
limit. Still a bump allocator that never frees (a garbage collector may come later).

**Printing lists and records** (agreed 27 Nov, Phase 8d): Python-like. Lists `[1, 2, 3]`,
`[2.500000]`, `["a", "b"]`; records `Point(x=1, y=2.500000)`,
`Node(kind="num", text="1", kids=[])`. Strings are quoted inside lists and records, with `\"`,
`\\` and `\n` escaped; a plain `print(s)` stays unquoted. A list or record that holds a model
cannot be printed. A structure that contains itself prints until the stack-overflow error. The
TAC generator builds one printer function per type (`__show:list[str]`, `__show:Node`, ...).

**Clarified 27 Nov while implementing Phase 8d.** Shift counts are taken modulo 64, like the
CPU (`shl(1, 64)` = 1). `args()` does not include the program name and splits the command line
like the Windows C runtime (blanks separate; `"..."` groups; backslashes before a quote: 2n →
n backslashes, the quote opens/closes; 2n+1 → n backslashes and a literal quote; `""` inside quotes
→ `"`); `aql run prog.aql a b` passes `a b` the same way. File names are relative to the current
folder and at most 511 bytes. Missing/unwritable files give `runtime error line N: cannot read file
"x"` / `cannot write file "x"`. New runtime-only intrinsics: `__readf(path)` (string or -1),
`__writef(path, s)` (0 or -1), `__cmdline()`; the error messages and the argument splitting are in
`runtime.aql`, shared by both back ends. Heap: the .exe reserves 4 GB and its `rt_alloc` routine
commits 16 MB chunks; the interpreter has the same 512-million-cell limit.

### 7b. Fast numerics and built-in models (agreed 28 Nov, Phase 9)

- **Exact by default.** The default build prints bit-identical results to the interpreter. Fast
  kernels vectorize across independent outputs (each sum keeps its order), use separate multiply
  and add (no FMA), and threads split rows. `-Ofast` (opt-in) allows FMA and reordering; its
  results are compared with a tolerance.
- **CPU and OS.** AVX is used when CPUID/XGETBV report it; otherwise SSE2, with identical results.
  kernel32 imports add `CreateThread` and `WaitForSingleObject` (still no other DLL, no C runtime),
  and `GetSystemInfo` (agreed 29 Nov): kernels use as many threads as there are logical processors
  (at most 32).
- **Runtime sizes.** A dimension may be unknown until run time: `matrix[?, 4]`, `vector[?]`. Where
  a needed size is unknown, the compile-time shape check becomes a runtime check.
- **Built-in models.** Models are built into the language and runtime (training loops allocate
  their buffers once, so memory stays bounded without a garbage collector): linear, logistic,
  softmax, kNN, k-means, Gaussian naive Bayes, decision tree, dense networks, convolutional networks.
- **Both compilers** (`aqlc/` and `selfhost/`) get every feature.
- **Datasets** for tests: Iris and optical digits (8x8), small and freely licensed.

**Clarified 28 Nov while implementing Phase 9b.**
- **`?` sizes.** A size known only at run time is written `?` (`matrix[?,4]`, `vector[?]`). Two
  shapes are compatible when every pair of sizes is equal or one is `?`; an operation on compatible
  shapes is allowed and checked at run time (`runtime error line N: cannot add matrix[3,2] +
  matrix[2,2] (shapes differ)`), its result keeps the known sizes. Two different known sizes are still
  a compile error. A variable assigned `matrix[150,4]` and `matrix[?,4]` has type `matrix[?,4]`.
- **Slices of a `?` size** need literal bounds >= 0 and a step >= 1: `x[a:b:s]` has a known length
  and a runtime check that `b` fits (`slice end 4 is beyond the size 3`), `x[a:]` (step 1) has length
  `?`. Plain indexes are checked at run time as before. A matrix literal's rows need known sizes.
- **Data built-ins.** `read_csv(path)` -> `matrix[?,?]`: numbers separated by commas, one row per
  line; blank lines and a first line containing letters (a header) are skipped; every row must have
  the same number of values (else `read_csv: 2 values on line 2 of "f.csv", expected 3`); numbers
  like Python's `float()` (`1`, `-2.5`, `.5`, `3.`, `1e-3`): exact when they have at most 15
  significant digits and a power of ten within +-22, otherwise within a few units in the last place.
  `rows(m)`, `cols(m)` (matrices), `len(v)` (vectors too), `argmax(v)` -> int (first maximum),
  `argmax(m)` -> vector of the best column in each row, `shuffle(x, seed)` -> a copy with rows (a
  vector: elements) in a random order (the same seed gives the same order, generator of `train`),
  `accuracy(a, b)` (fraction of equal elements), `mse(a, b)` (mean squared difference); vectors of
  equal size.
- **Math built-ins** `exp log tanh abs sqrt`: on a number -> float, on a vector or matrix element by
  element. Written in `runtime.aql` with `+ - * /` and `sqrt` only (both back ends give the same
  bits), within 2 units in the last place of Python's `math`; `log` of a negative number is nan
  (Python raises an error), `log(0)` is -inf.
- New names `read_csv rows cols exp log tanh abs sqrt argmax shuffle accuracy mse` are built-ins, so
  they can no longer name a variable or function.

**Phase 9c: built-in models** (agreed 28 Nov). `model m = kind(args)` with these kinds (they are
only special in a model declaration; `tree` etc. remain usable as names):

| Declaration | Learns | `train m on x, y ...` options |
|---|---|---|
| `linear(n)` | regression, MSE gradient descent (unchanged) | `epochs`, `alpha` required; `seed` |
| `logistic(n)` | labels 0/1, log-loss gradient descent | `epochs`, `alpha` required; `seed` |
| `softmax(n, classes)` | labels 0..classes-1, cross-entropy gradient descent | `epochs`, `alpha` required; `seed` |
| `knn(k)` | remembers x, y; votes among the k nearest rows | none |
| `kmeans(k)` | x only (`train m on x`): k groups, Lloyd's algorithm | `epochs` (most rounds, default 100), `seed` |
| `naive_bayes()` | Gaussian naive Bayes | none |
| `tree(depth)` | CART decision tree, Gini impurity, depth 1..12 | none |

- `train m on x [, y]` then options in any order, each at most once (`'epochs' is given twice`).
  Unknown options for a kind, missing required ones, y for kmeans or no y for the others are
  compile errors. Labels are whole numbers >= 0 kept as floats; a bad label is a runtime error
  (`label 2.000000 (row 1) is not one of 0..1`).
- `predict m on x`: a vector gives a float, a matrix gives a vector (one value per row); classifiers
  give labels, kmeans the group number. knn, kmeans, naive_bayes and tree learn the number of
  features from the data (their type is `model[?]`), so predicting before training is a runtime
  error.
- Deterministic rules: gradient models start like `linear` (seeded weights, bias 0); softmax scores
  use the fast `@` kernel. knn: Euclidean distance, equal distances keep the earlier training row,
  equal votes give the smaller label. kmeans: the first centres are k different rows picked with
  the seed (the generator of `shuffle`), a group with no rows keeps its centre. naive_bayes: like
  scikit-learn's GaussianNB (variances + 1e-9 x the largest feature variance). tree: threshold
  halfway between neighbouring values, lowest weighted Gini wins (first feature and threshold on
  ties), leaves predict the most common label (the smaller on ties). On Iris, knn, naive_bayes and
  tree make exactly the same predictions as scikit-learn (tested).
- Training allocates its buffers once, so memory stays bounded without a garbage collector.

**Phase 9d: dense neural networks** (agreed 28 Nov).
`model net = network(input(n), dense(k), act, dense(k), act, ..., dense(c), softmax)`:

- `input(n)` first (n >= 1 features), then `dense(k)` layers (k >= 1 units), each optionally followed by
  one activation: `relu`, `sigmoid`, `tanh`, or `softmax` (last layer only). All are int literals or
  plain names inside the declaration (no new keywords; the grammar is unchanged).
- The last layer decides the task, the loss and what `predict` gives:

  | Last layer | y | Loss | `predict` gives |
  |---|---|---|---|
  | `dense(c), softmax` (c >= 2) | labels 0..c-1 | cross-entropy | the class label (largest probability, first on ties) |
  | `dense(1), sigmoid` | labels 0/1 | binary cross-entropy | 0 or 1 (probability >= 0.5) |
  | `dense(1)` (optionally `relu`/`tanh`) | numbers | half the squared error | the number |

  Anything else is a compile error. The type is `model[n, c]` (c = 1 for the last two rows); networks
  have no `.w`/`.b` fields.
- `train net on x, y epochs E alpha A` (both required), optional `seed S` (default 42), `batch B` (default
  32; B > rows means the whole set; B < 1 is a runtime error) and `optimizer sgd|adam` (default sgd).
  `batch` and `optimizer` are keywords since 9d and only networks accept them.
- Training: weights start Glorot-uniform, `±sqrt(6 / (inputs + units))` (He-uniform `±sqrt(6 / inputs)` before
  `relu`), drawn in order with the generator of `shuffle`; biases start at 0. Every epoch reshuffles the
  rows (Fisher-Yates, same generator), then goes through them in batches (the last may be smaller). Per
  batch: forward pass with the `@` kernel, output error divided by the batch size, backpropagation
  (`G = inputsᵀ @ D`, `D_below = (D @ Wᵀ) * slope`, slopes from each layer's outputs), then
  `w = w - alpha * g` (sgd) or Adam with beta1 0.9, beta2 0.999, eps 1e-8 and bias correction.
- Transposes are copied into buffers allocated once per `train` (no transposed kernels needed); `predict`
  allocates its outputs each call.
- Exact like everything else: the interpreter and the .exe give the same bits; a plain-Python reference
  (gradients checked against finite differences) gives the same predictions to 1e-9 (tested).

**Phase 9e: convolutional networks** (agreed 28 Nov). The same `network(...)` list also takes images:

- `input(height, width, channels)`: each row of x holds one image, row by row with the channels last
  (`(i * width + j) * channels + c`), so `input(8, 8, 1)` reads the 64 pixels of a digit.
- `conv(filters, size)`: `filters` windows of `size x size x channels`, stride 1, no padding ("valid"):
  an h x w x c image becomes (h - size + 1) x (w - size + 1) x filters. One bias per filter; an
  activation may follow, as after `dense`. size must fit the image.
- `maxpool(size)`: the largest value of each `size x size` window, windows side by side (step = size),
  each channel on its own; a leftover edge is dropped (`h // size`). The first largest value wins a tie.
  No activation may follow it.
- `flatten`: turns the image into a flat row (nothing moves in memory). It is required before the first
  `dense` after conv/maxpool layers (`dense needs flat input: put flatten after the conv and maxpool
  layers`); conv, maxpool and flatten need an image. The last layer is a dense one as in 9d.
- How it runs: im2col. For a batch, P has one row per output position and `size*size*channels` columns
  in (di, dj, channel) order; `P @ W` (W: `size*size*channels x filters`, on the `@` kernel) is already
  the output image in the layout above. Backward: `G = Pᵀ @ D`, `dP = D @ Wᵀ`, then dP is added back
  onto the image positions (col2im); maxpool sends each delta to the position its maximum came from.
- Starting weights: Glorot uniform with fan_in = `size*size*channels`, fan_out = `size*size*filters`
  (He before `relu`), drawn in order after the layers before; biases 0.
- Checked like 9d: the reference's conv/maxpool gradients against finite differences, and Aql equal to
  the reference to 1e-9. Digits: `conv(16, 3), relu, conv(16, 3), relu, maxpool(2), flatten, dense(10),
  softmax` with Adam reaches 0.99 on 497 test images (exe, 2.5 s for 40 epochs on 1300 images).

## 8. Feature map

| Topic | Where |
|---|---|
| Phases | One module per phase; flags print each phase for `position = initial + rate * 60` |
| Regex/DFA | Hand-written DFA lexer + diagram in report |
| Errors, panic mode | Lexical/syntax/semantic/runtime errors; all syntax errors reported |
| Symbol table | Own hash table with chaining, scoped, `--symbols` |
| Left recursion/factoring | Documented rewrite of the expression grammar |
| FIRST/FOLLOW, LL(1) | Computed + printed; conflicts reported by cell |
| LR/SLR(1) | Items, closure, goto, ACTION/GOTO |
| Optimization (overview) | Folding + DCE, `-O0` vs `-O1` |
| Assembler/linker/loader | Own x86-64 encoder and PE writer |

## 9. IDE (agreed 13 Dec)

- Desktop window in **tkinter** (standard library), in `ide.py`. It uses the Python compiler (stage 0)
  directly; the program being run goes in a separate process so it can be stopped.
- Editor, error list (click to jump to the line), Run, Build .exe.
- Tabs: tokens, grammar / FIRST-FOLLOW / LL(1) / SLR(1), parse tree, AST, symbol tables, TAC, assembly.
- Parse tree: collapsible outline **and** a drawn, scrollable diagram.
- Four symbol table organizations: **unordered list** (linear search), **ordered list** (sorted, binary
  search), **hash table** (chaining), **binary search tree** (not balanced). The compiler keeps using only
  its hash table; the IDE loads each scope's symbols into all four (`aqlc/symtab_views.py`), shows each
  structure and counts the comparisons a lookup takes. `selfhost/` is unchanged.
- The IDE's symbol table has the columns name, address, type, dimensions, declaration line, reference lines
  (asked 13 Dec). Address = offset of the variable's 8-byte slot inside its scope, in declaration order
  (arrays and models store a pointer there); the .exe may keep a variable in a register instead.
