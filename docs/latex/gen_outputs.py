"""Runs the real compiler and saves its output under docs/latex/generated/ for the LaTeX
documentation (so every listing in the PDF is real output, not typed by hand).
Run from anywhere:  python docs/latex/gen_outputs.py
"""
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "docs", "latex", "generated")
os.makedirs(OUT, exist_ok=True)
os.makedirs(os.path.join(ROOT, "build"), exist_ok=True)
AQLC = os.path.join("build", "aqlc.exe")
PY = [sys.executable, "-X", "utf8", "aql.py"]
env = dict(os.environ, PYTHONIOENCODING="utf-8")


def run(cmd: list[str]) -> str:
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, env=env, timeout=600)
    text = (p.stdout + p.stderr).decode("utf-8", "replace").replace("\r\n", "\n")
    return text


def save(name: str, text: str, head: int = 0) -> None:
    lines = text.rstrip("\n").split("\n")
    if head and len(lines) > head:
        lines = lines[:head] + [f"... ({len(lines) - head} more lines)"]
    with open(os.path.join(OUT, name), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print("saved", name, len(lines), "lines")


# 1. every phase for the running example
ex = "examples/phases.aql"
save("tokens.txt", run([AQLC, "--tokens", ex]))
save("tree.txt", run([AQLC, "--tree", ex]), 60)
save("ast.txt", run([AQLC, "--ast", ex]))
save("symbols.txt", run([AQLC, "--symbols", ex]), 40)
save("tac_O0.txt", run([AQLC, "--tac", "-O0", ex]), 45)
save("tac_O1.txt", run([AQLC, "--tac", ex]), 45)
asm = run([AQLC, "--asm", ex]).split("\n")
i = next((k for k, l in enumerate(asm) if "fn:main:" in l), 0)
save("asm_main.txt", "\n".join(asm[i:i + 24]))
save("trace.txt", run(PY + ["--trace", ex]), 40)

fact = "examples/fact.aql"
save("fact_symbols.txt", "\n".join(run([AQLC, "--symbols", fact]).split("\n")[15:]))
save("fact_tac.txt", run([AQLC, "--tac", fact]), 50)
save("vectors_tac.txt", run([AQLC, "--tac", "examples/vectors.aql"]), 40)

# 2. grammar tools (Python compiler only)
_g = run(PY + ["--grammar"])
_i = _g.index("Transformation steps:")
save("grammar.txt", _g[_i:], 36)
save("err_call_site.txt", run([AQLC, "build", "docs/latex/samples/callsite.aql"]))
save("first_follow.txt", run(PY + ["--first-follow"]), 70)
save("ll1_table.txt", run(PY + ["--ll1-table"]), 30)
save("slr.txt", run(PY + ["--slr"]), 90)

# 3. every example: interpreter output, native output
for name in ["hello", "phases", "fact", "vectors", "linreg", "iris", "classify", "network", "cnn"]:
    src = f"examples/{name}.aql"
    save(f"run_{name}.txt", run(PY + ["run", src]))
    run([AQLC, "build", src])
    save(f"exe_{name}.txt", run([os.path.join("build", f"{name}.exe")]))

# 4. errors
for name in ["shape_mismatch", "types", "many_syntax"]:
    src = f"examples/errors/{name}.aql"
    save(f"err_{name}.txt", run([AQLC, "build", src]), 40)
save("err_many_syntax_tree.txt",
     "\n".join(l for l in run([AQLC, "--tree", "examples/errors/many_syntax.aql"]).split("\n")
               if "error" in l or l.strip().startswith(("x", "if", "y", "print", "^"))), 30)

# 4b. small samples written for the documentation (docs/latex/samples/)
for name in ["lexical", "typo", "rt_index", "rt_div", "defassign"]:
    src = f"docs/latex/samples/{name}.aql"
    text = run([AQLC, "build", src])
    exe = os.path.join(ROOT, "build", f"{name}.exe")
    if os.path.exists(exe) and "error:" not in text:
        text += run([exe])
    save(f"sample_{name}.txt", text)
save("sample_strings.txt", run(PY + ["run", "docs/latex/samples/strings.aql"]))

# 5. misc
save("cli_help.txt", run(PY + ["--help"]), 40)
# interpreter output, .exe output and tests/golden must all agree (the claim made in the document)
for name in ["hello", "phases", "fact", "vectors", "linreg", "iris", "classify", "network", "cnn"]:
    a = open(os.path.join(OUT, f"run_{name}.txt"), encoding="utf-8").read()
    b = open(os.path.join(OUT, f"exe_{name}.txt"), encoding="utf-8").read()
    g = open(os.path.join(ROOT, "tests", "golden", f"{name}.out"), encoding="utf-8").read().replace("\r\n", "\n")
    if not (a.strip() == b.strip() == g.strip()):
        print("MISMATCH between interpreter, exe and golden for", name)
        sys.exit(1)
print("interpreter == exe == golden for all examples")
print("done")
