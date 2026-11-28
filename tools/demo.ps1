# Aql demo script (Phase 7; since Phase 8e it uses the official compiler build\aqlc.exe, the
# compiler written in Aql that compiled itself). From the project folder:
#     powershell -ExecutionPolicy Bypass -File tools\demo.ps1
# Press Enter before each step to explain it first. Options:
#     -NoPause        run straight through (rehearsal)
#     -RunBenchmark   re-run the benchmark live (about 25 s) instead of showing saved results
param([switch]$NoPause, [switch]$RunBenchmark)

Set-Location (Split-Path $PSScriptRoot -Parent)
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONIOENCODING = "utf-8"

function Step([string]$title, [string]$command) {
    Write-Host ""
    Write-Host "=== $title" -ForegroundColor Cyan
    Write-Host "> $command" -ForegroundColor Yellow
    if (-not $NoPause) { [void](Read-Host "(Enter to run)") }
    Invoke-Expression $command
    if ($LASTEXITCODE -ne $null -and $command -notlike "Get-Content*") {
        Write-Host "(exit code $LASTEXITCODE)" -ForegroundColor DarkGray
    }
}

Write-Host "Aql - a hand-written compiler: DFA lexer, LL(1) parser, type and shape checking," -ForegroundColor Green
Write-Host "three-address code, optimizer, interpreter, and our own x86-64 assembler + PE linker." -ForegroundColor Green
Write-Host "The compiler is written in Aql and compiled itself: build\aqlc.exe." -ForegroundColor Green

# 0. The official compiler: written in Aql, compiled by itself (Python stage 0 -> stage 1 -> stage 2)
Step "0. Bootstrap: the compiler in Aql builds itself (about 25 s)" "powershell -ExecutionPolicy Bypass -File tools\bootstrap.ps1"

# 1. One program through every phase (the textbook's running example)
Step "1. Source: the textbook example"            "Get-Content examples\phases.aql"
Step "2. Lexical analysis: tokens from the DFA"   ".\build\aqlc.exe --tokens examples\phases.aql"
Step "3. Syntax analysis: LL(1) parse tree"       ".\build\aqlc.exe --tree examples\phases.aql"
Step "4. Semantic analysis: hash-table symbol table" ".\build\aqlc.exe --symbols examples\phases.aql"
Step "5. Three-address code, unoptimized (-O0)"    ".\build\aqlc.exe --tac -O0 examples\phases.aql"
Step "6. After the optimizer (-O1): constants folded" ".\build\aqlc.exe --tac examples\phases.aql"
Step "7. Back end 1: the interpreter (in the Python stage-0 compiler)" "python aql.py run examples\phases.aql"
Step "8. Back end 2: native Windows .exe (own encoder + PE writer)" ".\build\aqlc.exe build examples\phases.aql"
Step "9. Run the .exe - same output"              ".\build\phases.exe"
Step "10. Machine code of main (first lines)"     ".\build\aqlc.exe --asm examples\phases.aql | Select-String -Pattern 'fn:main:' -Context 0,12"

# 2. A real program: linear regression, both back ends
Step "11. Linear regression in Aql"               "Get-Content examples\linreg.aql"
Step "12. Interpreted"                            "python aql.py run examples\linreg.aql"
Step "13. Native"                                 ".\build\aqlc.exe build examples\linreg.aql; .\build\linreg.exe"

# 3. Errors (aqlc.exe prints them on standard output)
Step "14. A shape error caught at compile time"   "Get-Content examples\errors\shape_mismatch.aql"
Step "15. ...reported with line, column and caret" ".\build\aqlc.exe build examples\errors\shape_mismatch.aql"
Step "16. Several syntax errors in one file"      "Get-Content examples\errors\many_syntax.aql"
Step "17. Panic mode reports all of them"         'cmd /c ".\build\aqlc.exe --tree examples\errors\many_syntax.aql | findstr /v /b /c:"  " | findstr error"'

# 4. Benchmark
if ($RunBenchmark) {
    Step "18. Benchmark (live)"                   "python tools\benchmark.py"
} else {
    Step "18. Benchmark (saved results; -RunBenchmark to re-run)" "Get-Content report\benchmark.md"
}
Step "19. All tests"                              'cmd /c "python -m unittest discover -s tests 2>&1"'
