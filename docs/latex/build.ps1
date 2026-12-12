# Builds docs/latex/aql_documentation.pdf with MiKTeX (3 passes: contents, lists, references).
$here = $PSScriptRoot
$miktex = "$env:LOCALAPPDATA\Programs\MiKTeX\miktex\bin\x64"
$tex = (Get-Command pdflatex -ErrorAction SilentlyContinue).Source
if (-not $tex) { $tex = Join-Path $miktex "pdflatex.exe" }
Set-Location $here
# The Arabic name needs XeLaTeX (once); the result arabic.pdf is a picture on the title page.
& (Join-Path (Split-Path $tex) "xelatex.exe") -interaction=nonstopmode -halt-on-error arabic.tex | Out-Null
if ($LASTEXITCODE -ne 0) { Write-Host "xelatex failed on arabic.tex" -ForegroundColor Red; exit 1 }
foreach ($i in 1..3) {
    & $tex -interaction=nonstopmode -halt-on-error -jobname=aql_documentation main.tex | Out-Null
    if ($LASTEXITCODE -ne 0) { Write-Host "pdflatex failed on pass $i; see aql_documentation.log" -ForegroundColor Red; exit 1 }
}
Write-Host "built $here\aql_documentation.pdf" -ForegroundColor Green
