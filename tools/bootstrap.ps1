# Bootstrap the official Aql compiler (PLAN Phase 8e). From the project folder:
#     powershell -ExecutionPolicy Bypass -File tools\bootstrap.ps1
# Stage 0: the Python compiler builds the compiler written in Aql (selfhost\aqlc.aql).
# Stage 1: that program builds its own source again. The two .exe files must be identical:
# then build\aqlc.exe is a compiler that compiled itself, and it is the official compiler.
# (A running .exe cannot overwrite itself on Windows, so stage 1 runs from a copy.)
Set-Location (Split-Path $PSScriptRoot -Parent)
New-Item -ItemType Directory -Force build | Out-Null

Write-Host "stage 0: python aql.py build selfhost\aqlc.aql"
python aql.py build selfhost\aqlc.aql
if ($LASTEXITCODE -ne 0) { exit 1 }
Copy-Item build\aqlc.exe build\aqlc_stage1.exe -Force

Write-Host "stage 1: build\aqlc_stage1.exe build selfhost\aqlc.aql"
& .\build\aqlc_stage1.exe build selfhost\aqlc.aql
if ($LASTEXITCODE -ne 0) { exit 1 }

$one = (Get-FileHash build\aqlc_stage1.exe).Hash
$two = (Get-FileHash build\aqlc.exe).Hash
Remove-Item build\aqlc_stage1.exe
if ($one -ne $two) {
    Write-Host "stage 2 differs from stage 1: the bootstrap is broken" -ForegroundColor Red
    exit 1
}
Write-Host "identical (SHA-256 $($two.Substring(0, 16))...): build\aqlc.exe compiled itself" -ForegroundColor Green
