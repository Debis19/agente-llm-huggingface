# Executa o projeto no Windows. Rode setup.ps1 antes, uma única vez.
# Uso: powershell -ExecutionPolicy Bypass -File executar.ps1         abre o notebook no Jupyter
#      powershell -ExecutionPolicy Bypass -File executar.ps1 -Tudo   executa todas as células e salva as saídas
param([switch]$Tudo)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$uv = (Get-Command uv -ErrorAction SilentlyContinue).Source
if (-not $uv -and (Test-Path "$env:USERPROFILE\.local\bin\uv.exe")) { $uv = "$env:USERPROFILE\.local\bin\uv.exe" }
if (-not $uv -or -not (Test-Path ".venv")) { throw "Ambiente não encontrado. Rode setup.ps1 primeiro." }

$notebook = "agente_llm_huggingface.ipynb"
if ($Tudo) {
    Write-Host ">> Executando $notebook (em CPU leva de ~10 a ~30 min; o modelo é baixado na 1a vez)..."
    & $uv run --no-sync jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 $notebook
    Write-Host ">> Concluído. Saídas salvas em $notebook"
} else {
    & $uv run --no-sync jupyter notebook $notebook
}
