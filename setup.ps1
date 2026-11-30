# Prepara o ambiente do projeto no Windows (PowerShell). Não precisa de administrador.
# Uso: powershell -ExecutionPolicy Bypass -File setup.ps1          (detecta GPU NVIDIA)
#      powershell -ExecutionPolicy Bypass -File setup.ps1 -Cpu     (força PyTorch só-CPU)
#      powershell -ExecutionPolicy Bypass -File setup.ps1 -Gpu     (força PyTorch com CUDA)
param([switch]$Cpu, [switch]$Gpu)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Encontrar-Uv {
    $cmd = Get-Command uv -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    foreach ($p in @("$env:USERPROFILE\.local\bin\uv.exe", "$env:USERPROFILE\.cargo\bin\uv.exe")) {
        if (Test-Path $p) { return $p }
    }
    return $null
}

$uv = Encontrar-Uv
if (-not $uv) {
    Write-Host ">> uv não encontrado. Instalando (https://docs.astral.sh/uv/)..."
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    $uv = Encontrar-Uv
    if (-not $uv) { throw "Falha ao instalar o uv." }
}
Write-Host ">> uv: $(& $uv --version)"

if ($Gpu) { $extra = "gpu" }
elseif ($Cpu) { $extra = "cpu" }
elseif (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    # No Windows, o PyTorch do PyPI é só-CPU; para CUDA usamos o índice oficial do PyTorch.
    $extra = "gpu"
} else { $extra = "cpu" }

Write-Host ">> Instalando dependências (PyTorch: $extra)..."
& $uv sync --extra $extra
if ($extra -eq "gpu") {
    & $uv pip install --reinstall torch --index-url https://download.pytorch.org/whl/cu126
}
& $uv run python -m ipykernel install --user --name agente-llm --display-name "Python (agente-llm)" | Out-Null

Write-Host ""
Write-Host ">> Pronto! Para usar:"
Write-Host "   powershell -ExecutionPolicy Bypass -File executar.ps1         # abre o notebook"
Write-Host "   powershell -ExecutionPolicy Bypass -File executar.ps1 -Tudo   # executa tudo e salva as saídas"
