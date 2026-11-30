#!/usr/bin/env bash
# Prepara o ambiente do projeto (Linux e macOS). Não precisa de sudo.
# Uso: ./setup.sh            (detecta GPU NVIDIA automaticamente)
#      ./setup.sh --cpu      (força a versão só-CPU do PyTorch)
#      ./setup.sh --gpu      (força a versão com CUDA)
set -euo pipefail
cd "$(dirname "$0")"

# 1) uv: gerenciador de pacotes que instala Python e dependências na pasta do usuário.
encontrar_uv() {
    for c in uv "$HOME/.local/bin/uv" "$HOME/.cargo/bin/uv"; do
        if command -v "$c" >/dev/null 2>&1; then echo "$c"; return 0; fi
    done
    return 1
}
if ! UV=$(encontrar_uv); then
    echo ">> uv não encontrado. Instalando em ~/.local/bin (https://docs.astral.sh/uv/)..."
    if command -v curl >/dev/null 2>&1; then
        curl -LsSf https://astral.sh/uv/install.sh | sh
    else
        wget -qO- https://astral.sh/uv/install.sh | sh
    fi
    UV=$(encontrar_uv) || { echo "Falha ao instalar o uv."; exit 1; }
fi
echo ">> uv: $("$UV" --version)"

# 2) CPU ou GPU
ALVO="${1:-auto}"
if [[ "$ALVO" == "auto" ]]; then
    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then ALVO="--gpu"; else ALVO="--cpu"; fi
fi
EXTRA="${ALVO#--}"
echo ">> Instalando dependências (PyTorch: $EXTRA)..."

# 3) Cria .venv com o Python adequado (baixado pelo uv se necessário) e instala tudo.
"$UV" sync --extra "$EXTRA"

# 4) Registra o kernel do Jupyter (útil para abrir o notebook no VS Code).
"$UV" run python -m ipykernel install --user --name agente-llm --display-name "Python (agente-llm)" >/dev/null

echo
echo ">> Pronto! Para usar:"
echo "   ./executar.sh            # abre o notebook no Jupyter"
echo "   ./executar.sh --tudo     # executa o notebook inteiro e salva as saídas"
echo "   No VS Code: selecione o kernel 'Python (agente-llm)' ou o .venv desta pasta."
