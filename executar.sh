#!/usr/bin/env bash
# Executa o projeto (Linux e macOS). Rode ./setup.sh antes, uma única vez.
# Uso: ./executar.sh          abre o notebook no Jupyter
#      ./executar.sh --tudo   executa todas as células e salva as saídas no próprio .ipynb
set -euo pipefail
cd "$(dirname "$0")"

UV=""
for c in uv "$HOME/.local/bin/uv" "$HOME/.cargo/bin/uv"; do
    if command -v "$c" >/dev/null 2>&1; then UV="$c"; break; fi
done
[[ -n "$UV" && -d .venv ]] || { echo "Ambiente não encontrado. Rode ./setup.sh primeiro."; exit 1; }

NOTEBOOK="agente_llm_huggingface.ipynb"
if [[ "${1:-}" == "--tudo" ]]; then
    echo ">> Executando $NOTEBOOK (em CPU leva de ~10 a ~30 min; o modelo é baixado na 1ª vez)..."
    "$UV" run --no-sync jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=-1 "$NOTEBOOK"
    echo ">> Concluído. Saídas salvas em $NOTEBOOK"
else
    "$UV" run --no-sync jupyter notebook "$NOTEBOOK"
fi
