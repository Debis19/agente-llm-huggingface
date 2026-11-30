# Agente de IA para Gestão de Varejo com Hugging Face 🤗

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Debis19/agente-llm-huggingface/blob/main/agente_llm_huggingface.ipynb)
[![Demonstração interativa no Colab](https://img.shields.io/badge/%F0%9F%A4%97%20Demo%20interativa-Abrir%20no%20Colab-yellow)](https://colab.research.google.com/github/Debis19/agente-llm-huggingface/blob/main/demo_colab.ipynb)

> **Nada para instalar:** clique em **Abrir no Colab** para executar o notebook no navegador (com GPU gratuita), ou em **Demo interativa** para abrir uma página de chat com o agente. Para só ler o código e os resultados, basta abrir o `.ipynb` aqui no GitHub.

Atividade da **Semana #10**, tópico **2) LLM Agents**: construção de uma pequena aplicação de agente de IA em Python usando as bibliotecas do Hugging Face (`transformers` e `smolagents`) e um modelo open-source do Hugging Face Hub.

## Integrantes

- Nome do integrante 1
- Nome do integrante 2
- Nome do integrante 3

> Atividade feita em grupo, com envio individual: cada integrante publica o repositório na própria conta do GitHub.

## O problema

O dono de um pequeno comércio (aqui, a loja fictícia **TechNova**, de eletrônicos) mantém estoque e vendas em planilhas, mas precisa de respostas rápidas para decisões do dia a dia:

- *Quais produtos preciso repor com urgência?*
- *Quanto vou investir para comprar 50 carregadores, e qual lucro terei?*
- *Qual foi o faturamento e o lucro bruto do mês?*

Um LLM sozinho **não resolve**: ele não tem acesso aos dados da loja e, quando pressionado, **inventa números plausíveis** (alucinação). Também não é confiável para fazer contas. O notebook demonstra isso com uma linha de base sem ferramentas.

## A solução: um agente de IA (padrão ReAct)

O LLM passa a atuar como **orquestrador**: interpreta a pergunta, **decide qual ferramenta chamar** (funções Python sobre os dados), observa o resultado real e só então redige a resposta.

```
Pergunta → LLM decide → chama ferramenta → observa resultado → (repete) → resposta fundamentada nos dados
```

| Componente | Implementação |
|---|---|
| Modelo | [`Qwen/Qwen3-1.7B`](https://huggingface.co/Qwen/Qwen3-1.7B), open-source (Apache 2.0), executado localmente |
| Dados | `pandas.DataFrame` com 10 produtos: custo, preço, estoque, estoque mínimo e vendas em 30 dias |
| Ferramentas | `consultar_produto`, `listar_produtos_para_repor`, `calcular_custo_compra`, `relatorio_financeiro` |
| Parte 1 | Ciclo ReAct implementado **do zero** com `transformers` (`apply_chat_template(tools=...)` + parser de `<tool_call>`) |
| Parte 2 | O mesmo agente com **`smolagents.ToolCallingAgent`**, o framework oficial de agentes do Hugging Face |
| Avaliação | Gabarito calculado a partir dos dados, conferido automaticamente contra as respostas do agente |

Decisões de design relevantes:

- **Uma única fonte de verdade para as ferramentas:** type hints e docstrings geram automaticamente o esquema JSON usado tanto pelo `transformers` quanto pelo `smolagents`.
- **Os números vêm sempre do código**, nunca do modelo. O prompt de sistema proíbe contas "de cabeça".
- **Segurança:** o LLM só escolhe ferramentas de uma lista branca; todas são somente leitura.
- **Ferramentas pensadas como interface para o modelo:** nomes inequívocos (`calcular_custo_compra`), descrições precisas de parâmetros e informação explícita (campo `prioridade` na lista de reposição) em vez de implícita.
- **Adaptador para o smolagents:** o Qwen3 alterna entre três formatos de chamada de ferramenta (`<tool_call>` nativo, `Action: {...}` e `Calling tools: [...]`), e o parser padrão do `TransformersModel` só interpreta um JSON por vez. Uma subclasse de `TransformersModel` normaliza os três formatos e aplica a política de **uma ação por passo** (equivalente a `parallel_tool_calls=False`), pois o modelo pequeno chegava a disparar chamadas dependentes em paralelo.

## Resultados

Execução registrada no notebook (CPU com 4 vCPUs, sem GPU, `bfloat16`; ~8 min no total). As respostas são conferidas automaticamente contra um gabarito calculado a partir dos dados.

| Abordagem | Perguntas corretas | Término normal | Passos (média) | Tempo (média) |
|---|---|---|---|---|
| Parte 1: do zero (`transformers`) | **5/5** | 5/5 | 2,8 | 34,7 s |
| Parte 2: `smolagents` | **4/4** | 4/4 | 4,2 | 75,1 s |

**Linha de base (LLM sem ferramentas):** perguntado sobre o faturamento do mês, o modelo apenas declarou não ter acesso aos dados. Com ferramentas, respondeu R$ 28.944,00 de faturamento e R$ 19.862,00 de lucro bruto, valores conferidos.

**Custo do framework:** na mesma tarefa de múltiplas etapas (*"quais produtos repor e quanto custa comprar o mais urgente?"*), a implementação própria usou **4 passos e 6.580 tokens de entrada**; o smolagents usou **7 passos e 20.812 tokens** (~3,2×). O motivo é o prompt de sistema maior do framework e a política de uma ação por passo. Em uma API paga, essa diferença vira custo direto por pergunta.

**Principais lições** (detalhadas no notebook, com as 8 falhas encontradas pela avaliação e suas correções):

1. **Modelo:** o `Qwen2.5-1.5B-Instruct` acertou só 2 de 5 perguntas nos testes preliminares; o `Qwen3-1.7B`, de porte similar e treinado para uso de ferramentas, resolveu todas.
2. **Ferramentas são interface:** renomear `calcular_custo_reposicao` para `calcular_custo_compra` corrigiu o agente que trocava a quantidade pedida (50) pela sugerida (80); um campo explícito `prioridade` corrigiu a leitura errada de urgência.
3. **Confiabilidade em código, não só no prompt:** lista branca de ferramentas, uma ação por passo e números sempre calculados por funções.
4. **Integração exige validação:** o Qwen alterna entre três formatos de chamada de ferramenta, e um deles colide com uma *stop sequence* do smolagents. O problema só apareceu em execução.
5. **Avaliar só os números não basta:** respostas numericamente certas chegaram a vazar JSON bruto ao usuário. O verificador passou a reprovar artefatos de protocolo e a tabela passou a registrar o tipo de término.

**Observações qualitativas:** o verificador confere valores e forma, não a qualidade do raciocínio. Na tarefa de múltiplas etapas, a Parte 1 acertou o valor, mas calculou a compra de todos os produtos sem destacar o mais urgente; na comparação de margens, a Parte 2 apresentou os dois valores sem declarar a conclusão. Como modelos pequenos são sensíveis a hardware e precisão numérica, os resultados podem variar entre execuções.

## Como executar

### Opção 1: Google Colab (recomendado, sem instalar nada)

1. Clique no botão **Abrir no Colab** no topo desta página (é preciso estar logado numa conta Google).
2. *Ambiente de execução → Alterar o tipo de ambiente de execução → **GPU T4***.
3. *Ambiente de execução → Executar tudo*. A primeira célula instala as bibliotecas no servidor do Google, não no seu computador.

### Opção 2: demonstração interativa (sem instalar nada)

Clique em **Demo interativa** no topo desta página: abre o notebook [`demo_colab.ipynb`](demo_colab.ipynb) no Google Colab, que sobe uma página de chat em que você faz perguntas ao agente e vê cada ferramenta chamada.

1. *Ambiente de execução → Alterar o tipo de ambiente de execução → **GPU T4*** (gratuita).
2. *Ambiente de execução → Executar tudo*.
3. Na saída da última célula, clique no link **`Running on public URL: https://....gradio.live`**. Esse link pode ser enviado a outras pessoas e funciona enquanto a célula estiver rodando (até 72 h).

O código da interface está na pasta [`space/`](space/), pronta também para publicar no Hugging Face Spaces (SDK Gradio).

### Opção 3: localmente (Linux, macOS ou Windows)

Os scripts usam o [uv](https://docs.astral.sh/uv/), que é instalado automaticamente na pasta do usuário se ainda não existir. Não precisa de `sudo`/administrador, nem de Python ou `pip` pré-instalados: o uv baixa a versão certa do Python e cria o ambiente isolado `.venv` dentro do projeto. O setup detecta se há GPU NVIDIA e instala o PyTorch adequado (só-CPU, bem menor, quando não há GPU).

**Linux / macOS**

```bash
./setup.sh                # uma única vez (use --cpu ou --gpu para forçar)
./executar.sh             # abre o notebook no Jupyter
./executar.sh --tudo      # ou: executa o notebook inteiro e salva as saídas
```

**Windows (PowerShell)**

```powershell
powershell -ExecutionPolicy Bypass -File setup.ps1
powershell -ExecutionPolicy Bypass -File executar.ps1          # abre o notebook
powershell -ExecutionPolicy Bypass -File executar.ps1 -Tudo    # executa tudo e salva as saídas
```

**VS Code:** depois do setup, abra o `.ipynb` e selecione o kernel *Python (agente-llm)* (ou o interpretador `.venv` da pasta).

**Sem o uv** (se você já tem Python 3.11–3.13 com `pip` e `venv`):

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # omita o --index-url se tiver GPU NVIDIA
pip install -r requirements.txt
jupyter notebook agente_llm_huggingface.ipynb
```

Observações:

- Na primeira execução o modelo (~4 GB) é baixado do Hugging Face Hub. Não é necessário token.
- O notebook escolhe automaticamente o dispositivo e a precisão numérica: GPU NVIDIA (`cuda`), Apple Silicon (`mps`) ou CPU. Em CPU usa `float32`, ou `bfloat16` quando o processador tem suporte nativo **ou quando há menos de ~9 GB de RAM livre** (metade da memória, um pouco mais lento).
- Para forçar a escolha: `AGENTE_DEVICE=cpu AGENTE_DTYPE=bfloat16 ./executar.sh` (valores de dtype: `float32`, `bfloat16`, `float16`).
- Requisitos de memória: ~8 GB de RAM livres em CPU com `float32`, ~4,5 GB com `bfloat16`; ~5 GB de disco para o modelo e as bibliotecas.
- Versões testadas: Python 3.13, `torch` 2.15, `transformers` 5.24.1, `smolagents` 1.26.0. A execução registrada foi feita em CPU; o caminho de GPU usa o mesmo código, com seleção automática de precisão, mas não foi testado neste desenvolvimento.

## Estrutura do repositório

| Arquivo | Conteúdo |
|---|---|
| `agente_llm_huggingface.ipynb` | Código completo, executado e com as saídas salvas |
| `pyproject.toml` | Dependências do projeto (usado pelo uv) |
| `requirements.txt` | Dependências para instalação com `pip` |
| `setup.sh` / `setup.ps1` | Preparam o ambiente (Linux/macOS e Windows) |
| `executar.sh` / `executar.ps1` | Abrem ou executam o notebook |
| `demo_colab.ipynb` | Abre a demonstração interativa no Colab, com link público |
| `space/` | App web (Gradio) usada na demonstração; pronta para o Hugging Face Spaces |
| `apresentacao.pdf` | Slides: problema, solução e resultados (a adicionar) |

## Referências

- Hugging Face. *Hugging Face Hub*. https://huggingface.co
- Qwen Team. *Qwen3-1.7B* (model card). https://huggingface.co/Qwen/Qwen3-1.7B
- Yang, A. et al. (2025). *Qwen3 Technical Report*. arXiv:2505.09388. https://huggingface.co/papers/2505.09388
- Hugging Face. *smolagents: documentação*. https://huggingface.co/docs/smolagents
- Hugging Face. *Introducing smolagents* (blog). https://huggingface.co/blog/smolagents
- Hugging Face. *Transformers: Tool use (chat templates com ferramentas)*. https://huggingface.co/docs/transformers/chat_extras
- Hugging Face. *AI Agents Course*. https://huggingface.co/learn/agents-course
- Yao, S. et al. (2023). *ReAct: Synergizing Reasoning and Acting in Language Models*. ICLR 2023. arXiv:2210.03629
- Schick, T. et al. (2023). *Toolformer: Language Models Can Teach Themselves to Use Tools*. arXiv:2302.04761
- Wang, X. et al. (2024). *Executable Code Actions Elicit Better LLM Agents* (CodeAct). arXiv:2402.01030
