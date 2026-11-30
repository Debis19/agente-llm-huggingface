---
title: Agente de IA para Gestão de Varejo
emoji: 🤗
colorFrom: yellow
colorTo: indigo
sdk: gradio
sdk_version: 6.32.0
python_version: "3.12"
app_file: app.py
pinned: false
license: apache-2.0
short_description: Agente ReAct com Qwen3-1.7B e ferramentas Python
preload_from_hub:
  - Qwen/Qwen3-1.7B
---

# Agente de IA para Gestão de Varejo 🤗

Demonstração interativa do projeto da atividade **Semana #10, tópico LLM Agents**.

O dono de uma loja pergunta em linguagem natural (*"quais produtos preciso repor?"*, *"quanto vou investir para comprar 50 carregadores?"*). O LLM [`Qwen/Qwen3-1.7B`](https://huggingface.co/Qwen/Qwen3-1.7B) decide quais ferramentas (funções Python sobre os dados da loja) chamar, observa os resultados e responde com base neles. Os números vêm sempre do código, nunca do modelo.

- `agente.py`: dados da loja, ferramentas e ciclo ReAct (🤗 Transformers), o mesmo da Parte 1 do notebook.
- `app.py`: interface Gradio que mostra cada passo do agente (ferramenta chamada → observação → resposta).

O notebook completo, com a versão em `smolagents` e a avaliação automática, está no repositório do GitHub do projeto.
