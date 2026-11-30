"""
Interface web (Gradio) do agente de gestão de varejo, para publicar no Hugging Face Spaces.
Quem acessa só precisa de um navegador: o modelo roda no servidor do Space.
"""
import json

import gradio as gr

from agente import DEVICE, MODEL_ID, agente_stream, produtos

EXEMPLOS = [
    "Quais produtos eu preciso repor com urgência?",
    "Qual foi o faturamento e o lucro bruto da loja no último mês?",
    "Quanto preciso investir para comprar 50 carregadores USB-C e qual lucro terei ao revendê-los?",
    "Qual é a margem de lucro do fone de ouvido Bluetooth e quantas unidades ainda tenho em estoque?",
    "Quais produtos preciso repor? Calcule quanto vou gastar para comprar a quantidade sugerida do produto mais urgente.",
]


def _texto(conteudo) -> str:
    # Gradio 6 entrega o conteúdo como lista de blocos [{"type": "text", "text": ...}]; versões antigas, como str.
    if isinstance(conteudo, str):
        return conteudo
    if isinstance(conteudo, list):
        return "\n".join(b.get("text", "") for b in conteudo if isinstance(b, dict) and b.get("type") == "text")
    return ""


def _historico_texto(historico: list) -> list:
    # Mantém só as perguntas e respostas finais das últimas trocas (sem os passos das ferramentas).
    mensagens = []
    for m in historico:
        if m.get("role") in ("user", "assistant") and not (m.get("metadata") or {}).get("title"):
            texto = _texto(m.get("content")).strip()
            if texto:
                mensagens.append({"role": m["role"], "content": texto})
    return mensagens[-6:]


def responder(mensagem: str, historico: list):
    exibicao = []
    pendente = {"role": "assistant", "content": "",
                "metadata": {"title": "🤔 Analisando a pergunta...", "status": "pending"}}
    yield [pendente]

    for evento in agente_stream(mensagem, _historico_texto(historico)):
        if evento["tipo"] == "acao":
            args = json.dumps(evento["argumentos"], ensure_ascii=False)
            exibicao.append({
                "role": "assistant",
                "content": "**Observação (dados reais da loja):**\n```json\n"
                           + json.dumps(evento["resultado"], ensure_ascii=False, indent=2) + "\n```",
                "metadata": {"title": f"🛠️ {evento['ferramenta']}({args})",
                             "duration": round(evento["duracao"], 1), "status": "done"},
            })
            yield exibicao + [pendente]
        else:
            exibicao.append({"role": "assistant", "content": evento["texto"]})
            yield exibicao


DESCRICAO = f"""
Agente de IA (padrão **ReAct**) para a loja fictícia **TechNova**: o LLM
[`{MODEL_ID}`](https://huggingface.co/{MODEL_ID}) interpreta a pergunta, **decide quais ferramentas
(funções Python) chamar**, observa os dados reais e só então responde. Os números vêm sempre do código, nunca do modelo.
Clique em cada passo 🛠️ para ver a ferramenta chamada e o resultado.

{"⚡ Rodando em GPU: cada resposta leva poucos segundos." if DEVICE == "cuda" else "⏳ Rodando em CPU: cada resposta leva de ~10 s a ~1 min."}
"""

with gr.Blocks(title="Agente de IA para Gestão de Varejo") as demo:
    gr.Markdown("# 🤗 Agente de IA para Gestão de Varejo")
    gr.Markdown(DESCRICAO)
    with gr.Tab("💬 Agente"):
        # Chat montado à mão (em vez de gr.ChatInterface) para que as perguntas de exemplo
        # continuem visíveis abaixo da conversa depois da primeira pergunta.
        pergunta_atual = gr.State("")
        chat = gr.Chatbot(height=520, show_label=False)
        caixa = gr.Textbox(placeholder="Digite sua pergunta e tecle Enter...", show_label=False, submit_btn=True)
        gr.Markdown("**Perguntas de exemplo** (clique para enviar):")
        botoes_exemplo = [gr.Button(exemplo, size="sm") for exemplo in EXEMPLOS]
        limpar = gr.Button("🗑️ Limpar conversa", size="sm", variant="secondary")

        def adicionar_pergunta(mensagem: str, historico: list):
            mensagem = (mensagem or "").strip()
            if not mensagem:
                return "", historico, ""
            return "", (historico or []) + [{"role": "user", "content": mensagem}], mensagem

        def gerar_resposta(mensagem: str, historico: list):
            if not mensagem:
                yield historico
                return
            anteriores = historico[:-1]  # tudo antes da pergunta que acabou de ser adicionada
            for parcial in responder(mensagem, anteriores):
                yield historico + parcial

        def enviar(gatilho, entrada):
            # Mesmo fluxo para Enter na caixa e para clique num exemplo:
            # mostra a pergunta na hora e depois transmite os passos do agente.
            gatilho(adicionar_pergunta, [entrada, chat], [caixa, chat, pergunta_atual], queue=False).then(
                gerar_resposta, [pergunta_atual, chat], chat, concurrency_limit=1  # uma geração por vez
            )

        enviar(caixa.submit, caixa)
        for botao in botoes_exemplo:
            enviar(botao.click, botao)  # o valor do botão é o próprio texto da pergunta
        limpar.click(lambda: ([], ""), None, [chat, caixa], queue=False)
    with gr.Tab("📦 Dados da loja"):
        gr.Markdown("Planilha fictícia consultada pelas ferramentas do agente (vendas = últimos 30 dias).")
        gr.Dataframe(produtos, interactive=False)

if __name__ == "__main__":
    demo.queue().launch()
