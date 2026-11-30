"""
Agente de IA para gestão de varejo (loja fictícia TechNova).

Mesma lógica da Parte 1 do notebook agente_llm_huggingface.ipynb: dados da loja, ferramentas
determinísticas e ciclo ReAct implementado com 🤗 Transformers + Qwen3-1.7B. Aqui o ciclo é um
gerador, para que a interface mostre cada passo (ação → observação) enquanto o agente trabalha.
"""
import json
import os
import re
import time

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

MODEL_ID = "Qwen/Qwen3-1.7B"

# --------------------------------------------------------------------------------------
# Dados da loja
# --------------------------------------------------------------------------------------
produtos = pd.DataFrame(
    [
        # produto,                    categoria,     custo,   venda, estoque, mínimo, vendas 30d
        ("Fone de ouvido Bluetooth",   "Áudio",        45.00,  119.90,   8,  15,  42),
        ("Caixa de som portátil",      "Áudio",        80.00,  189.90,  12,   6,  14),
        ("Carregador USB-C 20W",       "Energia",      18.00,   59.90,   5,  20,  65),
        ("Power bank 10000mAh",        "Energia",      52.00,  129.90,  22,  10,  18),
        ("Cabo USB-C 1m",              "Acessórios",    6.50,   29.90,  70,  30,  88),
        ("Película de vidro",          "Acessórios",    2.80,   24.90,  25,  40, 120),
        ("Capinha de silicone",        "Acessórios",    7.00,   39.90,  60,  25,  75),
        ("Mouse sem fio",              "Periféricos",  28.00,   79.90,   9,  10,  21),
        ("Teclado mecânico",           "Periféricos", 150.00,  329.90,   7,   3,   6),
        ("Smartwatch fitness",         "Wearables",    95.00,  249.90,   3,   5,  11),
    ],
    columns=["produto", "categoria", "preco_custo", "preco_venda", "estoque_atual", "estoque_minimo", "vendas_30d"],
)

# --------------------------------------------------------------------------------------
# Ferramentas (somente leitura; os números vêm sempre do código, nunca do modelo)
# --------------------------------------------------------------------------------------
def _variantes(palavra: str) -> set:
    # Tratamento simples de plural em português: "carregadores" -> "carregador".
    v = {palavra}
    if palavra.endswith("es"):
        v.add(palavra[:-2])
    if palavra.endswith("s"):
        v.add(palavra[:-1])
    return v


def _buscar_produto(nome_produto: str):
    # Busca tolerante: primeiro por trecho do nome; senão, pelo produto com mais palavras em comum.
    termo = str(nome_produto).strip().lower()
    nomes = produtos["produto"].str.lower()
    exato = produtos[nomes.str.contains(termo, regex=False)]
    if not exato.empty:
        return exato.iloc[0]
    palavras = [p for p in re.split(r"\W+", termo) if len(p) > 2]
    pontos = nomes.apply(lambda nome: sum(any(v in nome for v in _variantes(p)) for p in palavras))
    return produtos.loc[pontos.idxmax()] if pontos.max() > 0 else None


def consultar_produto(nome_produto: str) -> dict:
    '''
    Consulta os dados de um produto da loja: preço de custo, preço de venda, margem de lucro, estoque atual, estoque mínimo e vendas dos últimos 30 dias.

    Args:
        nome_produto: Nome (ou parte do nome) do produto. Exemplos: "fone", "carregador", "mouse".
    '''
    p = _buscar_produto(nome_produto)
    if p is None:
        return {"erro": f"Produto '{nome_produto}' não encontrado.", "produtos_disponiveis": produtos["produto"].tolist()}
    return {
        "produto": p["produto"],
        "categoria": p["categoria"],
        "preco_custo": float(p["preco_custo"]),
        "preco_venda": float(p["preco_venda"]),
        "margem_percentual": round(float((p["preco_venda"] - p["preco_custo"]) / p["preco_venda"] * 100), 1),
        "estoque_atual": int(p["estoque_atual"]),
        "estoque_minimo": int(p["estoque_minimo"]),
        "vendas_30d": int(p["vendas_30d"]),
    }


def listar_produtos_para_repor() -> dict:
    '''
    Lista os produtos com estoque atual abaixo do estoque mínimo. O campo prioridade indica a urgência (1 = mais urgente, com menos dias de estoque restantes) e quantidade_sugerida cobre 30 dias de vendas mais o estoque mínimo.
    '''
    df = produtos[produtos["estoque_atual"] < produtos["estoque_minimo"]].copy()
    if df.empty:
        return {"produtos_para_repor": [], "mensagem": "Nenhum produto precisa de reposição."}
    df["dias_de_estoque"] = (df["estoque_atual"] / (df["vendas_30d"] / 30)).round(1)
    df["quantidade_sugerida"] = df["vendas_30d"] + df["estoque_minimo"] - df["estoque_atual"]
    df = df.sort_values("dias_de_estoque")
    return {
        "produtos_para_repor": [
            {
                "prioridade": prioridade,
                "produto": r.produto,
                "estoque_atual": int(r.estoque_atual),
                "estoque_minimo": int(r.estoque_minimo),
                "dias_de_estoque": float(r.dias_de_estoque),
                "quantidade_sugerida": int(r.quantidade_sugerida),
            }
            for prioridade, r in enumerate(df.itertuples(), start=1)
        ]
    }


def calcular_custo_compra(nome_produto: str, quantidade: int) -> dict:
    '''
    Calcula o investimento necessário para comprar uma quantidade de um produto do fornecedor e o lucro bruto esperado ao revender essas unidades.

    Args:
        nome_produto: Nome (ou parte do nome) do produto.
        quantidade: Quantidade de unidades a comprar. Se o usuário informou uma quantidade, use exatamente esse número.
    '''
    p = _buscar_produto(nome_produto)
    if p is None:
        return {"erro": f"Produto '{nome_produto}' não encontrado.", "produtos_disponiveis": produtos["produto"].tolist()}
    q = int(quantidade)
    if q <= 0:
        return {"erro": "A quantidade deve ser um número inteiro positivo."}
    investimento = q * float(p["preco_custo"])
    receita = q * float(p["preco_venda"])
    return {
        "produto": p["produto"],
        "quantidade": q,
        "investimento_total": round(investimento, 2),
        "receita_esperada": round(receita, 2),
        "lucro_bruto_esperado": round(receita - investimento, 2),
    }


def relatorio_financeiro(categoria: str = "todas") -> dict:
    '''
    Gera o relatório financeiro dos últimos 30 dias: faturamento, custo das mercadorias vendidas, lucro bruto e margem bruta, da loja inteira ou de uma categoria.

    Args:
        categoria: Categoria dos produtos ("Áudio", "Energia", "Acessórios", "Periféricos", "Wearables") ou "todas" para a loja inteira.
    '''
    df = produtos
    if categoria and categoria.strip().lower() not in ("todas", "todos", "geral", "loja"):
        df = produtos[produtos["categoria"].str.lower() == categoria.strip().lower()]
        if df.empty:
            return {"erro": f"Categoria '{categoria}' não existe.", "categorias_disponiveis": sorted(produtos["categoria"].unique().tolist())}
    faturamento = float((df["preco_venda"] * df["vendas_30d"]).sum())
    custo = float((df["preco_custo"] * df["vendas_30d"]).sum())
    return {
        "categoria": categoria,
        "faturamento": round(faturamento, 2),
        "custo_mercadorias": round(custo, 2),
        "lucro_bruto": round(faturamento - custo, 2),
        "margem_bruta_percentual": round((faturamento - custo) / faturamento * 100, 1),
    }


# Registro (lista branca): o agente só pode executar o que está aqui.
FERRAMENTAS = {f.__name__: f for f in (consultar_produto, listar_produtos_para_repor, calcular_custo_compra, relatorio_financeiro)}

SYSTEM_PROMPT = (
    "Você é o assistente de gestão da TechNova, uma loja de eletrônicos. "
    "Você TEM acesso aos dados da loja por meio das ferramentas.\n"
    "Regras:\n"
    "1. Para qualquer pergunta sobre produtos, estoque, preços, margens, vendas ou finanças, chame SEMPRE a ferramenta adequada antes de responder.\n"
    "2. Nunca peça ao usuário informações que as ferramentas podem fornecer.\n"
    "3. Nunca invente nem suponha números: use apenas os resultados das ferramentas.\n"
    "4. Respeite exatamente os produtos e as quantidades informados pelo usuário.\n"
    "5. Não faça contas de cabeça: para investimento, custo ou lucro de uma compra, use a ferramenta calcular_custo_compra.\n"
    "6. Quando o argumento de uma ferramenta depender do resultado de outra, chame primeiro a ferramenta que fornece o dado "
    "e aguarde o resultado; nunca chame as duas ao mesmo tempo.\n"
    "7. Com os dados em mãos, responda em português, de forma objetiva, e formate valores em reais no padrão "
    "brasileiro (ex.: R$ 1.440,00)."
)

# --------------------------------------------------------------------------------------
# Modelo
# --------------------------------------------------------------------------------------
def _escolher_dispositivo_e_dtype():
    if torch.cuda.is_available():
        return "cuda", (torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float32)
    if os.environ.get("AGENTE_DTYPE"):  # ex.: AGENTE_DTYPE=bfloat16 para economizar memória em CPU
        return "cpu", getattr(torch, os.environ["AGENTE_DTYPE"])
    return "cpu", torch.float32


DEVICE, DTYPE = _escolher_dispositivo_e_dtype()
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
llm = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=DTYPE, device_map=DEVICE)
llm.eval()
config_geracao = GenerationConfig(
    do_sample=False,  # decodificação gulosa: previsibilidade vale mais que criatividade
    max_new_tokens=512,
    eos_token_id=llm.generation_config.eos_token_id,
    pad_token_id=llm.generation_config.pad_token_id,
)

PADRAO_TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def gerar(mensagens: list) -> str:
    entradas = tokenizer.apply_chat_template(
        mensagens,
        tools=list(FERRAMENTAS.values()),
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=True,
        return_tensors="pt",
    ).to(llm.device)
    with torch.inference_mode():
        saida = llm.generate(**entradas, generation_config=config_geracao)
    texto = tokenizer.decode(saida[0, entradas["input_ids"].shape[1]:], skip_special_tokens=True)
    return re.sub(r"<think>.*?</think>", "", texto, flags=re.S).strip()


def extrair_chamadas(texto: str) -> list:
    chamadas = []
    for bloco in PADRAO_TOOL_CALL.findall(texto):
        try:
            dados = json.loads(bloco)
            chamadas.append({"name": dados["name"], "arguments": dados.get("arguments", {}) or {}})
        except (json.JSONDecodeError, KeyError, TypeError):
            continue
    return chamadas


def executar_ferramenta(nome: str, argumentos: dict) -> dict:
    if nome not in FERRAMENTAS:
        return {"erro": f"Ferramenta '{nome}' não existe. Disponíveis: {list(FERRAMENTAS)}"}
    try:
        return FERRAMENTAS[nome](**argumentos)
    except Exception as e:
        return {"erro": f"{type(e).__name__}: {e}"}


def agente_stream(pergunta: str, historico: list | None = None, max_passos: int = 6):
    """
    Ciclo ReAct como gerador. Emite eventos:
      {"tipo": "acao", "ferramenta", "argumentos", "resultado", "duracao"}
      {"tipo": "final", "texto", "duracao"}
    `historico` são mensagens anteriores da conversa ({"role": "user"|"assistant", "content": str}).
    """
    mensagens = [{"role": "system", "content": SYSTEM_PROMPT}, *(historico or []), {"role": "user", "content": pergunta}]
    for _ in range(max_passos):
        inicio = time.perf_counter()
        texto = gerar(mensagens)
        chamadas = extrair_chamadas(texto)
        if not chamadas:
            yield {"tipo": "final", "texto": texto, "duracao": time.perf_counter() - inicio}
            return
        mensagens.append({
            "role": "assistant",
            "content": PADRAO_TOOL_CALL.sub("", texto).strip(),
            "tool_calls": [{"type": "function", "function": c} for c in chamadas],
        })
        duracao = time.perf_counter() - inicio
        for c in chamadas:
            resultado = executar_ferramenta(c["name"], c["arguments"])
            mensagens.append({"role": "tool", "name": c["name"], "content": json.dumps(resultado, ensure_ascii=False)})
            yield {"tipo": "acao", "ferramenta": c["name"], "argumentos": c["arguments"],
                   "resultado": resultado, "duracao": duracao}
    yield {"tipo": "final", "texto": "Não consegui concluir dentro do limite de passos. Tente reformular a pergunta.",
           "duracao": 0.0}
