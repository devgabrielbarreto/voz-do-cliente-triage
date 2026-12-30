import json
import logging
import os
from datetime import datetime
import pandas as pd
from src.config import OUTPUT_DIR
from src.scoring import SCORED_DATA_PATH

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

# Heurística padrão (~4 caracteres por token em português) e custo ilustrativo
CHARS_POR_TOKEN = 4
TOKENS_PROMPT_FIXO = 180
TOKENS_SAIDA_ESTIMADOS = 160
PRECO_INPUT_POR_1M_USD = 0.15
PRECO_OUTPUT_POR_1M_USD = 0.60


def estimar_tokens(serie_texto: pd.Series) -> int:
    """Estima o total de tokens de entrada para uma série de textos."""
    total_chars = int(serie_texto.fillna("").astype(str).str.len().sum())
    return (total_chars // CHARS_POR_TOKEN) + (len(serie_texto) * TOKENS_PROMPT_FIXO)


def calcular_custo_usd(tokens_entrada: int, qtd_chamadas: int) -> float:
    """Calcula o custo estimado em USD para um volume de chamadas à LLM."""
    tokens_saida = qtd_chamadas * TOKENS_SAIDA_ESTIMADOS
    custo_in = (tokens_entrada / 1_000_000) * PRECO_INPUT_POR_1M_USD
    custo_out = (tokens_saida / 1_000_000) * PRECO_OUTPUT_POR_1M_USD
    return round(custo_in + custo_out, 4)


def analisar_caso_mock(row: pd.Series) -> dict:
    """Gera uma análise simulada para execução sem chave de API."""
    return {
        "id": int(row["id"]),
        "empresa": row["empresa"],
        "score_criticidade": float(row["score_criticidade"]),
        "resumo_executivo": (
            f"[MOCK] Reclamação de alta criticidade ({row['score_criticidade']:.2f}) "
            f"com status '{row['status']}' e {int(row['qtd_palavras_criticas'])} "
            "termo(s) de risco jurídico/reputacional."
        ),
        "prioridade_acao": "Imediata" if row["score_criticidade"] >= 75 else "Alta",
        "sugestao_resposta": (
            "[MOCK] Acionar equipa de ouvidoria para revisão prioritária, "
            "validar evidências do relato e responder de forma personalizada."
        ),
    }


def analisar_caso_gemini(row: pd.Series, client, modelo: str) -> dict:
    """Envia um único caso crítico para a API Gemini e devolve JSON estruturado."""
    prompt = f"""
És um analista sénior de ouvidoria bancária. Analisa a reclamação abaixo e responde APENAS em JSON válido com as chaves: "resumo_executivo", "prioridade_acao" ("Imediata" ou "Alta") e "sugestao_resposta" (máx. 3 frases, tom empático e objetivo).

Empresa: {row['empresa']}
Status: {row['status']}
Nota: {row['nota']}
Relato: {row['relato'][:1500]}
Comentário final: {row['comentario'][:500]}
""".strip()

    resposta = client.models.generate_content(model=modelo, contents=prompt)
    texto = resposta.text.strip().removeprefix("```json").removesuffix("```").strip()
    dados = json.loads(texto)

    return {
        "id": int(row["id"]),
        "empresa": row["empresa"],
        "score_criticidade": float(row["score_criticidade"]),
        "resumo_executivo": dados.get("resumo_executivo", ""),
        "prioridade_acao": dados.get("prioridade_acao", "Alta"),
        "sugestao_resposta": dados.get("sugestao_resposta", ""),
    }


def executar_triagem_ia(
    df_scored: pd.DataFrame,
    limite_amostra: int = 10,
    modo_mock: bool = True,
) -> dict:
    """Calcula a poupança de tokens e executa a triagem no topo dos casos críticos."""
    texto_todos = df_scored["relato"].fillna("") + " " + df_scored["comentario"].fillna("")
    df_top = df_scored[df_scored["enviar_para_ia"]].sort_values(
        by="score_criticidade", ascending=False
    )
    texto_top = df_top["relato"].fillna("") + " " + df_top["comentario"].fillna("")

    tokens_sem_filtro = estimar_tokens(texto_todos)
    tokens_com_filtro = estimar_tokens(texto_top)
    custo_sem_filtro = calcular_custo_usd(tokens_sem_filtro, len(df_scored))
    custo_com_filtro = calcular_custo_usd(tokens_com_filtro, len(df_top))
    economia_pct = round((1 - (tokens_com_filtro / tokens_sem_filtro)) * 100, 2)

    relatorio_economia = {
        "data_execucao": datetime.now().isoformat(timespec="seconds"),
        "modo": "mock" if modo_mock else "api_real",
        "total_registros_base": int(len(df_scored)),
        "total_selecionados_criticos": int(len(df_top)),
        "amostra_analisada_nesta_execucao": int(min(limite_amostra, len(df_top))),
        "tokens_estimados_sem_filtro": tokens_sem_filtro,
        "tokens_estimados_com_filtro": tokens_com_filtro,
        "reducao_tokens_pct": economia_pct,
        "custo_estimado_sem_filtro_usd": custo_sem_filtro,
        "custo_estimado_com_filtro_usd": custo_com_filtro,
        "economia_estimada_usd": round(custo_sem_filtro - custo_com_filtro, 4),
    }

    logging.info("--- Relatório de Economia de IA (Triagem NumPy) ---")
    logging.info(f"Sem filtro: {len(df_scored):,} casos | ~{tokens_sem_filtro:,} tokens | ~USD {custo_sem_filtro:.4f}")
    logging.info(f"Com filtro (5% mais críticos): {len(df_top):,} casos | ~{tokens_com_filtro:,} tokens | ~USD {custo_com_filtro:.4f}")
    logging.info(f"Poupança estimada de tokens: {economia_pct:.2f}% (~USD {relatorio_economia['economia_estimada_usd']:.4f})")

    amostra = df_top.head(limite_amostra)
    resultados = []

    if not modo_mock:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            logging.warning("GEMINI_API_KEY não encontrada. A alternar para modo mock.")
            modo_mock = True
            relatorio_economia["modo"] = "mock (fallback sem chave)"

    if modo_mock:
        for _, row in amostra.iterrows():
            resultados.append(analisar_caso_mock(row))
    else:
        from google import genai

        client = genai.Client()
        modelo = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        for _, row in amostra.iterrows():
            try:
                resultados.append(analisar_caso_gemini(row, client, modelo))
            except Exception as erro:
                logging.error(f"Falha ao analisar ID {row['id']}: {erro}")
                resultados.append(analisar_caso_mock(row))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_DIR / "relatorio_economia_ia.json", "w", encoding="utf-8") as f:
        json.dump(relatorio_economia, f, ensure_ascii=False, indent=2)

    with open(OUTPUT_DIR / "triagem_ia_resultado.json", "w", encoding="utf-8") as f:
        json.dump(resultados, f, ensure_ascii=False, indent=2)

    logging.info(f"Relatórios guardados em: {OUTPUT_DIR}")
    return {"economia": relatorio_economia, "analises": resultados}


if __name__ == "__main__":
    df_com_score = pd.read_parquet(SCORED_DATA_PATH)
    executar_triagem_ia(df_com_score, limite_amostra=10, modo_mock=True)