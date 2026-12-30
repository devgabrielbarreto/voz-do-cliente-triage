import logging
import re
import numpy as np
import pandas as pd
from src.config import (
    OUTPUT_DIR,
    PALAVRAS_CRITICAS,
    PESOS_SCORING,
    PROCESSED_DATA_PATH,
    QUANTIL_CORTE_IA,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

SCORED_DATA_PATH = PROCESSED_DATA_PATH.parent / "bancos_com_score.parquet"


def normalizar_minmax(matriz: np.ndarray) -> np.ndarray:
    """Normaliza cada coluna de uma matriz NumPy para o intervalo [0, 1]."""
    minimos = matriz.min(axis=0)
    maximos = matriz.max(axis=0)
    amplitudes = maximos - minimos
    # Evita divisão por zero caso alguma coluna seja constante
    return np.where(amplitudes == 0, 0.0, (matriz - minimos) / amplitudes)


def calcular_score(df: pd.DataFrame, salvar: bool = True) -> pd.DataFrame:
    """Calcula o Índice de Criticidade (0 a 100) usando operações vetorizadas."""
    df_score = df.copy()

    # 1. Tratar as notas nulas com a mediana e inverter a escala (nota 1 = mais crítica)
    mediana_nota = df_score["nota"].median()
    nota_tratada = df_score["nota"].fillna(mediana_nota)
    df_score["nota_invertida"] = 6.0 - nota_tratada

    # 2. Flag binária para casos não resolvidos
    df_score["nao_resolvido"] = np.where(
        df_score["status"] == "Não Resolvido", 1.0, 0.0
    )

    # 3. Contagem de palavras críticas no relato e no comentário final
    padrao_regex = r"\b(?:" + "|".join(map(re.escape, PALAVRAS_CRITICAS)) + r")\b"
    texto_completo = (
        df_score["relato"].fillna("") + " " + df_score["comentario"].fillna("")
    )
    df_score["qtd_palavras_criticas"] = texto_completo.str.count(
        padrao_regex, flags=re.IGNORECASE
    )

    # 4. Tamanho do relato com transformação logarítmica para suavizar outliers
    df_score["tamanho_relato"] = np.log1p(df_score["relato"].str.len().to_numpy())

    # 5. Montar matriz de features e aplicar pesos via produto escalar (np.dot)
    colunas_features = [
        "nota_invertida",
        "nao_resolvido",
        "qtd_palavras_criticas",
        "tamanho_relato",
    ]
    matriz_x = df_score[colunas_features].to_numpy(dtype=float)
    matriz_norm = normalizar_minmax(matriz_x)

    vetor_pesos = np.array([PESOS_SCORING[col] for col in colunas_features], dtype=float)
    df_score["score_criticidade"] = np.round(np.dot(matriz_norm, vetor_pesos) * 100, 2)

    # 6. Definir corte do top 5% mais crítico para triagem de IA
    linha_corte = float(np.quantile(df_score["score_criticidade"], QUANTIL_CORTE_IA))
    df_score["enviar_para_ia"] = df_score["score_criticidade"] >= linha_corte

    total_ia = int(df_score["enviar_para_ia"].sum())
    pct_economia = (1 - (total_ia / len(df_score))) * 100

    logging.info("--- Resumo do Motor de Scoring (NumPy) ---")
    logging.info(f"Notas nulas imputadas com mediana ({mediana_nota:.1f})")
    logging.info(f"Score médio geral: {df_score['score_criticidade'].mean():.2f}")
    logging.info(f"Linha de corte (P{int(QUANTIL_CORTE_IA * 100)}): {linha_corte:.2f}")
    logging.info(
        f"Casos selecionados para IA: {total_ia:,} de {len(df_score):,} "
        f"(redução de {pct_economia:.1f}%)"
    )

    if salvar:
        df_score.to_parquet(SCORED_DATA_PATH, index=False)
        logging.info(f"Base com score guardada em: {SCORED_DATA_PATH}")

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        top_criticos = df_score[df_score["enviar_para_ia"]].sort_values(
            by="score_criticidade", ascending=False
        )
        top_criticos.to_csv(
            OUTPUT_DIR / "casos_criticos.csv", index=False, encoding="utf-8-sig"
        )
        logging.info(f"5% mais críticos exportado: {OUTPUT_DIR / 'casos_5_pct_criticos.csv'}")

    return df_score


if __name__ == "__main__":
    df_limpo = pd.read_parquet(PROCESSED_DATA_PATH)
    df_resultado = calcular_score(df_limpo)

    print("\nRanking de criticidade média por banco:")
    resumo_bancos = (
        df_resultado.groupby("empresa")
        .agg(
            total_reclamacoes=("id", "count"),
            score_medio=("score_criticidade", "mean"),
            pct_nao_resolvido=("nao_resolvido", lambda s: s.mean() * 100),
            casos_top_5=("enviar_para_ia", "sum"),
        )
        .round(2)
        .sort_values(by="score_medio", ascending=False)
    )
    print(resumo_bancos)