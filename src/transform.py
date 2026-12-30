import logging
import pandas as pd
from src.config import PROCESSED_DATA_PATH

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

def limpar_texto(serie: pd.Series) -> pd.Series:
    """Remove quebras de linha e espaços duplicados de uma coluna de texto."""
    return (
        serie.fillna("")
        .astype(str)
        .str.replace(r"[\r\n]+", " ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

def transformar_dados(df: pd.DataFrame, salvar: bool = True) -> pd.DataFrame:
    """Aplica limpeza, tipagem e engenharia de atributos básica."""
    df_limpo = df.copy()
    total_inicial = len(df_limpo)

    # 1. Remover duplicados
    df_limpo = df_limpo.drop_duplicates(subset=["id"])
    duplicados_removidos = total_inicial - len(df_limpo)

    # 2. Converter data
    df_limpo["data"] = pd.to_datetime(df_limpo["data"], errors="coerce")
    df_limpo["ano_mes"] = df_limpo["data"].dt.to_period("M").astype(str)

    # 3. Converter nota para numérico
    df_limpo["nota"] = pd.to_numeric(df_limpo["nota"], errors="coerce")

    # 4. Separar local em cidade e uf
    local_split = df_limpo["local"].fillna("").str.split(" - ", n=1, expand=True)
    df_limpo["cidade"] = local_split[0].str.strip()
    df_limpo["uf"] = local_split[1].str.strip() if local_split.shape[1] > 1 else ""

    # 5. Padronizar status e limpar textos
    df_limpo["status"] = df_limpo["status"].fillna("Não Informado").str.strip()
    for col in ["relato", "resposta", "comentario"]:
        df_limpo[col] = limpar_texto(df_limpo[col])

    # Relatório rápido de qualidade de dados no log
    logging.info("--- Resumo de Qualidade de Dados (Transform) ---")
    logging.info(f"Registos iniciais: {total_inicial:,}")
    logging.info(f"Duplicados removidos: {duplicados_removidos:,}")
    logging.info(f"Notas nulas/inválidas: {df_limpo['nota'].isna().sum():,}")
    logging.info(f"Datas nulas/inválidas: {df_limpo['data'].isna().sum():,}")
    logging.info(f"Relatos vazios: {(df_limpo['relato'] == '').sum():,}")

    # 6. Guardar em Parquet
    if salvar:
        PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        df_limpo.to_parquet(PROCESSED_DATA_PATH, index=False)
        logging.info(f"Base limpa guardada em: {PROCESSED_DATA_PATH}")

    return df_limpo


if __name__ == "__main__":
    from src.extract import carregar_e_filtrar_dados

    df_bruto = carregar_e_filtrar_dados()
    df_final = transformar_dados(df_bruto)
    print("\nTipos após transformação:")
    print(df_final[["id", "data", "nota", "cidade", "uf", "status"]].dtypes)
    print("\nDistribuição de status:")
    print(df_final["status"].value_counts())