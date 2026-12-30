import logging
import pandas as pd
from src.config import RAW_DATA_PATH, EMPRESAS_ALVO

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


def carregar_e_filtrar_dados() -> pd.DataFrame:
    """Lê o JSON bruto do Consumidor.gov.br e filtra apenas as empresas alvo."""
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(f"Arquivo bruto não encontrado em: {RAW_DATA_PATH}")

    logging.info("Iniciando leitura do JSON bruto...")
    df_raw = pd.read_json(RAW_DATA_PATH)
    logging.info(f"Total de registros carregados: {len(df_raw):,}")

    # Normaliza espaços extras e caracteres invisíveis (ex: \xa0) antes de filtrar
    df_raw["empresa"] = (
        df_raw["empresa"]
        .astype(str)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    empresas_normalizadas = {e.strip().casefold() for e in EMPRESAS_ALVO}
    df_filtrado = df_raw[
        df_raw["empresa"].str.casefold().isin(empresas_normalizadas)
    ].copy()

    logging.info(f"Registros após filtro de bancos: {len(df_filtrado):,}")

    return df_filtrado


if __name__ == "__main__":
    df = carregar_e_filtrar_dados()
    print("\nResumo por empresa:")
    print(df["empresa"].value_counts())
    print("\nTipos de dados iniciais:")
    print(df.dtypes)