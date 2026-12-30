import argparse
import logging
import pandas as pd
from src.ai_triage import executar_triagem_ia
from src.config import PROCESSED_DATA_PATH
from src.extract import carregar_e_filtrar_dados
from src.scoring import calcular_score
from src.transform import transformar_dados

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)


def main():
    parser = argparse.ArgumentParser(description="Pipeline VozDoCliente Triage")
    parser.add_argument(
        "--rapido",
        action="store_true",
        help="Reutiliza o ficheiro Parquet já limpo em vez de ler o JSON bruto.",
    )
    parser.add_argument(
        "--api-real",
        action="store_true",
        help="Chama a API real do Gemini (requer GEMINI_API_KEY no .env).",
    )
    parser.add_argument(
        "--amostra",
        type=int,
        default=10,
        help="Número de casos mais críticos a analisar pela IA (padrão: 10).",
    )
    args = parser.parse_args()

    logging.info("=== Início do Pipeline VozDoCliente ===")

    if args.rapido and PROCESSED_DATA_PATH.exists():
        logging.info(f"Modo rápido ativo: a ler {PROCESSED_DATA_PATH}")
        df_limpo = pd.read_parquet(PROCESSED_DATA_PATH)
    else:
        df_bruto = carregar_e_filtrar_dados()
        df_limpo = transformar_dados(df_bruto, salvar=True)

    df_scored = calcular_score(df_limpo, salvar=True)
    executar_triagem_ia(
        df_scored,
        limite_amostra=args.amostra,
        modo_mock=not args.api_real,
    )

    logging.info("=== Pipeline concluído com sucesso ===")


if __name__ == "__main__":
    main()