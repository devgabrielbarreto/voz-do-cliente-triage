from pathlib import Path

# Caminhos do projeto
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "consumidor_gov_relatos_raw.json"
PROCESSED_DATA_PATH = BASE_DIR / "data" / "processed" / "bancos_limpo.parquet"
OUTPUT_DIR = BASE_DIR / "data" / "output"

# Recorte de negócio: Bancos (Serasa Experian excluída por ser birô de crédito)
EMPRESAS_ALVO = [
    "Caixa Econômica Federal",
    "Banco Itaú Unibanco",
    "Banco do Brasil",
    "Nubank",
    "Banco Pan",
]

# Palavras-chave de alto risco jurídico/reputacional (para a etapa de scoring)
PALAVRAS_CRITICAS = [
    "fraude", "golpe", "procon", "advogado", "processo",
    "bacen", "banco central", "justiça", "boletim de ocorrência",
    "indevida", "bloqueio", "bloqueada", "clone", "clonado",
]

# Pesos para o Índice de Criticidade (devem somar 1.0)
PESOS_SCORING = {
    "nota_invertida": 0.35,      # Nota 1 pesa mais que nota 5
    "nao_resolvido": 0.30,       # Flag binária (1 = Não Resolvido, 0 = Resolvido)
    "qtd_palavras_criticas": 0.25,
    "tamanho_relato": 0.10,
}

# Percentil de corte para envio à IA (0.95 = top 5% mais críticos)
QUANTIL_CORTE_IA = 0.95