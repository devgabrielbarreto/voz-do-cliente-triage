import logging
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from src.config import BASE_DIR, QUANTIL_CORTE_IA
from src.scoring import SCORED_DATA_PATH

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

ASSETS_DIR = BASE_DIR / "assets"

# Paleta executiva (destaque apenas onde está o insight)
COR_ALERTA = "#DC2626"   # Vermelho para criticidade / 5% mais críticos
COR_VOLUME = "#1D4ED8"   # Azul para volume geral
COR_NEUTRA = "#CBD5E1"   # Cinza claro para barras de comparação
COR_TEXTO = "#0F172A"
COR_MUTED = "#475569"

NOMES_CURTOS = {
    "Caixa Econômica Federal": "Caixa",
    "Banco Itaú Unibanco": "Itaú",
    "Banco do Brasil": "Banco do Brasil",
    "Nubank": "Nubank",
    "Banco Pan": "Banco Pan",
}


def fmt_int(valor: float) -> str:
    return f"{int(round(valor)):,}".replace(",", ".")


def fmt_dec(valor: float, casas: int = 2) -> str:
    return f"{valor:.{casas}f}".replace(".", ",")


def estilizar_eixo_barras(ax: plt.Axes) -> None:
    """Remove poluição visual de gráficos de barras horizontais."""
    for lado in ("top", "right", "bottom"):
        ax.spines[lado].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.xaxis.set_visible(False)
    ax.tick_params(axis="y", length=0, pad=8, labelsize=11, colors=COR_TEXTO)
    ax.set_facecolor("white")


def grafico_score_medio(df: pd.DataFrame) -> None:
    """Gráfico 1: Criticidade média por banco e taxa de não resolução."""
    resumo = (
        df.groupby("empresa_curta", as_index=False)
        .agg(
            score_medio=("score_criticidade", "mean"),
            pct_nao_resolvido=("nao_resolvido", lambda s: s.mean() * 100),
        )
        .sort_values("score_medio", ascending=True)
        .reset_index(drop=True)
    )

    media_geral = df["score_criticidade"].mean()
    # Destaca os 2 bancos no topo do ranking
    cores = [
        COR_ALERTA if i >= len(resumo) - 2 else COR_NEUTRA
        for i in range(len(resumo))
    ]

    fig, ax = plt.subplots(figsize=(9.8, 5.0), facecolor="white")
    barras = ax.barh(
        resumo["empresa_curta"],
        resumo["score_medio"],
        color=cores,
        height=0.58,
        zorder=2,
    )

    # Linha da média interrompida logo abaixo do rótulo no topo
    topo_linha = len(resumo) - 0.45
    ax.plot(
        [media_geral, media_geral],
        [-0.45, topo_linha],
        color=COR_MUTED,
        linestyle="--",
        linewidth=1.4,
        zorder=3,
    )
    ax.text(
        media_geral,
        topo_linha + 0.09,
        f"Média geral: {fmt_dec(media_geral)}",
        color=COR_MUTED,
        fontsize=9.5,
        fontweight="bold",
        ha="center",
        va="bottom",
        zorder=4,
    )

    for i, (barra, (_, row)) in enumerate(zip(barras, resumo.iterrows())):
        largura = barra.get_width()
        ax.text(
            largura + 0.9,
            barra.get_y() + barra.get_height() / 2,
            f"{fmt_dec(largura)}  ({fmt_dec(row['pct_nao_resolvido'], 1)}% não resolv.)",
            va="center",
            fontsize=10,
            color=COR_TEXTO,
            fontweight="bold" if i >= len(resumo) - 2 else "normal",
            zorder=4,
            bbox=dict(boxstyle="square,pad=0.18", facecolor="white", edgecolor="none"),
        )

    estilizar_eixo_barras(ax)
    ax.set_xlim(0, resumo["score_medio"].max() * 1.50)
    ax.set_ylim(-0.55, len(resumo) - 0.05)

    fig.text(
        0.04, 0.94,
        "Nubank e Banco Pan lideram o índice de criticidade média",
        fontsize=14, fontweight="bold", color=COR_TEXTO,
    )
    fig.text(
        0.04, 0.88,
        f"Índice de Criticidade (0 a 100) e percentual de casos não resolvidos | n = {fmt_int(len(df))}",
        fontsize=10, color=COR_MUTED,
    )

    fig.tight_layout(rect=[0.02, 0.02, 0.98, 0.84])
    caminho = ASSETS_DIR / "01_score_medio_bancos.png"
    fig.savefig(caminho, dpi=180, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    logging.info(f"Gráfico salvo: {caminho.name}")


def grafico_volume_vs_top5(df: pd.DataFrame) -> None:
    """Gráfico 2: Comparação lado a lado entre volume total e 5% mais críticos."""
    resumo = df.groupby("empresa_curta", as_index=False).agg(
        total=("id", "count"),
        top5=("enviar_para_ia", "sum"),
    )
    total_geral = resumo["total"].sum()
    total_top5 = resumo["top5"].sum()

    vol = resumo.sort_values("total", ascending=True).reset_index(drop=True)
    top = resumo.sort_values("top5", ascending=True).reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), facecolor="white")

    # Painel esquerdo: Volume Total
    cores_vol = [COR_VOLUME if i == len(vol) - 1 else COR_NEUTRA for i in range(len(vol))]
    b1 = ax1.barh(vol["empresa_curta"], vol["total"], color=cores_vol, height=0.58)
    for i, (barra, (_, row)) in enumerate(zip(b1, vol.iterrows())):
        pct = (row["total"] / total_geral) * 100
        ax1.text(
            barra.get_width() + total_geral * 0.008,
            barra.get_y() + barra.get_height() / 2,
            f"{fmt_int(row['total'])} ({fmt_dec(pct, 1)}%)",
            va="center",
            fontsize=9.8,
            color=COR_TEXTO,
            fontweight="bold" if i == len(vol) - 1 else "normal",
        )
    estilizar_eixo_barras(ax1)
    ax1.set_xlim(0, vol["total"].max() * 1.45)
    ax1.set_title(
        f"Volume total ({fmt_int(total_geral)} casos)",
        loc="left", fontsize=11.5, fontweight="bold", color=COR_TEXTO, pad=10,
    )

    # Painel direito: 5% mais críticos (IA)
    cores_top = [COR_ALERTA if i == len(top) - 1 else COR_NEUTRA for i in range(len(top))]
    b2 = ax2.barh(top["empresa_curta"], top["top5"], color=cores_top, height=0.58)
    for i, (barra, (_, row)) in enumerate(zip(b2, top.iterrows())):
        pct = (row["top5"] / total_top5) * 100
        ax2.text(
            barra.get_width() + total_top5 * 0.008,
            barra.get_y() + barra.get_height() / 2,
            f"{fmt_int(row['top5'])} ({fmt_dec(pct, 1)}%)",
            va="center",
            fontsize=9.8,
            color=COR_TEXTO,
            fontweight="bold" if i == len(top) - 1 else "normal",
        )
    estilizar_eixo_barras(ax2)
    ax2.set_xlim(0, top["top5"].max() * 1.45)
    ax2.set_title(
        f"5% mais críticos ({fmt_int(total_top5)} casos)",
        loc="left", fontsize=11.5, fontweight="bold", color=COR_TEXTO, pad=10,
    )

    fig.text(
        0.03, 0.95,
        "Volume total não reflete a concentração de casos extremos",
        fontsize=14, fontweight="bold", color=COR_TEXTO,
    )
    fig.text(
        0.03, 0.89,
        "Caixa lidera em total de reclamações, mas Itaú concentra mais de 1/4 da fila enviada à IA",
        fontsize=10, color=COR_MUTED,
    )

    fig.subplots_adjust(left=0.13, right=0.97, top=0.76, bottom=0.06, wspace=0.40)
    caminho = ASSETS_DIR / "02_volume_vs_top5.png"
    fig.savefig(caminho, dpi=180, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    logging.info(f"Gráfico salvo: {caminho.name}")


def grafico_distribuicao_p95(df: pd.DataFrame) -> None:
    """Gráfico 3: Distribuição do score e corte do percentil 95."""
    scores = df["score_criticidade"]
    corte = float(np.quantile(scores, QUANTIL_CORTE_IA))
    qtd_ia = int(df["enviar_para_ia"].sum())
    qtd_fora = len(df) - qtd_ia
    pct_corte = int(QUANTIL_CORTE_IA * 100)

    fig, ax = plt.subplots(figsize=(10, 4.6), facecolor="white")
    bins = np.arange(0, 102.5, 2.5)
    contagens, bordas, barras = ax.hist(
        scores, bins=bins, edgecolor="white", linewidth=0.7
    )

    for esq, dir_, barra in zip(bordas[:-1], bordas[1:], barras):
        centro = (esq + dir_) / 2
        barra.set_facecolor(COR_ALERTA if centro >= corte else COR_NEUTRA)

    y_max = contagens.max()
    ax.set_ylim(0, y_max * 1.24)
    ax.set_xlim(0, 100)

    ax.axvline(corte, color=COR_TEXTO, linestyle="--", linewidth=1.6)
    ax.text(
        corte - 1.2,
        y_max * 1.08,
        f"Corte P{pct_corte} = {fmt_dec(corte)}",
        ha="right", va="bottom", fontsize=10, fontweight="bold", color=COR_TEXTO,
    )

    ax.text(
        34, y_max * 0.88,
        f"{pct_corte}% filtrados pelo NumPy\n({fmt_int(qtd_fora)} casos)",
        ha="center", va="center", fontsize=9.8, color=COR_MUTED,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#F8FAFC", edgecolor="#E2E8F0"),
    )
    ax.text(
        85, y_max * 0.50,
        f"{100 - pct_corte}% mais críticos\n({fmt_int(qtd_ia)} casos → IA)",
        ha="center", va="center", fontsize=10, fontweight="bold", color=COR_ALERTA,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#FEF2F2", edgecolor="#FECACA"),
    )

    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color("#94A3B8")
    ax.set_xlabel("Índice de Criticidade (0 a 100)", fontsize=10.5, color=COR_TEXTO, labelpad=8)
    ax.set_ylabel("Quantidade de reclamações", fontsize=10.5, color=COR_TEXTO, labelpad=8)
    ax.tick_params(colors=COR_MUTED)
    ax.grid(axis="y", linestyle=":", color="#E2E8F0", zorder=0)
    ax.set_axisbelow(True)

    fig.text(
        0.04, 0.94,
        "Triagem matemática elimina 95% do volume antes da IA",
        fontsize=14, fontweight="bold", color=COR_TEXTO,
    )
    fig.text(
        0.04, 0.88,
        "Apenas a cauda superior de risco (acima do percentil 95) segue para resumo e resposta via Gemini",
        fontsize=10, color=COR_MUTED,
    )

    fig.tight_layout(rect=[0.02, 0.02, 0.98, 0.85])
    caminho = ASSETS_DIR / "03_distribuicao_score_p95.png"
    fig.savefig(caminho, dpi=180, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    logging.info(f"Gráfico salvo: {caminho.name}")


def gerar_todos_graficos() -> None:
    if not SCORED_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Base com score não encontrada em {SCORED_DATA_PATH}. "
            "Rode 'python main.py' antes de gerar os gráficos."
        )

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(SCORED_DATA_PATH)
    df["empresa_curta"] = df["empresa"].map(lambda x: NOMES_CURTOS.get(x, x))

    grafico_score_medio(df)
    grafico_volume_vs_top5(df)
    grafico_distribuicao_p95(df)
    logging.info(f"Todos os gráficos foram salvos em: {ASSETS_DIR}")


if __name__ == "__main__":
    gerar_todos_graficos()