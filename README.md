# VozDoCliente Triage

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-ETL-150458?style=flat&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Scoring-013243?style=flat&logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualiza%C3%A7%C3%A3o-11557C?style=flat)
![Gemini API](https://img.shields.io/badge/Gemini-3.5--flash--lite-4285F4?style=flat&logo=google&logoColor=white)

Pipeline modular de dados e inteligência artificial em Python para **extrair, limpar, pontuar e priorizar reclamações bancárias** do Consumidor.gov.br.

O projeto combina **triagem matemática vetorizada (Pandas + NumPy)** com **IA generativa (API do Gemini)** para enviar ao LLM apenas os **5% mais críticos** da base — reduzindo em **95,0%** o volume de chamadas e em **90,24%** o consumo estimado de tokens.

---

## Problema e Solução

Enviar milhares de reclamações diretamente para um modelo de linguagem (LLM) é caro, lento e ineficiente: grande parte dos relatos já foi resolvida ou não envolve risco jurídico imediato.

Este projeto resolve o gargalo com um **funil em duas etapas**:

1. **Triagem rápida e barata (Pandas + NumPy):** processa toda a base em menos de 1 segundo, padroniza os dados e calcula um **Índice de Criticidade (0 a 100)** para cada registro.
2. **Análise sob demanda (Gemini API):** atua apenas sobre os **5% mais críticos** (acima do percentil 95), gerando um resumo executivo, classificação de prioridade e sugestão de resposta para a equipe de ouvidoria.

---

## Arquitetura do Pipeline

```mermaid
flowchart LR
    A[JSON Bruto<br/>204.031 registros] --> B[src/extract.py<br/>Filtro de 5 bancos<br/>regex + casefold]
    B --> C[src/transform.py<br/>Tipagem, cidade/UF<br/>e checagem de qualidade]
    C --> D[(bancos_limpo.parquet<br/>14.897 registros)]
    D --> E[src/scoring.py<br/>Min-Max + np.dot<br/>Corte P95 = 68,75]
    E --> F[95% filtrados<br/>14.152 casos]
    E --> G[5% mais críticos<br/>745 casos]
    E --> H[src/charts.py<br/>3 gráficos em assets/]
    G --> I[src/ai_triage.py<br/>Gemini API ou modo mock]
    I --> J[(data/output/<br/>JSONs e CSV final)]
```

---

## Estrutura do Projeto

```text
voz-do-cliente-triage/
├── assets/
│   ├── 01_score_medio_bancos.png
│   ├── 02_volume_vs_top5.png
│   └── 03_distribuicao_score_p95.png
├── data/
│   ├── output/
│   │   ├── casos_criticos.csv           # Fila completa dos 5% mais críticos (ignorado pelo Git)
│   │   ├── relatorio_economia_ia.json   # Métricas de redução de tokens e custo estimado
│   │   └── triagem_ia_resultado.json    # Resumos e respostas estruturadas da amostra
│   ├── processed/                       # Arquivos .parquet intermediários (ignorado pelo Git)
│   └── raw/                             # JSON bruto (ignorado pelo Git)
├── notebooks/
│   └── 01_exploracao_rapida.ipynb       # Auditoria, validação do score, análises extras e benchmark
├── src/
│   ├── __init__.py
│   ├── ai_triage.py                     # Cálculo de economia e integração com a API Gemini
│   ├── charts.py                        # Geração automatizada dos gráficos em Matplotlib
│   ├── config.py                        # Caminhos, bancos, palavras-chave, pesos e quantil
│   ├── extract.py                       # Leitura do JSON e filtro padronizado dos bancos
│   ├── scoring.py                       # Motor de criticidade vetorizado em NumPy
│   └── transform.py                     # Limpeza, tipagem e exportação para Parquet
├── .env                                 # Chave da API (nunca versionado)
├── .env.example                         # Modelo de variáveis de ambiente
├── .gitignore
├── main.py                              # Orquestrador CLI (argparse)
├── README.md
└── requirements.txt
```

---

## Metodologia e Decisões Técnicas

### 1. Extração e Qualidade dos Dados (`extract.py` e `transform.py`)
* **Recorte:** 204.031 registros brutos filtrados para **5 instituições bancárias** (Caixa Econômica Federal, Banco Itaú Unibanco, Banco do Brasil, Nubank e Banco Pan), totalizando **14.897 reclamações**.
* **Filtro blindado:** normalização de texto com regex (`\s+` → espaço único), `.strip()` e `.casefold()` antes da comparação, evitando a perda de registros por espaços invisíveis ou diferenças de capitalização (situação real identificada durante a extração do Banco Pan).
* **Controle de qualidade:** 0 duplicados, 0 datas nulas/inválidas, 0 relatos vazios e **12 notas nulas/inválidas** capturadas via `pd.to_numeric(..., errors="coerce")`.
* **Equilíbrio da base:** **7.565** casos `Resolvido` e **7.332** `Não Resolvido`.
* **Formato Parquet (`pyarrow`):** escolhido no lugar de CSV por ser colunar, comprimido, muito mais rápido para leitura e por preservar os tipos das colunas (`int64`, `datetime64[ns]`, `float64`).

### 2. Motor de Criticidade (`scoring.py`)
As 4 variáveis são normalizadas para a escala `[0, 1]` via **Min-Max** e combinadas em uma matriz NumPy com produto escalar (`np.dot`), escalado para **0 a 100**:

| Variável | Tratamento aplicado | Peso |
| :--- | :--- | :---: |
| `nota_invertida` | Imputação das 12 notas nulas pela mediana (`3,0`) e inversão (`6 - nota`) | 35% |
| `nao_resolvido` | Flag binária vetorizada via `np.where` (`1.0` se `Não Resolvido`, senão `0.0`) | 30% |
| `qtd_palavras_criticas` | Contagem via regex com fronteira de palavra (`\b`) em relato + comentário | 25% |
| `tamanho_relato` | Transformação logarítmica (`np.log1p`) para suavizar relatos muito longos | 10% |

$$\text{score} = \left[(\text{nota} \times 0{,}35) + (\text{não resolvido} \times 0{,}30) + (\text{palavras} \times 0{,}25) + (\text{tamanho} \times 0{,}10)\right] \times 100$$

Em vez de um corte fixo, o limite é definido dinamicamente pelo **percentil 95** (`np.quantile(..., 0.95)`), garantindo previsibilidade de custo mesmo que o pipeline seja aplicado a outro setor ou período. Nesta base, a linha de corte foi **68,75 pontos**, selecionando **745 casos**.

### 3. Triagem com IA e Modo *Mock* (`ai_triage.py`)
* Integração via SDK `google-genai` com o modelo **`gemini-3.5-flash-lite`** (atualizado a partir de `gemini-2.5-flash`, indisponível para novos usuários com erro `404`).
* Por padrão, o pipeline executa em **modo *mock*** (`modo_mock=True`) e conta com *fallback* automático caso `GEMINI_API_KEY` não esteja definida ou ocorra erro na chamada — permitindo testar o projeto completo sem chave de API.
* A resposta do modelo passa por limpeza de blocos Markdown antes da conversão com `json.loads()`.

---

## Resultados e Insights

### Ranking por Banco

| Banco | Total de Reclamações | Score Médio | % Não Resolvido | 5% mais críticos | % da fila crítica |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Nubank** | 2.720 | **41,55** | 58,86% | 145 | 19,5% |
| **Banco Pan** | 2.329 | **40,81** | 58,35% | 122 | 16,4% |
| **Banco Itaú Unibanco** | 3.005 | 37,23 | 50,45% | **205** | **27,5%** |
| **Banco do Brasil** | 2.956 | 35,06 | 48,92% | 151 | 20,3% |
| **Caixa Econômica Federal** | **3.887** | 28,94 | 36,27% | 122 | 16,4% |

![Score médio por banco](assets/01_score_medio_bancos.png)

![Volume total vs 5% mais críticos](assets/02_volume_vs_top5.png)

![Distribuição do score e corte P95](assets/03_distribuicao_score_p95.png)

**Principais descobertas:**
* **Volume não é sinônimo de criticidade:** a **Caixa** tem o maior número de reclamações (3.887; 26,1% do total), mas apresenta o menor score médio (28,94) e a menor taxa de não resolução (36,27%).
* **Concentração nos extremos:** embora fique em 3º lugar na média (37,23), o **Itaú** concentra **205 dos 745** casos dos 5% mais críticos (27,5% de toda a fila enviada à IA).
* **Média baixa não elimina risco extremo:** a reclamação de maior score de toda a base pertence à própria Caixa — **ID 4803 (92,95)**, envolvendo golpe via Pix de R$ 1.450,00 com acionamento do MED.
* **Distribuição bimodal:** o histograma revela dois picos bem definidos (em torno de `5–7,5` e `62,5–65`), reflexo do peso combinado da variável binária de resolução (30%) com a nota (35%). Como consequência, a média geral (`35,99`) cai em um vale com poucos registros reais.

### Economia Estimada de Tokens e Custos

| Cenário | Casos enviados | Tokens de entrada estimados | Custo estimado (USD)* |
| :--- | :---: | :---: | :---: |
| Sem filtro (base completa) | 14.897 | ~5.161.134 | ~2,2043 |
| Com triagem (5% mais críticos) | 745 | ~503.535 | ~0,1471 |
| **Redução / Economia** | **-95,0%** | **-90,24%** | **~2,0572** |

*\*Estimativa calculada com a heurística de ~4 caracteres por token em português e tabela de preços ilustrativa definida em `src/ai_triage.py` (US$ 0,15/1M de tokens de entrada e US$ 0,60/1M de saída). A economia de tokens (90,24%) é ligeiramente menor que a redução de volume (95,0%) porque reclamações mais graves tendem a ter relatos mais longos.*

### Amostra de Triagem Real (`gemini-3.5-flash-lite`)

Os 3 casos de maior score validados com a API real (saída completa em `data/output/triagem_ia_resultado.json`):

| ID | Banco | Score | Tema identificado | Prioridade (IA) |
| :---: | :--- | :---: | :--- | :---: |
| `4803` | Caixa Econômica Federal | 92,95 | Golpe via Pix (R$ 1.450,00) com acionamento do MED em 15/03/2024 | Imediata |
| `194080` | Banco do Brasil | 90,88 | Desconto indevido de R$ 946,53 em conta salário em 30/11/2024 | Imediata |
| `203569` | Banco do Brasil | 89,63 | Negativa de reembolso de R$ 1.000,00 referente a golpe Pix em 15/11/2024 | Alta |

---

## Análise Exploratória e Validação (Notebook)

O notebook [notebooks/01_exploracao_rapida.ipynb](notebooks/01_exploracao_rapida.ipynb) funciona como o caderno de laboratório do projeto — já salvo com tabelas e gráficos renderizados para leitura direta no GitHub. Ele documenta as decisões técnicas que deram origem ao pipeline em `src/` e aprofunda análises que não entram nos gráficos principais:

* **Recorte e normalização:** justificativa para a remoção da Serasa Experian (9.573 registros) e recuperação dos 2.329 casos do Banco Pan com regex, `.strip()` e `.casefold()`.
* **Auditoria de qualidade:** verificação de tipos preservados pelo Parquet, 0 duplicados, equilíbrio entre casos resolvidos (7.565) e não resolvidos (7.332) e motivo da imputação das 12 notas nulas pela mediana (`3,0`).
* **Anatomia da distribuição bimodal:** histograma separado por status de resolução, comprovando visualmente que `Resolvido` e `Não Resolvido` formam os dois picos do score e que a fila acima do corte P95 (`68,75`) se concentra nos casos não resolvidos.
* **Tamanho do relato vs. tokens:** comparação de média, mediana e P90 de caracteres entre os 95% filtrados e os 5% mais críticos, explicando por que reduzir 95% das linhas gera 90,24% de economia em tokens.
* **Análises complementares:** cruzamento dos 10 estados (UF) com maior volume frente ao score médio e frequência dos termos críticos nos 745 casos enviados à IA.
* **Micro-benchmark de performance:** comparação de tempo (`time.perf_counter`) entre o cálculo vetorizado com `np.dot` e a iteração linha a linha com `.iterrows()` na mesma dimensão da base (`14.897 × 4`), validando a equivalência numérica com `np.allclose`.

*(Para reexecutar o notebook localmente, abra-o no VS Code com o kernel Python 3.11 após rodar o pipeline pelo menos uma vez para gerar os arquivos `.parquet` em `data/processed/`.)*

---

## Como Executar

### 1. Pré-requisitos e instalação

```bash
git clone [https://github.com/devgabrielbarreto/voz-do-cliente-triage.git](https://github.com/devgabrielbarreto/voz-do-cliente-triage.git)
cd voz-do-cliente-triage
python -m pip install -r requirements.txt
```

### 2. Configurar a API do Gemini (opcional)
Para executar com a API real, use o `.env.example` como referência, crie o arquivo `.env` na raiz e adicione sua chave obtida no [Google AI Studio](https://aistudio.google.com/apikey):

```env
GEMINI_API_KEY=sua_chave_aqui
GEMINI_MODEL=gemini-3.5-flash-lite
```

*(Sem o `.env`, o projeto roda normalmente em modo mock.)*

### 3. Executar o pipeline

```bash
# Pipeline completo a partir do JSON bruto (modo mock)
python main.py

# Modo rápido: reutiliza data/processed/bancos_limpo.parquet (modo mock)
python main.py --rapido

# Execução com API real do Gemini em uma amostra controlada
python main.py --rapido --api-real --amostra 3

# Gerar os 3 gráficos em assets/
python -m src.charts
```

> **Nota:** o arquivo JSON bruto do Consumidor.gov.br não é versionado neste repositório devido ao tamanho. Caso queira rodar o pipeline do zero, coloque a base em `data/raw/` conforme o caminho definido em `src/config.py`.

---

## Próximos Passos

* Definir critérios explícitos de prioridade (`Imediata` vs. `Alta`) no prompt ou diretamente a partir de faixas do score.
* Usar saída estruturada nativa (*Structured Outputs*) da API do Gemini para eliminar o pós-processamento de Markdown.
* Adicionar testes unitários (`pytest`) para o motor de normalização e cálculo do score.

---

## Autor

**Gabriel Oliveira Barreto** — [GitHub](https://github.com/devgabrielbarreto)