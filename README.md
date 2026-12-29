# `f1predict` — Previsão da Ordem de Chegada de Corridas de Fórmula 1

Projeto de portfólio em Python para prever a **ordem completa de chegada** de corridas de Fórmula 1 utilizando a biblioteca **FastF1** e os dados históricos obtidos pela integração nativa com a **Jolpica-F1** (`fastf1.ergast.Ergast`).

O foco do projeto é **correção temporal rigorosa** (zero *data leakage*), **reprodutibilidade**, **explicabilidade** e **comparação honesta contra baselines** via validação *walk-forward* cronológica.

> **Aviso legal:** Este projeto utiliza exclusivamente dados públicos acessíveis pela biblioteca [FastF1](https://docs.fastf1.dev/) e pela API [Jolpica-F1](https://github.com/jolpica/jolpica-f1). **FastF1 é um projeto não oficial da comunidade e não possui qualquer associação, patrocínio ou vínculo com a Formula 1, FIA ou Formula One Management.** Nenhuma credencial ou token privado é necessário ou incluído neste repositório.

---

## Principais Funcionalidades

- **Dois modos de previsão + seleção automática (`auto`):**
  - **`post-qualifying` (após a classificação):** utiliza posição oficial de largada, tempos de Q1/Q2/Q3, diferença para a pole e companheiro de equipe, penalidades de grid, resultados de Sprint, métricas de treinos livres (FP1–FP3) e classificação via FastF1 (quando disponíveis), além de forma recente e histórico no circuito.
  - **`pre-weekend` (antes do fim de semana):** prevê uma corrida futura usando exclusivamente informações disponíveis **antes** do evento (forma na temporada até a etapa anterior, tendência recente, histórico do piloto/equipe nas últimas edições do mesmo circuito e características históricas da pista).
  - **`auto`:** verifica automaticamente se a classificação da etapa já está disponível; se sim, usa `post-qualifying`; caso contrário, alterna para `pre-weekend` com aviso explícito.
- **Proteção explícita contra vazamento temporal (`TemporalCutoffGuard`):** validações em tempo de execução e testes de invariância sob corrupção do futuro garantem que dados da corrida-alvo ou de corridas futuras nunca contaminem atributos nem folds de treino.
- **Identificação canônica de entidades:** circuitos são identificados por `circuit_id` canônico (evitando misturar `monza` com `imola`, `americas` com `miami`/`vegas`, ou `bahrain` com `bahrain_outer`), equipes preservam continuidade histórica via `constructor_lineage_id` (ex.: *Force India → Racing Point → Aston Martin*; *Toro Rosso → AlphaTauri → RB*) e mudanças regulatórias (`2014`, `2017`, `2022`, `2026`) aplicam decaimento explícito ao histórico anterior.
- **Busca histórica estendida por circuito:** quando um circuito possui menos de 3 corridas anteriores na janela principal (ex.: circuitos que retornaram ao calendário como Xangai, Melbourne ou Ímola), o coletor busca automaticamente via Jolpica-F1 as **últimas 3 a 4 edições anteriores daquele mesmo circuito** (estritamente antes da corrida-alvo).
- **Ordem completa sem posições duplicadas + incerteza calibrada:** pós-processamento determinístico produz uma permutação válida `1..N`, acompanhada de probabilidades estimadas de pódio/vitória e faixa de 80% (`P10–P90`) calibradas via simulação Monte Carlo sobre resíduos fora-da-amostra.
- **Cache em duas camadas:** cache nativo do FastF1 (`data/cache/fastf1`) + cache local em Parquet (`data/processed/`), informando no terminal quando há *cache hit* ou falha de rede.

---

## Estrutura do Projeto

```text
f1/
├── pyproject.toml                       # Configuração do pacote, dependências, pytest e ruff
├── examples/
│   └── sample_grid_2026.csv             # Exemplo de lineup/grid CSV para corridas futuras
├── docs/
│   └── backtest_report_2021_2025.md     # Relatório de backtest cronológico (114 GPs reais)
├── src/
│   └── f1predict/
│       ├── __init__.py
│       ├── __main__.py                  # Permite `python -m f1predict`
│       ├── config.py                    # Enums (PredictionMode, RegulationEra) e AppConfig
│       ├── logging_utils.py             # Logging estruturado via Rich
│       ├── service.py                   # Orquestração da previsão (`predict_race`)
│       ├── cli.py                       # Interface de linha de comando (Typer + Rich)
│       ├── data/
│       │   ├── cache.py                 # Cache FastF1 + Parquet/JSON local com estatísticas
│       │   ├── entities.py              # circuit_id canônico, linhagem de equipes e status FIA
│       │   ├── fetcher.py               # Coleta FastF1/Jolpica paginada, retry e busca por circuito
│       │   ├── session_enricher.py      # Enriquecimento FP1-FP3, Q e corridas passadas (2018+)
│       │   ├── grid_loader.py           # Validação de `--grid-file` CSV
│       │   └── weather.py               # Protocolo externo opcional de previsão meteorológica
│       ├── features/
│       │   ├── guard.py                 # `TemporalCutoffGuard` e `DataLeakageError`
│       │   ├── history.py               # Forma na temporada, EWMA, últimas 4 no circuito, fallback
│       │   ├── qualifying.py            # Atributos pós-classificação, penalidades de grid e FP
│       │   └── pipeline.py              # Montagem de features por modo e dataset cronológico
│       ├── models/
│       │   ├── base.py                  # Interface `RacePredictor`
│       │   ├── baselines.py             # `QualifyingGridBaseline` e `PreWeekendFormCircuitBaseline`
│       │   ├── ml_models.py             # `RidgeRaceRegressor`, `LightGBMRaceRegressor`, `LightGBMRaceRanker`
│       │   └── registry.py              # Fábrica e seleção de modelos
│       ├── ranking/
│       │   ├── postprocess.py           # Conversão escore -> ordem única `1..N`
│       │   └── uncertainty.py           # Monte Carlo calibrado em resíduos empíricos
│       └── evaluation/
│           ├── metrics.py               # MAE, Spearman, Kendall, NDCG@10, Vencedor, Pódio, Brier
│           └── backtest.py              # Validação walk-forward cronológica e relatório Markdown
└── tests/                               # Suíte 100% offline (fixtures sintéticas e mocks)
```

---

## Instalação

Requer **Python 3.10+** (testado em Python 3.14 no Windows).

```bash
git clone https://github.com/rodrigokk1975/f1_predictor.git
cd f1_predictor

# Crie e ative o ambiente virtual
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

# Instale o pacote em modo editável com dependências de desenvolvimento
pip install -e ".[dev]"
```

---

## Como Usar (CLI)

A aplicação pode ser executada via `python -m f1predict` ou diretamente pelo comando `f1predict`:

### 1. Previsão em modo automático (detecta se a classificação já existe)
```bash
python -m f1predict predict --year 2025 --event "São Paulo" --mode auto
```

### 2. Previsão pré-fim de semana (sem usar treinos ou classificação) salvando em CSV
```bash
python -m f1predict predict --year 2025 --event "São Paulo" --mode pre-weekend --output outputs/interlagos_pre.csv
```

### 3. Previsão de corrida futura fornecendo o lineup/grid via CSV
Quando a etapa pertence a uma temporada futura (ou antes da primeira corrida do ano) e o grid não pode ser inferido automaticamente, forneça um CSV (veja [examples/sample_grid_2026.csv](examples/sample_grid_2026.csv)):

```bash
python -m f1predict predict --year 2026 --round 1 --mode pre-weekend --grid-file examples/sample_grid_2026.csv --output outputs/pred_2026_r01.csv
```

### 4. Executar o backtest temporal comparando baselines e modelos de ML
```bash
python -m f1predict backtest --start-year 2021 --end-year 2025 --warmup-years 3 --mode both --retrain-frequency race --output-dir outputs/backtest
```

### 5. Pré-aquecer o cache local (com ou sem enriquecimento de sessões FastF1)
```bash
python -m f1predict fetch --start-year 2018 --end-year 2025 --enrich-sessions --max-enriched-races 24
```

**Opções úteis adicionais em `predict`:**
- `--model`: `auto` (padrão `ridge`), `grid_baseline`, `form_circuit_baseline`, `ridge`, `lgbm_regressor`, `lgbm_ranker`.
- `--enrich-sessions / --no-enrich-sessions`: ativado por padrão para carregar voltas/pneus/SC de corridas anteriores e treinos/classificação do fim de semana via FastF1 (com fallback explícito quando indisponível).
- `--weather-file`: caminho opcional para CSV externo de previsão meteorológica futura (`year,round,rain_probability,expected_air_temp_c,expected_track_temp_c`), mantido estritamente separado da FastF1.

---

## Exemplo Real de Saída

Execução real de `python -m f1predict predict --year 2025 --event "São Paulo" --mode auto` (usando apenas dados disponíveis até o fim da classificação em Interlagos 2025):

| Pos | Piloto | Equipe | Grid | Pódio (%) | Vitória (%) | Faixa (80%) |
|---:|---|---|---:|---:|---:|:---:|
| 1 | NOR - Lando Norris | McLaren | P1 | 74.1% | 39.8% | P1–P14 |
| 2 | PIA - Oscar Piastri | McLaren | P4 | 57.0% | 19.6% | P1–P18 |
| 3 | LEC - Charles Leclerc | Ferrari | P3 | 60.9% | 17.7% | P1–P13 |
| 4 | ANT - Andrea Kimi Antonelli | Mercedes | P2 | 37.3% | 7.6% | P2–P15 |
| 5 | RUS - George Russell | Mercedes | P6 | 32.3% | 6.3% | P2–P16 |
| 6 | LAW - Liam Lawson | RB F1 Team | P7 | 9.0% | 1.9% | P4–P18 |
| 7 | VER - Max Verstappen | Red Bull | P19 | 7.5% | 1.8% | P4–P16 |
| 8 | HAD - Isack Hadjar | RB F1 Team | P5 | 6.6% | 1.6% | P4–P17 |
| 9 | BEA - Oliver Bearman | Haas F1 Team | P8 | 3.9% | 1.2% | P5–P17 |
| 10 | HAM - Lewis Hamilton | Ferrari | P13 | 3.6% | 1.1% | P5–P17 |

*Nota sobre o exemplo:* o modelo identificou corretamente o favoritismo da McLaren (Lando Norris venceu o GP de São Paulo de 2025), temperou a expectativa do estreante Antonelli (P2 no grid → P4 previsto) e projetou forte recuperação de Verstappen (P19 → P7). As faixas de 80% mais largas refletem honestamente a cauda de abandonos calibrada nos resíduos históricos (`n=236`).

---

## Fontes de Dados, Disponibilidade e Regras de Fallback

### Cobertura de Dados
1. **Camada Base (`fastf1.ergast.Ergast` / Jolpica-F1):** calendários, resultados oficiais de corrida, classificação (Q1/Q2/Q3), Sprints (2021+) e pit stops (2011+). Possui controle conservador de taxa de requisições (`1.0s` + backoff exponencial em HTTP 429) e paginação completa.
2. **Camada de Sessões (`fastf1.get_session`, 2018+):** voltas limpas, consistência de ritmo, *long runs* em treinos livres (FP1–FP3), stints/compostos de pneus, *speed trap*, Safety Car/VSC/bandeiras vermelhas e clima de sessões **passadas** (ou da classificação no modo `post-qualifying`). Um verificador de disponibilidade (`DataAvailabilityReport`) checa cobertura por sessão sem quebrar a execução se uma sessão não tiver voltas no espelho público.

### Regras de Fallback e Dados Ausentes
- **Nunca preencher dados ausentes com `0`:** valores ausentes permanecem `NaN` para árvores (`LightGBM`) e passam por `SimpleImputer(strategy="median", add_indicator=True)` ajustado **apenas no fold de treino** para `Ridge`.
- **Temporada atual vs. temporadas anteriores:** a forma efetiva combina a temporada atual (`peso = min(1.0, largadas_na_temporada / 3)`) com a média ponderada recente de temporadas anteriores, aplicando fator de decaimento mais forte em anos de quebra regulatória (`0.55` em 2014/2017/2022/2026 vs `0.85` dentro da mesma era).
- **Últimas 4 corridas no mesmo circuito:** utiliza exclusivamente edições estritamente anteriores daquele `circuit_id`. Quando a janela principal possui menos de 3 edições anteriores no circuito, a busca estendida consulta temporadas mais antigas na Jolpica-F1. Em circuitos totalmente inéditos, os atributos de circuito ficam `NaN` e o peso é transferido para a forma recente.
- **Estreantes e trocas de equipe:** estreantes mantêm histórico individual como `NaN` com flag `is_rookie=1`, apoiando-se na força da equipe (`team_effective_form_pct`). Trocas de equipe são sinalizadas por `is_new_team_this_season` e `driver_team_tenure_races`.
- **Clima:** o clima observado durante uma corrida **nunca** é usado para prever essa mesma corrida, e nenhuma previsão meteorológica futura é inventada.

---

## Resultados do Backtest Temporal (2021–2025)

Validação estritamente cronológica (*walk-forward* com retreinamento a cada corrida, aquecimento histórico em `2018–2020` + busca estendida por circuito) sobre **114 Grandes Prêmios reais** (**2.264 largantes avaliados**). Relatório completo em [docs/backtest_report_2021_2025.md](docs/backtest_report_2021_2025.md).

### Modo Pós-classificação (`post-qualifying`)

| Modelo | Corridas | MAE Pos. | Δ vs Baseline | MAE (Concluíram) | Spearman ρ | Kendall τ | NDCG@10 | Vencedor | Pódio@3 | Brier Pódio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (Grid/Classificação) | 114 | 3.405 | — | 2.885 | 0.631 | 0.506 | 0.851 | 55.3% | 68.4% | 0.0730 |
| **Ridge Regressor (padrão)** | **114** | **3.195** | **-0.210** | **2.635** | **0.676** | **0.549** | **0.875** | **57.0%** | 67.0% | **0.0700** |
| LightGBM Ranker (LambdaRank) | 114 | 3.228 | -0.177 | 2.672 | 0.673 | 0.545 | 0.863 | 45.6% | 66.7% | 0.0702 |
| LightGBM Regressor (Huber) | 114 | 3.281 | -0.123 | 2.727 | 0.665 | 0.536 | 0.858 | 43.0% | 64.0% | 0.0737 |

### Modo Pré-fim de semana (`pre-weekend`)

| Modelo | Corridas | MAE Pos. | Δ vs Baseline | MAE (Concluíram) | Spearman ρ | Kendall τ | NDCG@10 | Vencedor | Pódio@3 | Brier Pódio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (Forma + Circuito) | 114 | 3.781 | — | 3.262 | 0.597 | 0.462 | 0.818 | 38.6% | 52.9% | 0.0886 |
| **Ridge Regressor (padrão)** | **114** | **3.637** | **-0.145** | **3.086** | **0.612** | **0.482** | **0.837** | **48.2%** | **58.2%** | **0.0821** |
| LightGBM Ranker (LambdaRank) | 114 | 3.692 | -0.089 | 3.153 | 0.604 | 0.472 | 0.823 | 41.2% | 55.0% | 0.0851 |
| LightGBM Regressor (Huber) | 114 | 3.709 | -0.072 | 3.189 | 0.612 | 0.475 | 0.822 | 36.0% | 54.1% | 0.0856 |

### Por que o `Ridge Regressor` foi escolhido como padrão?
Em 114 corridas reais, **todos os três modelos de ML superaram os baselines** em MAE, Spearman, Kendall e NDCG@10, mas o **`Ridge Regressor`** obteve o melhor desempenho geral nos dois modos (inclusive no acerto de vencedor e calibração Brier). Em um conjunto de ~400–480 linhas por temporada com ruído inerente de corridas (safety cars, abandonos, estratégias), a regularização L2 linear evita sobreajuste nas divisões de árvore e extrapola melhor no topo do grid (P1–P3). Os modelos `lgbm_ranker` e `lgbm_regressor` permanecem disponíveis via `--model` para experimentação.

### Tratamento Explícito de DNFs, Penalidades e Desclassificações
No backtest `2021–2025` acima, nenhuma exceção foi removida silenciosamente:
- **286 DNFs (abandonos):** mantidos na métrica principal usando a classificação oficial FIA/Jolpica (por voltas completadas), acompanhados pela coluna diagnóstica **`MAE (Concluíram)`** (`2.635` no Ridge pós-classificação) para separar erro de ritmo de quebras/acidentes.
- **11 DSQs (desclassificações):** mantidas na classificação oficial final e contabilizadas separadamente.
- **14 DNS/WD (não largaram):** excluídos explicitamente da avaliação da corrida e reportados no resumo.
- **Penalidades de grid:** modeladas explicitamente no modo `post-qualifying` via `grid_position`, `quali_position` e `grid_penalty_delta`.

---

## Testes Automatizados (100% Offline)

A suíte de testes usa fixtures sintéticas multi-temporada e mocks, rodando **sem dependência de rede ou da API da F1**:

```bash
# Executar todos os testes
pytest -v

# Verificar qualidade e estilo de código com Ruff
ruff check src tests
```

Os testes cobrem:
- Prevenção de vazamento temporal e prova de invariância sob corrupção de corridas futuras e da corrida-alvo (`tests/test_leakage.py`);
- Janela de 4 corridas anteriores no circuito, preservação de `NaN` (nunca `0`), estreantes, trocas de equipe e linhagem (`tests/test_features.py`);
- Circuitos canônicos sem colisão, paginação Jolpica, cache hit/miss e `--grid-file` (`tests/test_entities_and_cache.py`);
- Ordem completa `1..N` sem duplicatas e coerência probabilística do Monte Carlo (`tests/test_ranking_uncertainty.py`);
- Backtest cronológico walk-forward com contabilidade DNF/DSQ/DNS (`tests/test_backtest.py`);
- Fluxo da CLI (`auto`, `pre-weekend`, `--grid-file`, exportação CSV) (`tests/test_cli.py`).

---

## Como Reproduzir os Resultados

1. Instale o ambiente conforme a seção **Instalação**.
2. Execute o backtest completo (na primeira execução os dados `2018–2025` e históricos estendidos de circuitos são baixados da Jolpica-F1 com controle automático de rate limit e salvos em `data/processed/`; execuções seguintes usam 100% o cache local):
   ```bash
   python -m f1predict backtest --start-year 2021 --end-year 2025 --warmup-years 3 --mode both --retrain-frequency race --output-dir outputs/backtest
   ```
3. Compare o arquivo gerado `outputs/backtest/backtest_report.md` com [docs/backtest_report_2021_2025.md](docs/backtest_report_2021_2025.md) (todos os modelos e simulações Monte Carlo utilizam semente fixa `random_seed=42`).
4. Para reproduzir o exemplo de previsão de corrida:
   ```bash
   python -m f1predict predict --year 2025 --event "São Paulo" --mode auto --output outputs/pred_interlagos_2025_auto.csv
   ```

---

## Limitações Conhecidas

- **Eventos estocásticos de corrida:** colisões na largada, falhas mecânicas inesperadas, entradas de Safety Car em momentos críticos, bandeiras vermelhas e viradas bruscas de clima durante a corrida introduzem variância irredutível — previsões representam expectativas probabilísticas, não certezas.
- **Independência aproximada no Monte Carlo:** as probabilidades de pódio/vitória assumem perturbações condicionalmente independentes calibradas pelos resíduos históricos (exceto pela competição direta por posições e risco histórico de DNF), não modelando eventos correlacionados como colisões múltiplas ou erros estratégicos simultâneos da equipe.
- **Cobertura desigual de dados ricos:** sessões de voltas, compostos e telemetria via FastF1 têm cobertura apenas a partir de `2018` e podem falhar pontualmente em algumas sessões no espelho público sem autenticação; nesses casos o sistema registra fallback explícito para os dados oficiais de classificação/resultados.
- **Rate limit da API pública Jolpica-F1:** a primeira coleta de múltiplas temporadas sofre limite público (~4 req/s e 500 req/h); o cliente aplica throttling e backoff exponencial e persiste tudo em cache Parquet para evitar novas chamadas.
- **Mudanças regulatórias drásticas (ex.: 2026):** no início de uma nova era técnica sem corridas concluídas na temporada, a incerteza real é maior do que em temporadas estáveis, mesmo com o decaimento regulatório aplicado ao histórico anterior.
