# Relatório de Backtest Temporal — `f1predict` (2021–2025)

Avaliação estritamente cronológica (*walk-forward* com retreinamento a cada corrida, aquecimento histórico em `2018–2020` e busca histórica estendida para circuitos com menos de 3 edições anteriores na janela): cada corrida histórica é prevista treinando os modelos apenas com corridas estritamente anteriores, sem vazamento temporal.

Comando de reprodução:

```bash
python -m f1predict backtest --start-year 2021 --end-year 2025 --warmup-years 3 --mode both --retrain-frequency race --output-dir outputs/backtest
```

## Modo: Pós-classificação (`post-qualifying`) (2021–2025)

- **Corridas avaliadas:** 114 | **Largantes avaliados:** 2264
- **Contabilidade de exceções (não excluídas silenciosamente):** 286 DNF (mantidos na classificação oficial FIA), 11 DSQ (mantidos na classificação oficial), 14 DNS/WD (excluídos explicitamente por não largarem).

| Modelo | Corridas | MAE Pos. | Δ vs Baseline | MAE (Concluíram) | Spearman ρ | Kendall τ | NDCG@10 | Vencedor | Pódio@3 | Brier Pódio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (Grid/Classificação) | 114 | 3.405 | — | 2.885 | 0.631 | 0.506 | 0.851 | 55.3% | 68.4% | 0.0730 |
| Ridge Regressor | 114 | 3.195 | -0.210 | 2.635 | 0.676 | 0.549 | 0.875 | 57.0% | 67.0% | 0.0700 |
| LightGBM Regressor (Huber) | 114 | 3.281 | -0.123 | 2.727 | 0.665 | 0.536 | 0.858 | 43.0% | 64.0% | 0.0737 |
| LightGBM Ranker (LambdaRank) | 114 | 3.228 | -0.177 | 2.672 | 0.673 | 0.545 | 0.863 | 45.6% | 66.7% | 0.0702 |

## Modo: Pré-fim de semana (`pre-weekend`) (2021–2025)

- **Corridas avaliadas:** 114 | **Largantes avaliados:** 2264
- **Contabilidade de exceções (não excluídas silenciosamente):** 286 DNF (mantidos na classificação oficial FIA), 11 DSQ (mantidos na classificação oficial), 14 DNS/WD (excluídos explicitamente por não largarem).

| Modelo | Corridas | MAE Pos. | Δ vs Baseline | MAE (Concluíram) | Spearman ρ | Kendall τ | NDCG@10 | Vencedor | Pódio@3 | Brier Pódio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (Forma + Circuito) | 114 | 3.781 | — | 3.262 | 0.597 | 0.462 | 0.818 | 38.6% | 52.9% | 0.0886 |
| Ridge Regressor | 114 | 3.637 | -0.145 | 3.086 | 0.612 | 0.482 | 0.837 | 48.2% | 58.2% | 0.0821 |
| LightGBM Regressor (Huber) | 114 | 3.709 | -0.072 | 3.189 | 0.612 | 0.475 | 0.822 | 36.0% | 54.1% | 0.0856 |
| LightGBM Ranker (LambdaRank) | 114 | 3.692 | -0.089 | 3.153 | 0.604 | 0.472 | 0.823 | 41.2% | 55.0% | 0.0851 |

### Justificativa das métricas de ordenação
- **MAE de posição:** erro médio absoluto em posições (fácil interpretação esportiva).
- **Spearman ρ e Kendall τ:** avaliam a qualidade da ordem completa do grid; Spearman penaliza mais inversões grandes, enquanto Kendall mede diretamente a fração de pares de pilotos ordenados corretamente.
- **NDCG@10:** dá peso maior ao pódio e à zona de pontuação (Top 10).
- **Brier Score (Pódio):** mede a calibração das probabilidades estimadas de pódio.
