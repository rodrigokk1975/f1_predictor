"""Testes offline de backtest cronológico, métricas e contabilidade de DNF/DSQ/DNS."""

from __future__ import annotations

import pandas as pd

from f1predict.config import PredictionMode
from f1predict.evaluation.backtest import format_backtest_markdown_report, run_temporal_backtest


def test_temporal_backtest_both_modes_and_exception_accounting(
    synthetic_dataset: dict[str, pd.DataFrame],
) -> None:
    """Valida backtest walk-forward em ambos os modos, métricas válidas e contagem DNF/DSQ/DNS."""
    results = []
    for mode in (PredictionMode.POST_QUALIFYING, PredictionMode.PRE_WEEKEND):
        res = run_temporal_backtest(
            race_results_all=synthetic_dataset["race_results"],
            qualifying_all=synthetic_dataset["qualifying"],
            pit_stops_all=synthetic_dataset["pit_stops"],
            session_race_all=synthetic_dataset["session_race"],
            session_weekend_all=synthetic_dataset["session_weekend"],
            start_year=2023,
            end_year=2024,
            mode=mode,
            retrain_frequency="season",
            monte_carlo_samples=400,
            random_state=42,
        )
        results.append(res)

        assert not res.summary_table.empty
        assert len(res.summary_table) == 4  # 1 baseline + 3 ML models
        assert res.summary_table["is_baseline"].sum() == 1
        assert (res.summary_table["mae"] > 0).all()
        assert (res.summary_table["spearman_rho"].between(-1.0, 1.0)).all()
        assert (res.summary_table["kendall_tau"].between(-1.0, 1.0)).all()
        assert (res.summary_table["ndcg_at_10"].between(0.0, 1.0)).all()
        assert (res.summary_table["winner_hit_rate"].between(0.0, 1.0)).all()
        assert (res.summary_table["podium_recall_at_3"].between(0.0, 1.0)).all()
        assert (res.summary_table["podium_brier"].between(0.0, 1.0)).all()

        # Contabilidade explícita: no dataset sintético 2023-2024 temos 1 DNF, 1 DSQ e 1 DNS
        assert res.accounting["total_races_evaluated"] == 12
        assert res.accounting["total_dnf"] == 1
        assert res.accounting["total_dsq"] == 1
        assert res.accounting["total_dns_excluded"] == 1

        # Nenhuma posição duplicada em nenhuma corrida prevista
        for (_model, _y, _r), grp in res.predictions.groupby(["model", "year", "round"]):
            assert sorted(grp["predicted_position"].tolist()) == list(range(1, len(grp) + 1))

    # Relatório Markdown contém seções de ambos os modos e contabilidade explícita
    md = format_backtest_markdown_report(results)
    assert "post-qualifying" in md
    assert "pre-weekend" in md
    assert "DNF" in md and "DSQ" in md and "DNS" in md
