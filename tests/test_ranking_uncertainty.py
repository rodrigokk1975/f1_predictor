"""Testes offline de baselines, modelos de ML, ordenação sem duplicatas e incerteza/pódio."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from f1predict.config import PredictionMode
from f1predict.features.pipeline import build_historical_feature_dataset
from f1predict.models.registry import get_candidate_models_for_mode
from f1predict.ranking.postprocess import scores_to_complete_order
from f1predict.ranking.uncertainty import UncertaintyProfile, estimate_position_uncertainty


def test_complete_order_has_no_duplicates_even_with_tied_scores() -> None:
    """Mesmo com escores empatados e NaNs, a saída deve ser permutação estrita 1..N."""
    race_df = pd.DataFrame(
        {
            "driver_id": ["leclerc", "max_verstappen", "norris", "hamilton", "piastri"],
            "grid_position": [2.0, 1.0, 2.0, np.nan, 4.0],
            "driver_effective_form_pct": [0.2, 0.1, 0.3, np.nan, 0.4],
            "team_effective_form_pct": [0.2, 0.1, 0.25, 0.3, 0.25],
        }
    )
    tied_scores = np.array([1.0, 1.0, 1.0, np.nan, 1.0])
    ordered = scores_to_complete_order(
        race_df,
        tied_scores,
        lower_score_is_better=True,
        mode=PredictionMode.POST_QUALIFYING,
    )
    assert ordered["predicted_position"].tolist() == [1, 2, 3, 4, 5]
    # Com escores empatados, VER (grid 1) fica à frente de LEC/NOR (grid 2) e HAM (NaN) vai por último
    assert ordered.loc[0, "driver_id"] == "max_verstappen"
    assert ordered.loc[4, "driver_id"] == "hamilton"


def test_uncertainty_probabilities_are_coherent() -> None:
    """Probabilidades de vitória somam 1.0, de pódio somam 3.0 e intervalos respeitam 1 <= P10 <= P90 <= N."""
    n = 10
    ordered = pd.DataFrame(
        {
            "driver_id": [f"drv_{i}" for i in range(1, n + 1)],
            "model_score": np.linspace(0.05, 0.95, n),
            "predicted_position": list(range(1, n + 1)),
            "driver_recent5_dnf_rate": np.full(n, 0.10),
            "circuit_hist_dnf_rate": np.full(n, 0.10),
        }
    )
    out = estimate_position_uncertainty(
        ordered,
        mode=PredictionMode.POST_QUALIFYING,
        lower_score_is_better=True,
        n_simulations=3000,
        seed=42,
    )
    assert ((out["p_win"] >= 0.0) & (out["p_win"] <= 1.0)).all()
    assert ((out["p_podium"] >= 0.0) & (out["p_podium"] <= 1.0)).all()
    assert out["p_win"].sum() == pytest.approx(1.0, abs=1e-6)
    assert out["p_podium"].sum() == pytest.approx(3.0, abs=1e-6)
    assert (out["pos_p10"] <= out["pos_p90"]).all()
    assert (out["pos_p10"] >= 1).all() and (out["pos_p90"] <= n).all()
    # Líder previsto deve ter maior chance de vitória que o último colocado
    assert out.loc[0, "p_win"] > out.loc[n - 1, "p_win"]

    # Calibração a partir de resíduos empíricos de backtest
    prof = UncertaintyProfile.from_backtest_residuals(
        predicted_positions=np.tile(np.arange(1, 11), 5),
        actual_positions=np.tile(np.arange(1, 11), 5) + np.random.default_rng(0).normal(0, 2.0, 50),
        mode=PredictionMode.PRE_WEEKEND,
    )
    assert "residuos_backtest" in prof.source


@pytest.mark.parametrize("mode", [PredictionMode.POST_QUALIFYING, PredictionMode.PRE_WEEKEND])
def test_all_models_fit_predict_and_rank_without_duplicates(
    synthetic_dataset: dict[str, pd.DataFrame],
    mode: PredictionMode,
) -> None:
    """Todos os baselines e modelos ML treinam no passado e geram ordem 1..N válida no futuro."""
    built = build_historical_feature_dataset(
        race_results_all=synthetic_dataset["race_results"],
        mode=mode,
        qualifying_all=synthetic_dataset["qualifying"],
        pit_stops_all=synthetic_dataset["pit_stops"],
        session_race_all=synthetic_dataset["session_race"],
        session_weekend_all=synthetic_dataset["session_weekend"],
        min_year=2022,
        max_year=2024,
    )
    df = built.dataframe
    train_df = df[df["year"] < 2024].copy()
    test_race = df[(df["year"] == 2024) & (df["round"] == 1)].copy()

    for model in get_candidate_models_for_mode(mode, random_state=42):
        model.fit(train_df, built.feature_columns)
        scores = model.predict_scores(test_race, built.feature_columns)
        assert len(scores) == len(test_race)
        assert np.isfinite(scores).all()

        ordered = scores_to_complete_order(
            test_race,
            scores,
            lower_score_is_better=model.lower_score_is_better,
            mode=mode,
        )
        assert ordered["predicted_position"].tolist() == list(range(1, len(test_race) + 1))
