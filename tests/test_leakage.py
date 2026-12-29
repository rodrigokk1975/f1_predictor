"""Testes rigorosos de prevenção contra vazamento temporal (data leakage) e isolamento de modos."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from f1predict.config import PredictionMode
from f1predict.features.guard import (
    POST_QUALIFYING_ONLY_FEATURES,
    DataLeakageError,
    TemporalCutoffGuard,
)
from f1predict.features.pipeline import build_race_features


def test_guard_blocks_same_or_future_race_in_history(
    synthetic_dataset: dict[str, pd.DataFrame],
) -> None:
    """TemporalCutoffGuard deve lançar DataLeakageError se histórico incluir a corrida-alvo ou futuras."""
    races = synthetic_dataset["race_results"]
    with pytest.raises(DataLeakageError, match="Vazamento temporal"):
        TemporalCutoffGuard.assert_strictly_before(races, target_year=2023, target_round=3)

    filtered = TemporalCutoffGuard.filter_strictly_before(races, target_year=2023, target_round=3)
    TemporalCutoffGuard.assert_strictly_before(filtered, target_year=2023, target_round=3)


def test_guard_blocks_forbidden_and_mode_leaked_columns() -> None:
    """Matriz de features não pode conter colunas de desfecho nem colunas de quali em pre-weekend."""
    df = pd.DataFrame({"driver_effective_form_pct": [0.2], "finish_position": [1.0]})
    with pytest.raises(DataLeakageError, match="desfecho"):
        TemporalCutoffGuard.assert_feature_matrix_safe(
            df, ["driver_effective_form_pct", "finish_position"], PredictionMode.POST_QUALIFYING
        )

    df_pre = pd.DataFrame({"driver_effective_form_pct": [0.2], "grid_position": [1.0]})
    with pytest.raises(DataLeakageError, match="pós-classificação"):
        TemporalCutoffGuard.assert_feature_matrix_safe(
            df_pre, ["driver_effective_form_pct", "grid_position"], PredictionMode.PRE_WEEKEND
        )

    # Mesmo que grid_position não esteja em feature_cols, valores não nulos em pre-weekend são bloqueados
    with pytest.raises(DataLeakageError, match="valores não nulos"):
        TemporalCutoffGuard.assert_feature_matrix_safe(
            df_pre, ["driver_effective_form_pct"], PredictionMode.PRE_WEEKEND
        )


def test_future_perturbation_invariance_pre_weekend(
    synthetic_dataset: dict[str, pd.DataFrame],
) -> None:
    """Corromper dados da corrida-alvo (inclusive quali/clima) e do futuro não altera features pre-weekend."""
    races = synthetic_dataset["race_results"].copy()
    quali = synthetic_dataset["qualifying"].copy()
    sr = synthetic_dataset["session_race"].copy()
    sw = synthetic_dataset["session_weekend"].copy()
    pits = synthetic_dataset["pit_stops"].copy()

    target_year, target_round, circuit_id = 2023, 3, "americas"
    entrants = races[(races["year"] == target_year) & (races["round"] == target_round)][
        [
            "driver_id",
            "driver_code",
            "driver_name",
            "constructor_id",
            "constructor_lineage_id",
            "team_name",
        ]
    ].copy()

    clean_res = build_race_features(
        target_year=target_year,
        target_round=target_round,
        circuit_id=circuit_id,
        entrants=entrants,
        mode=PredictionMode.PRE_WEEKEND,
        race_results_all=races,
        qualifying_all=quali,
        pit_stops_all=pits,
        session_race_all=sr,
        session_weekend_all=sw,
    )

    # Garante que nenhuma coluna pós-classificação foi incluída
    assert not (set(clean_res.feature_columns) & POST_QUALIFYING_ONLY_FEATURES)

    # Corrompe brutalmente a corrida-alvo E todas as corridas futuras (incl. clima e quali-alvo!)
    cutoff = target_year * 100 + target_round
    races_corrupt = races.copy()
    future_mask_r = (races_corrupt["year"] * 100 + races_corrupt["round"]) >= cutoff
    races_corrupt.loc[future_mask_r, "finish_position"] = 20.0
    races_corrupt.loc[future_mask_r, "points"] = 999.0
    races_corrupt.loc[future_mask_r, "is_dnf"] = True

    quali_corrupt = quali.copy()
    future_mask_q = (quali_corrupt["year"] * 100 + quali_corrupt["round"]) >= cutoff
    quali_corrupt.loc[future_mask_q, "quali_position"] = 20.0
    quali_corrupt.loc[future_mask_q, "best_quali_sec"] = 999.0

    sr_corrupt = sr.copy()
    future_mask_sr = (sr_corrupt["year"] * 100 + sr_corrupt["round"]) >= cutoff
    sr_corrupt.loc[future_mask_sr, "race_had_rain"] = 1.0
    sr_corrupt.loc[future_mask_sr, "race_median_lap_rel"] = 5.0

    sw_corrupt = sw.copy()
    future_mask_sw = (sw_corrupt["year"] * 100 + sw_corrupt["round"]) >= cutoff
    sw_corrupt.loc[future_mask_sw, "fp_long_run_pace_rel"] = 9.0

    corrupt_res = build_race_features(
        target_year=target_year,
        target_round=target_round,
        circuit_id=circuit_id,
        entrants=entrants,
        mode=PredictionMode.PRE_WEEKEND,
        race_results_all=races_corrupt,
        qualifying_all=quali_corrupt,
        pit_stops_all=pits,
        session_race_all=sr_corrupt,
        session_weekend_all=sw_corrupt,
    )

    pd.testing.assert_frame_equal(clean_res.dataframe, corrupt_res.dataframe, check_exact=True)


def test_future_perturbation_invariance_post_qualifying(
    synthetic_dataset: dict[str, pd.DataFrame],
) -> None:
    """No modo post-qualifying, corromper resultado/clima da corrida-alvo ou futuro não altera features."""
    races = synthetic_dataset["race_results"].copy()
    quali = synthetic_dataset["qualifying"].copy()
    sr = synthetic_dataset["session_race"].copy()
    sw = synthetic_dataset["session_weekend"].copy()

    target_year, target_round, circuit_id = 2024, 5, "interlagos"
    entrants = races[(races["year"] == target_year) & (races["round"] == target_round)][
        [
            "driver_id",
            "driver_code",
            "driver_name",
            "constructor_id",
            "constructor_lineage_id",
            "team_name",
            "grid_position",
        ]
    ].copy()

    clean_res = build_race_features(
        target_year=target_year,
        target_round=target_round,
        circuit_id=circuit_id,
        entrants=entrants,
        mode=PredictionMode.POST_QUALIFYING,
        race_results_all=races,
        qualifying_all=quali,
        session_race_all=sr,
        session_weekend_all=sw,
    )

    # Corrompe o desfecho da corrida-alvo (2024 R05) e sessões de corrida >= target
    cutoff = target_year * 100 + target_round
    races_corrupt = races.copy()
    mask_r = (races_corrupt["year"] * 100 + races_corrupt["round"]) >= cutoff
    races_corrupt.loc[mask_r, "finish_position"] = np.nan
    races_corrupt.loc[mask_r, "points"] = 0.0
    races_corrupt.loc[mask_r, "is_dnf"] = True

    sr_corrupt = sr.copy()
    mask_sr = (sr_corrupt["year"] * 100 + sr_corrupt["round"]) >= cutoff
    sr_corrupt.loc[mask_sr, "race_had_rain"] = 99.0
    sr_corrupt.loc[mask_sr, "race_sc_vsc_ratio"] = 99.0

    corrupt_res = build_race_features(
        target_year=target_year,
        target_round=target_round,
        circuit_id=circuit_id,
        entrants=entrants,
        mode=PredictionMode.POST_QUALIFYING,
        race_results_all=races_corrupt,
        qualifying_all=quali,
        session_race_all=sr_corrupt,
        session_weekend_all=sw,
    )

    pd.testing.assert_frame_equal(clean_res.dataframe, corrupt_res.dataframe, check_exact=True)
