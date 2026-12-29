"""Testes offline de engenharia de atributos, janela de 4 corridas no circuito, NaN e fallbacks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from f1predict.config import PredictionMode
from f1predict.features.pipeline import build_historical_feature_dataset, build_race_features


def test_circuit_window_excludes_target_and_caps_at_four(
    synthetic_dataset: dict[str, pd.DataFrame],
) -> None:
    """Valida contagem exata de edições anteriores no circuito (<=4, nunca incluindo a corrida-alvo)."""
    races = synthetic_dataset["race_results"]
    quali = synthetic_dataset["qualifying"]

    # Miami não ocorreu em 2021 -> em 2022 deve ter 0 edições anteriores; em 2024 deve ter 2 (2022, 2023)
    for year, expected_editions in ((2022, 0.0), (2023, 1.0), (2024, 2.0)):
        miami_rows = races[(races["year"] == year) & (races["circuit_id"] == "miami")]
        rnd = int(miami_rows["round"].iloc[0])
        res = build_race_features(
            target_year=year,
            target_round=rnd,
            circuit_id="miami",
            entrants=miami_rows[
                [
                    "driver_id",
                    "driver_code",
                    "driver_name",
                    "constructor_id",
                    "constructor_lineage_id",
                    "team_name",
                ]
            ],
            mode=PredictionMode.PRE_WEEKEND,
            race_results_all=races,
            qualifying_all=quali,
        )
        assert (res.dataframe["circuit_prior_editions_count"] == expected_editions).all()
        if expected_editions == 0.0:
            # Ausência de dados no circuito deve permanecer NaN, jamais 0!
            assert res.dataframe["driver_circuit_avg_finish"].isna().all()
            assert res.dataframe["circuit_hist_grid_finish_corr"].isna().all()

    # Adiciona 2 temporadas antigas extras em Monza para verificar o teto exato de 4 edições anteriores
    monza_2021 = races[(races["year"] == 2021) & (races["circuit_id"] == "monza")].copy()
    monza_2019 = monza_2021.assign(year=2019)
    monza_2020 = monza_2021.assign(year=2020)
    extended_races = pd.concat([monza_2019, monza_2020, races], ignore_index=True)

    monza_2024 = races[(races["year"] == 2024) & (races["circuit_id"] == "monza")]
    res_cap = build_race_features(
        target_year=2024,
        target_round=int(monza_2024["round"].iloc[0]),
        circuit_id="monza",
        entrants=monza_2024[
            [
                "driver_id",
                "driver_code",
                "driver_name",
                "constructor_id",
                "constructor_lineage_id",
                "team_name",
            ]
        ],
        mode=PredictionMode.PRE_WEEKEND,
        race_results_all=extended_races,
        qualifying_all=quali,
        max_circuit_editions=4,
    )
    # 2019, 2020, 2021, 2022, 2023 = 5 edições anteriores -> deve limitar às últimas 4!
    assert (res_cap.dataframe["circuit_prior_editions_count"] == 4.0).all()
    assert (res_cap.dataframe["driver_circuit_starts"] <= 4.0).all()


def test_rookie_and_missing_values_never_filled_with_zero(
    synthetic_dataset: dict[str, pd.DataFrame],
) -> None:
    """Estreante (Piastri em 2023 R01) mantém histórico individual como NaN (nunca 0) e is_rookie=1."""
    races = synthetic_dataset["race_results"]
    r2023_1 = races[(races["year"] == 2023) & (races["round"] == 1)]

    res = build_race_features(
        target_year=2023,
        target_round=1,
        circuit_id=str(r2023_1["circuit_id"].iloc[0]),
        entrants=r2023_1[
            [
                "driver_id",
                "driver_code",
                "driver_name",
                "constructor_id",
                "constructor_lineage_id",
                "team_name",
            ]
        ],
        mode=PredictionMode.PRE_WEEKEND,
        race_results_all=races,
        qualifying_all=synthetic_dataset["qualifying"],
    )
    df = res.dataframe.set_index("driver_id")

    # Piastri é estreante em 2023 R01
    assert df.loc["piastri", "is_rookie"] == 1.0
    assert df.loc["piastri", "driver_career_starts"] == 0.0
    assert pd.isna(df.loc["piastri", "driver_season_avg_finish"])
    assert pd.isna(df.loc["piastri", "driver_ewma_finish_pct"])
    assert pd.isna(df.loc["piastri", "driver_circuit_avg_finish"])
    # Porém a equipe McLaren tem histórico prévio preservado!
    assert pd.notna(df.loc["piastri", "team_effective_form_pct"])

    # Alonso mudou de Alpine para Aston Martin em 2023
    assert df.loc["alonso", "is_rookie"] == 0.0
    assert df.loc["alonso", "is_new_team_this_season"] == 1.0
    assert df.loc["max_verstappen", "is_new_team_this_season"] == 0.0


def test_team_rebrand_preserves_lineage_history(
    synthetic_dataset: dict[str, pd.DataFrame],
) -> None:
    """AlphaTauri -> RB em 2024 preserva histórico da franquia via constructor_lineage_id."""
    races = synthetic_dataset["race_results"]
    r2024_1 = races[(races["year"] == 2024) & (races["round"] == 1)]

    res = build_race_features(
        target_year=2024,
        target_round=1,
        circuit_id=str(r2024_1["circuit_id"].iloc[0]),
        entrants=r2024_1[
            [
                "driver_id",
                "driver_code",
                "driver_name",
                "constructor_id",
                "constructor_lineage_id",
                "team_name",
            ]
        ],
        mode=PredictionMode.PRE_WEEKEND,
        race_results_all=races,
        qualifying_all=synthetic_dataset["qualifying"],
    )
    df = res.dataframe.set_index("driver_id")
    assert df.loc["tsunoda", "constructor_id"] == "rb"
    assert df.loc["tsunoda", "constructor_lineage_id"] == "faenza"
    assert pd.notna(df.loc["tsunoda", "team_lineage_recent5_finish_pct"])
    assert pd.notna(df.loc["tsunoda", "team_lineage_circuit_avg_finish_pct"])
    assert df.loc["tsunoda", "is_new_team_this_season"] == 0.0


def test_post_qualifying_features_penalties_and_fp_enrichment(
    synthetic_dataset: dict[str, pd.DataFrame],
) -> None:
    """Valida grid_penalty_delta, gap para pole, treinos livres e fallback de grid ausente."""
    races = synthetic_dataset["race_results"]
    quali = synthetic_dataset["qualifying"]
    sw = synthetic_dataset["session_weekend"]

    monza_2024 = races[(races["year"] == 2024) & (races["circuit_id"] == "monza")]
    rnd = int(monza_2024["round"].iloc[0])

    res = build_race_features(
        target_year=2024,
        target_round=rnd,
        circuit_id="monza",
        entrants=monza_2024[
            [
                "driver_id",
                "driver_code",
                "driver_name",
                "constructor_id",
                "constructor_lineage_id",
                "team_name",
                "grid_position",
            ]
        ],
        mode=PredictionMode.POST_QUALIFYING,
        race_results_all=races,
        qualifying_all=quali,
        session_weekend_all=sw,
    )
    df = res.dataframe
    # No dataset sintético, o 3º classificado em Monza 2024 sofreu penalidade de +5 posições (grid=8)
    penalized = df[df["quali_position"] == 3.0]
    assert len(penalized) == 1
    assert penalized["grid_penalty_delta"].iloc[0] == 5.0
    assert (df["quali_gap_to_pole_pct"].dropna() >= 0.0).all()
    assert df["fp_long_run_pace_rel"].notna().all()

    # Testa fallback explícito quando grid_position está ausente (usa quali_position)
    entrants_no_grid = monza_2024[
        [
            "driver_id",
            "driver_code",
            "driver_name",
            "constructor_id",
            "constructor_lineage_id",
            "team_name",
        ]
    ].assign(grid_position=np.nan)
    res_fb = build_race_features(
        target_year=2024,
        target_round=rnd,
        circuit_id="monza",
        entrants=entrants_no_grid,
        mode=PredictionMode.POST_QUALIFYING,
        race_results_all=races,
        qualifying_all=quali,
    )
    assert (res_fb.dataframe["grid_position"] == res_fb.dataframe["quali_position"]).all()
    assert any("fallback" in n.lower() for n in res_fb.fallback_notes)


def test_build_historical_feature_dataset_builds_all_races(
    synthetic_dataset: dict[str, pd.DataFrame],
) -> None:
    """Constrói dataset supervisionado completo para ambos os modos sem vazamentos."""
    for mode in (PredictionMode.PRE_WEEKEND, PredictionMode.POST_QUALIFYING):
        res = build_historical_feature_dataset(
            race_results_all=synthetic_dataset["race_results"],
            mode=mode,
            qualifying_all=synthetic_dataset["qualifying"],
            pit_stops_all=synthetic_dataset["pit_stops"],
            session_race_all=synthetic_dataset["session_race"],
            session_weekend_all=synthetic_dataset["session_weekend"],
            min_year=2022,
            max_year=2024,
        )
        assert not res.dataframe.empty
        assert set(res.dataframe["year"].unique()) == {2022, 2023, 2024}
        assert "finish_position" in res.dataframe.columns
        assert "finish_position" not in res.feature_columns
