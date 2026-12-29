"""Orquestração da montagem de matrizes de atributos por modo com validação anti-leakage."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from f1predict.config import PredictionMode
from f1predict.features.guard import TemporalCutoffGuard
from f1predict.features.history import compute_historical_features_for_race
from f1predict.features.qualifying import add_post_qualifying_features

METADATA_COLUMNS: tuple[str, ...] = (
    "year",
    "round",
    "circuit_id",
    "regulation_era",
    "driver_id",
    "driver_code",
    "driver_name",
    "constructor_id",
    "constructor_lineage_id",
    "team_name",
)

PRE_WEEKEND_FEATURE_COLUMNS: tuple[str, ...] = (
    "round_number",
    "is_new_reg_era",
    "years_since_reg_change",
    "driver_career_starts",
    "is_rookie",
    "driver_team_tenure_races",
    "is_new_team_this_season",
    "driver_season_starts",
    "driver_season_avg_finish",
    "driver_season_avg_finish_pct",
    "driver_season_points_per_race",
    "driver_season_dnf_rate",
    "driver_season_avg_quali_pct",
    "driver_season_racecraft_delta",
    "driver_vs_teammate_season_delta",
    "driver_recent3_avg_finish_pct",
    "driver_recent5_avg_finish_pct",
    "driver_ewma_finish_pct",
    "driver_recent_trend",
    "driver_recent5_dnf_rate",
    "driver_recent5_mech_dnf_rate",
    "driver_recent5_quali_pct",
    "team_season_starts",
    "team_season_avg_finish_pct",
    "team_season_points_per_race",
    "team_season_dnf_rate",
    "team_lineage_recent5_finish_pct",
    "driver_effective_form_pct",
    "team_effective_form_pct",
    "driver_circuit_starts",
    "driver_circuit_avg_finish",
    "driver_circuit_avg_finish_pct",
    "driver_circuit_best_finish",
    "driver_circuit_avg_grid_gain",
    "driver_circuit_dnf_rate",
    "team_lineage_circuit_avg_finish_pct",
    "team_lineage_circuit_avg_quali_pct",
    "driver_hist_race_pace_rel",
    "driver_hist_lap_consistency_cv",
    "team_hist_pit_duration_sec",
    "circuit_prior_editions_count",
    "circuit_hist_grid_finish_corr",
    "circuit_hist_avg_pos_change",
    "circuit_hist_dnf_rate",
    "circuit_hist_sc_vsc_ratio",
    "circuit_hist_wet_rate",
    "circuit_hist_avg_pit_stops",
    "circuit_is_street",
    "circuit_is_hybrid",
    "circuit_is_permanent",
)

POST_QUALIFYING_EXTRA_COLUMNS: tuple[str, ...] = (
    "grid_position",
    "grid_pct",
    "quali_position",
    "quali_pct",
    "grid_penalty_delta",
    "quali_gap_to_pole_pct",
    "quali_gap_to_teammate_pct",
    "quali_vs_season_avg_delta",
    "reached_q2",
    "reached_q3",
    "sprint_position",
    "sprint_pct",
    "fp_best_lap_rel",
    "fp_long_run_pace_rel",
    "fp_lap_consistency_cv",
    "fp_total_laps",
    "fp_sessions_count",
    "quali_sector_gap_pct",
    "quali_speed_trap_rel",
    "quali_track_temp",
    "quali_had_rain",
)


def get_feature_columns_for_mode(mode: PredictionMode) -> list[str]:
    """Retorna a lista canônica de colunas de entrada permitidas para o modo especificado."""
    if mode == PredictionMode.PRE_WEEKEND:
        return list(PRE_WEEKEND_FEATURE_COLUMNS)
    if mode == PredictionMode.POST_QUALIFYING:
        return list(PRE_WEEKEND_FEATURE_COLUMNS) + list(POST_QUALIFYING_EXTRA_COLUMNS)
    raise ValueError(f"Modo concreto esperado (pre-weekend ou post-qualifying), recebido: {mode}")


@dataclass
class FeatureBuildResult:
    """Resultado estruturado da construção de atributos para uma ou mais corridas."""

    dataframe: pd.DataFrame
    feature_columns: list[str]
    mode: PredictionMode
    fallback_notes: list[str] = field(default_factory=list)


def build_race_features(
    *,
    target_year: int,
    target_round: int,
    circuit_id: str,
    entrants: pd.DataFrame,
    mode: PredictionMode,
    race_results_all: pd.DataFrame,
    qualifying_all: pd.DataFrame | None = None,
    sprints_all: pd.DataFrame | None = None,
    pit_stops_all: pd.DataFrame | None = None,
    session_race_all: pd.DataFrame | None = None,
    session_weekend_all: pd.DataFrame | None = None,
    target_qualifying_override: pd.DataFrame | None = None,
    target_weekend_override: pd.DataFrame | None = None,
    max_circuit_editions: int = 4,
) -> FeatureBuildResult:
    """Monta a matriz de atributos para uma única corrida-alvo aplicando corte temporal estrito."""
    if mode == PredictionMode.AUTO:
        raise ValueError("Resolva o modo 'auto' antes de chamar build_race_features.")

    q_all = qualifying_all if qualifying_all is not None else pd.DataFrame()
    s_all = sprints_all if sprints_all is not None else pd.DataFrame()
    p_all = pit_stops_all if pit_stops_all is not None else pd.DataFrame()
    sr_all = session_race_all if session_race_all is not None else pd.DataFrame()
    sw_all = session_weekend_all if session_weekend_all is not None else pd.DataFrame()

    # Corte temporal estrito: apenas corridas estritamente anteriores entram no histórico
    race_hist = TemporalCutoffGuard.filter_strictly_before(race_results_all, target_year, target_round)
    quali_hist = TemporalCutoffGuard.filter_strictly_before(q_all, target_year, target_round)
    pit_hist = TemporalCutoffGuard.filter_strictly_before(p_all, target_year, target_round)
    sr_hist = TemporalCutoffGuard.filter_strictly_before(sr_all, target_year, target_round)

    df, notes = compute_historical_features_for_race(
        target_year=target_year,
        target_round=target_round,
        circuit_id=circuit_id,
        entrants=entrants,
        race_history=race_hist,
        quali_history=quali_hist,
        pit_history=pit_hist,
        session_race_history=sr_hist,
        max_circuit_editions=max_circuit_editions,
    )

    if mode == PredictionMode.POST_QUALIFYING:
        if target_qualifying_override is not None:
            target_q = target_qualifying_override
        elif not q_all.empty:
            target_q = q_all[(q_all["year"] == target_year) & (q_all["round"] == target_round)]
        else:
            target_q = pd.DataFrame()

        target_grid = (
            entrants[["driver_id", "grid_position"]]
            if "grid_position" in entrants.columns
            else pd.DataFrame()
        )
        target_sprint = (
            s_all[(s_all["year"] == target_year) & (s_all["round"] == target_round)]
            if not s_all.empty
            else pd.DataFrame()
        )
        if target_weekend_override is not None:
            target_wk = target_weekend_override
        elif not sw_all.empty:
            target_wk = sw_all[(sw_all["year"] == target_year) & (sw_all["round"] == target_round)]
        else:
            target_wk = pd.DataFrame()

        df, q_notes = add_post_qualifying_features(
            df,
            target_qualifying=target_q,
            target_grid=target_grid,
            target_sprint=target_sprint,
            target_weekend_session=target_wk,
        )
        notes.extend(q_notes)

    feature_cols = get_feature_columns_for_mode(mode)
    # Garante presença de todas as colunas previstas (como NaN se ausentes)
    for col in feature_cols:
        if col not in df.columns:
            df[col] = float("nan")

    # Validação final anti-vazamento
    TemporalCutoffGuard.assert_feature_matrix_safe(df, feature_cols, mode)

    ordered_cols = [*METADATA_COLUMNS, *feature_cols]
    df = df[ordered_cols].copy()
    return FeatureBuildResult(
        dataframe=df,
        feature_columns=feature_cols,
        mode=mode,
        fallback_notes=notes,
    )


def build_historical_feature_dataset(
    *,
    race_results_all: pd.DataFrame,
    mode: PredictionMode,
    qualifying_all: pd.DataFrame | None = None,
    sprints_all: pd.DataFrame | None = None,
    pit_stops_all: pd.DataFrame | None = None,
    session_race_all: pd.DataFrame | None = None,
    session_weekend_all: pd.DataFrame | None = None,
    min_year: int | None = None,
    max_year: int | None = None,
    max_circuit_editions: int = 4,
) -> FeatureBuildResult:
    """Constrói dataset supervisionado cronológico para treinamento e backtesting.

    Cada corrida histórica `(y, r)` é construída exclusivamente com registros anteriores `< (y, r)`.
    Colunas de desfecho (`finish_position`, `is_dnf`, `is_dsq`, `is_dns`, `status`) são anexadas
    somente como rótulos de avaliação fora de `feature_columns`.
    """
    if race_results_all.empty:
        return FeatureBuildResult(
            dataframe=pd.DataFrame(),
            feature_columns=get_feature_columns_for_mode(mode),
            mode=mode,
        )

    races = (
        race_results_all[["year", "round", "circuit_id"]]
        .drop_duplicates(subset=["year", "round"])
        .sort_values(["year", "round"])
    )
    if min_year is not None:
        races = races[races["year"] >= min_year]
    if max_year is not None:
        races = races[races["year"] <= max_year]

    frames: list[pd.DataFrame] = []
    for _, rinfo in races.iterrows():
        y = int(rinfo["year"])
        rnd = int(rinfo["round"])
        cid = str(rinfo["circuit_id"])

        race_rows = race_results_all[
            (race_results_all["year"] == y) & (race_results_all["round"] == rnd)
        ].copy()
        if race_rows.empty:
            continue

        entrants_cols = [
            "driver_id",
            "driver_code",
            "driver_name",
            "constructor_id",
            "constructor_lineage_id",
            "team_name",
        ]
        if mode == PredictionMode.POST_QUALIFYING and "grid_position" in race_rows.columns:
            entrants_cols.append("grid_position")

        res = build_race_features(
            target_year=y,
            target_round=rnd,
            circuit_id=cid,
            entrants=race_rows[entrants_cols],
            mode=mode,
            race_results_all=race_results_all,
            qualifying_all=qualifying_all,
            sprints_all=sprints_all,
            pit_stops_all=pit_stops_all,
            session_race_all=session_race_all,
            session_weekend_all=session_weekend_all,
            max_circuit_editions=max_circuit_editions,
        )

        # Anexa rótulos de ground truth APENAS para supervisão/avaliação (nunca em feature_columns)
        target_labels = race_rows[
            [
                c
                for c in (
                    "driver_id",
                    "finish_position",
                    "classified_position",
                    "status",
                    "finish_category",
                    "is_dnf",
                    "is_dsq",
                    "is_dns",
                )
                if c in race_rows.columns
            ]
        ]
        merged = pd.merge(res.dataframe, target_labels, on="driver_id", how="left")
        frames.append(merged)

    feature_cols = get_feature_columns_for_mode(mode)
    full_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not full_df.empty:
        TemporalCutoffGuard.assert_feature_matrix_safe(full_df, feature_cols, mode)

    return FeatureBuildResult(
        dataframe=full_df,
        feature_columns=feature_cols,
        mode=mode,
    )
