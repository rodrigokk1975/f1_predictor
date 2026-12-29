"""Atributos do fim de semana disponíveis APÓS a classificação (modo `post-qualifying`).

Regra estrita:
- Utiliza apenas classificação (Q1/Q2/Q3), grid oficial de largada, Sprint (se já ocorrida)
  e treinos livres (FP1/FP2/FP3) + contexto da sessão de classificação.
- JAMAIS utiliza dados da sessão de corrida ('R') da etapa prevista.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_post_qualifying_features(
    base_df: pd.DataFrame,
    *,
    target_qualifying: pd.DataFrame | None = None,
    target_grid: pd.DataFrame | None = None,
    target_sprint: pd.DataFrame | None = None,
    target_weekend_session: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Enriquece o DataFrame da corrida-alvo com atributos disponíveis até o fim da classificação."""
    df = base_df.copy()
    notes: list[str] = []
    n_entrants = max(len(df), 2)

    # Inicializa todas as colunas pós-classificação como NaN (nunca 0!)
    quali_cols = [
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
    ]
    for col in quali_cols:
        if col not in df.columns:
            df[col] = np.nan

    # 1. Mescla resultados da classificação (Q1/Q2/Q3 e posição)
    if target_qualifying is not None and not target_qualifying.empty:
        q = target_qualifying.copy()
        q_cols = [
            c
            for c in ("driver_id", "quali_position", "q1_sec", "q2_sec", "q3_sec", "best_quali_sec")
            if c in q.columns
        ]
        q_sub = q[q_cols].drop_duplicates(subset=["driver_id"])
        df = df.drop(columns=[c for c in q_cols if c != "driver_id" and c in df.columns]).merge(
            q_sub, on="driver_id", how="left"
        )
        df["quali_position"] = pd.to_numeric(df["quali_position"], errors="coerce")
        df["quali_pct"] = (df["quali_position"] - 1.0) / (n_entrants - 1.0)

        if "best_quali_sec" in df.columns:
            best_times = pd.to_numeric(df["best_quali_sec"], errors="coerce")
            valid_best = best_times.dropna()
            pole_time = float(valid_best.min()) if not valid_best.empty else float("nan")
            if not np.isnan(pole_time) and pole_time > 0:
                df["quali_gap_to_pole_pct"] = (best_times - pole_time) / pole_time
                # Diferença para o companheiro de equipe na classificação (normalizada pelo tempo da pole)
                team_gaps: list[float] = []
                for idx, row in df.iterrows():
                    my_t = best_times.loc[idx]
                    if pd.isna(my_t):
                        team_gaps.append(float("nan"))
                        continue
                    mates = df[
                        (df["constructor_id"] == row["constructor_id"])
                        & (df["driver_id"] != row["driver_id"])
                    ]
                    mate_times = pd.to_numeric(mates["best_quali_sec"], errors="coerce").dropna()
                    if mate_times.empty:
                        team_gaps.append(float("nan"))
                    else:
                        team_gaps.append(float((my_t - mate_times.mean()) / pole_time))
                df["quali_gap_to_teammate_pct"] = team_gaps

        if "q2_sec" in df.columns:
            has_any_q_times = pd.to_numeric(df.get("q1_sec", np.nan), errors="coerce").notna().any()
            if has_any_q_times:
                df["reached_q2"] = pd.to_numeric(df["q2_sec"], errors="coerce").notna().astype(float)
        if "q3_sec" in df.columns:
            has_any_q_times = pd.to_numeric(df.get("q1_sec", np.nan), errors="coerce").notna().any()
            if has_any_q_times:
                df["reached_q3"] = pd.to_numeric(df["q3_sec"], errors="coerce").notna().astype(float)

        # Remove colunas auxiliares brutas de tempo Q1/Q2/Q3 da matriz final
        df = df.drop(columns=[c for c in ("q1_sec", "q2_sec", "q3_sec", "best_quali_sec") if c in df.columns])
    else:
        notes.append("Dados de tempos de classificação ausentes; usando apenas grid se disponível.")

    # 2. Posição oficial de largada (com fallback explícito para quali_position)
    if target_grid is not None and not target_grid.empty and "grid_position" in target_grid.columns:
        g_sub = target_grid[["driver_id", "grid_position"]].drop_duplicates(subset=["driver_id"])
        df = df.drop(columns=["grid_position"]).merge(g_sub, on="driver_id", how="left")
        df["grid_position"] = pd.to_numeric(df["grid_position"], errors="coerce")

    missing_grid_mask = df["grid_position"].isna() & df["quali_position"].notna()
    if missing_grid_mask.any():
        df.loc[missing_grid_mask, "grid_position"] = df.loc[missing_grid_mask, "quali_position"]
        notes.append(
            f"Grid oficial ausente para {int(missing_grid_mask.sum())} piloto(s); "
            "aplicado fallback para posição de classificação (sem eventuais penalidades)."
        )

    df["grid_pct"] = (df["grid_position"] - 1.0) / (n_entrants - 1.0)
    df["grid_penalty_delta"] = df["grid_position"] - df["quali_position"]

    if "driver_season_avg_quali_pct" in df.columns:
        df["quali_vs_season_avg_delta"] = df["quali_pct"] - df["driver_season_avg_quali_pct"]

    # 3. Sprint do mesmo fim de semana (se disponível)
    if target_sprint is not None and not target_sprint.empty and "sprint_position" in target_sprint.columns:
        sp = target_sprint[["driver_id", "sprint_position"]].drop_duplicates(subset=["driver_id"])
        df = df.drop(columns=["sprint_position"]).merge(sp, on="driver_id", how="left")
        df["sprint_position"] = pd.to_numeric(df["sprint_position"], errors="coerce")
        df["sprint_pct"] = (df["sprint_position"] - 1.0) / (n_entrants - 1.0)

    # 4. Sessões de treino livre (FP1-FP3) e detalhes de Q do FastF1
    weekend_cols = [
        "fp_best_lap_rel",
        "fp_long_run_pace_rel",
        "fp_lap_consistency_cv",
        "fp_total_laps",
        "fp_sessions_count",
        "quali_sector_gap_pct",
        "quali_speed_trap_rel",
        "quali_track_temp",
        "quali_had_rain",
    ]
    if target_weekend_session is not None and not target_weekend_session.empty:
        avail_cols = [c for c in weekend_cols if c in target_weekend_session.columns]
        if avail_cols:
            w_sub = target_weekend_session[["driver_id", *avail_cols]].drop_duplicates(
                subset=["driver_id"]
            )
            df = df.drop(columns=avail_cols).merge(w_sub, on="driver_id", how="left")
            for c in avail_cols:
                df[c] = pd.to_numeric(df[c], errors="coerce")

    return df, notes
