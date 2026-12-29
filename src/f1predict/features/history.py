"""Cálculo de atributos históricos estritamente anteriores à corrida-alvo.

Regras principais:
- Preferência por dados da temporada atual (até `round - 1`) e pelas últimas 4 corridas
  disputadas no mesmo `circuit_id` (sem incluir a corrida-alvo).
- Fallback explícito e documentado para temporadas anteriores com decaimento maior em
  mudanças regulatórias (2014, 2017, 2022, 2026).
- Dados ausentes são preservados como `NaN` (nunca preenchidos com `0`).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from f1predict.config import (
    get_regulation_era,
    is_new_regulation_era,
    years_since_reg_change,
)
from f1predict.data.entities import get_circuit_track_type
from f1predict.features.guard import TemporalCutoffGuard


def _nanmean(values: pd.Series | np.ndarray) -> float:
    arr = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(dtype=float)
    return float(np.mean(arr)) if len(arr) > 0 else float("nan")


def _ewma_last(values: pd.Series | np.ndarray, halflife: float = 3.0) -> float:
    arr = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(dtype=float)
    if len(arr) == 0:
        return float("nan")
    weights = np.power(0.5, np.arange(len(arr) - 1, -1, -1, dtype=float) / halflife)
    return float(np.sum(arr * weights) / np.sum(weights))


def _linear_slope(values: pd.Series | np.ndarray) -> float:
    """Inclinação linear da série recente (negativo = melhorando posição, positivo = piorando)."""
    arr = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(dtype=float)
    if len(arr) < 3:
        return float("nan")
    x = np.arange(len(arr), dtype=float)
    x_centered = x - x.mean()
    denom = float(np.dot(x_centered, x_centered))
    if denom <= 0:
        return float("nan")
    return float(np.dot(x_centered, arr - arr.mean()) / denom)


def _prepare_history_table(race_history: pd.DataFrame) -> pd.DataFrame:
    """Prepara tabela histórica removendo DNS e calculando percentil de posição por corrida."""
    if race_history.empty:
        return pd.DataFrame()
    df = race_history.copy()
    if "is_dns" in df.columns:
        df = df[~df["is_dns"].fillna(False).astype(bool)].copy()
    if df.empty:
        return df

    df["race_key"] = TemporalCutoffGuard.race_key_series(df)
    df["finish_position"] = pd.to_numeric(df["finish_position"], errors="coerce")
    df["grid_position"] = pd.to_numeric(df["grid_position"], errors="coerce")
    df["points"] = pd.to_numeric(df.get("points", 0.0), errors="coerce")

    race_sizes = df.groupby(["year", "round"])["driver_id"].transform("count").clip(lower=2)
    df["race_size"] = race_sizes.astype(float)
    df["finish_pct"] = (df["finish_position"] - 1.0) / (df["race_size"] - 1.0)
    df["grid_pct"] = (df["grid_position"] - 1.0) / (df["race_size"] - 1.0)
    df["grid_gain"] = df["grid_position"] - df["finish_position"]
    df["is_dnf_num"] = df["is_dnf"].fillna(False).astype(float) if "is_dnf" in df.columns else 0.0
    if "finish_category" in df.columns:
        df["is_mech_dnf_num"] = (df["finish_category"] == "dnf_mechanical").astype(float)
    else:
        df["is_mech_dnf_num"] = float("nan")

    return df.sort_values(["race_key", "finish_position"], na_position="last").reset_index(drop=True)


def _compute_circuit_level_stats(
    hist: pd.DataFrame,
    circuit_id: str,
    session_race_hist: pd.DataFrame,
    pit_hist: pd.DataFrame,
    max_editions: int = 4,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Calcula estatísticas históricas das últimas `<= 4` corridas no mesmo `circuit_id`."""
    track_type = get_circuit_track_type(circuit_id)
    base_stats: dict[str, float] = {
        "circuit_prior_editions_count": 0.0,
        "circuit_hist_grid_finish_corr": float("nan"),
        "circuit_hist_avg_pos_change": float("nan"),
        "circuit_hist_dnf_rate": float("nan"),
        "circuit_hist_sc_vsc_ratio": float("nan"),
        "circuit_hist_wet_rate": float("nan"),
        "circuit_hist_avg_pit_stops": float("nan"),
        "circuit_is_street": 1.0 if track_type == "street" else 0.0,
        "circuit_is_hybrid": 1.0 if track_type == "hybrid" else 0.0,
        "circuit_is_permanent": 1.0 if track_type == "permanent" else 0.0,
    }
    if hist.empty:
        return base_stats, pd.DataFrame()

    c_all = hist[hist["circuit_id"] == circuit_id]
    if c_all.empty:
        return base_stats, pd.DataFrame()

    # Seleciona as últimas `max_editions` (padrão 4) edições distintas estritamente anteriores
    recent_keys = sorted(c_all["race_key"].unique().tolist())[-max_editions:]
    c_recent = c_all[c_all["race_key"].isin(recent_keys)].copy()
    base_stats["circuit_prior_editions_count"] = float(len(recent_keys))

    # Correlação grid vs chegada e volatilidade média por edição
    corrs: list[float] = []
    pos_changes: list[float] = []
    for _rk, grp in c_recent.groupby("race_key"):
        valid = grp[["grid_position", "finish_position"]].dropna()
        if len(valid) >= 4:
            rho, _ = spearmanr(valid["grid_position"], valid["finish_position"])
            if not np.isnan(rho):
                corrs.append(float(rho))
            pos_changes.append(float((valid["grid_position"] - valid["finish_position"]).abs().mean()))

    if corrs:
        base_stats["circuit_hist_grid_finish_corr"] = float(np.mean(corrs))
    if pos_changes:
        base_stats["circuit_hist_avg_pos_change"] = float(np.mean(pos_changes))
    base_stats["circuit_hist_dnf_rate"] = float(c_recent["is_dnf_num"].mean())

    # Enriquecimento histórico de Safety Car, chuva passada e pit stops no circuito
    recent_yr_pairs = set(
        zip(c_recent["year"].astype(int), c_recent["round"].astype(int), strict=False)
    )
    if not session_race_hist.empty:
        sr_mask = [
            (int(y), int(r)) in recent_yr_pairs
            for y, r in zip(session_race_hist["year"], session_race_hist["round"], strict=False)
        ]
        sr_c = session_race_hist.loc[sr_mask]
        if not sr_c.empty:
            per_race = sr_c.groupby(["year", "round"], as_index=False).agg(
                sc=("race_sc_vsc_ratio", "mean"),
                rain=("race_had_rain", "mean"),
                pits=("race_pit_stops_fastf1", "mean"),
            )
            base_stats["circuit_hist_sc_vsc_ratio"] = _nanmean(per_race["sc"])
            base_stats["circuit_hist_wet_rate"] = _nanmean(per_race["rain"])
            base_stats["circuit_hist_avg_pit_stops"] = _nanmean(per_race["pits"])

    if np.isnan(base_stats["circuit_hist_avg_pit_stops"]) and not pit_hist.empty:
        p_mask = [
            (int(y), int(r)) in recent_yr_pairs
            for y, r in zip(pit_hist["year"], pit_hist["round"], strict=False)
        ]
        p_c = pit_hist.loc[p_mask]
        if not p_c.empty:
            base_stats["circuit_hist_avg_pit_stops"] = _nanmean(p_c["pit_stop_count"])

    return base_stats, c_recent


def compute_historical_features_for_race(
    *,
    target_year: int,
    target_round: int,
    circuit_id: str,
    entrants: pd.DataFrame,
    race_history: pd.DataFrame,
    quali_history: pd.DataFrame | None = None,
    pit_history: pd.DataFrame | None = None,
    session_race_history: pd.DataFrame | None = None,
    max_circuit_editions: int = 4,
) -> tuple[pd.DataFrame, list[str]]:
    """Calcula atributos estritamente históricos (pré-fim de semana) para cada piloto participante.

    Aplica verificação obrigatória via `TemporalCutoffGuard` em todas as tabelas de entrada.
    """
    q_hist = quali_history if quali_history is not None else pd.DataFrame()
    p_hist = pit_history if pit_history is not None else pd.DataFrame()
    sr_hist = session_race_history if session_race_history is not None else pd.DataFrame()

    # Garantia explícita contra vazamento temporal antes de qualquer agregação
    TemporalCutoffGuard.assert_strictly_before(race_history, target_year, target_round, "race_history")
    TemporalCutoffGuard.assert_strictly_before(q_hist, target_year, target_round, "quali_history")
    TemporalCutoffGuard.assert_strictly_before(p_hist, target_year, target_round, "pit_history")
    TemporalCutoffGuard.assert_strictly_before(sr_hist, target_year, target_round, "session_race_history")

    hist = _prepare_history_table(race_history)
    fallback_notes: list[str] = []

    if not q_hist.empty:
        q_work = q_hist.copy()
        q_work["race_key"] = TemporalCutoffGuard.race_key_series(q_work)
        q_work["quali_position"] = pd.to_numeric(q_work["quali_position"], errors="coerce")
        q_sizes = q_work.groupby(["year", "round"])["driver_id"].transform("count").clip(lower=2)
        q_work["quali_pct"] = (q_work["quali_position"] - 1.0) / (q_sizes - 1.0)
    else:
        q_work = pd.DataFrame()

    circuit_stats, circuit_recent_df = _compute_circuit_level_stats(
        hist=hist,
        circuit_id=circuit_id,
        session_race_hist=sr_hist,
        pit_hist=p_hist,
        max_editions=max_circuit_editions,
    )
    editions_found = int(circuit_stats["circuit_prior_editions_count"])
    if editions_found == 0:
        fallback_notes.append(
            f"Circuito '{circuit_id}' sem edições anteriores disponíveis; "
            "atributos específicos do circuito mantidos como NaN (fallback para forma geral)."
        )
    elif editions_found < 3:
        fallback_notes.append(
            f"Circuito '{circuit_id}' possui apenas {editions_found} edição(ões) anterior(es) "
            "(abaixo da janela alvo de 4); usando todas as disponíveis."
        )

    # Junta quali_pct histórico ao circuito recente para medir força da equipe no circuito
    if not circuit_recent_df.empty and not q_work.empty:
        circuit_recent_q = pd.merge(
            circuit_recent_df[["year", "round", "driver_id", "constructor_lineage_id"]],
            q_work[["year", "round", "driver_id", "quali_pct"]],
            on=["year", "round", "driver_id"],
            how="left",
        )
    else:
        circuit_recent_q = pd.DataFrame()

    # Pré-indexação por ano atual e era regulatória
    target_era = get_regulation_era(target_year)
    is_reset = float(is_new_regulation_era(target_year))
    yrs_since_reset = float(years_since_reg_change(target_year))
    # Decaimento mais forte sobre temporadas anteriores quando há mudança de regulamento
    prior_season_decay = 0.55 if is_reset > 0 else 0.85

    season_hist = hist[hist["year"] == target_year] if not hist.empty else pd.DataFrame()
    if season_hist.empty:
        fallback_notes.append(
            f"Temporada {target_year} sem corridas anteriores à etapa {target_round}; "
            f"aplicando fallback para histórico anterior (fator de decaimento={prior_season_decay:.2f})."
        )

    # Prepara sessão histórica ordenada para lookup rápido por piloto
    sr_sorted = pd.DataFrame()
    if not sr_hist.empty:
        sr_sorted = sr_hist.copy()
        sr_sorted["race_key"] = TemporalCutoffGuard.race_key_series(sr_sorted)
        sr_sorted = sr_sorted.sort_values("race_key")

    # Prepara pit stops históricos com constructor_id (via merge com hist)
    pit_with_team = pd.DataFrame()
    if not p_hist.empty and not hist.empty:
        pit_with_team = pd.merge(
            p_hist[["year", "round", "driver_id", "avg_pit_duration_sec"]],
            hist[["year", "round", "driver_id", "constructor_id", "constructor_lineage_id", "race_key"]],
            on=["year", "round", "driver_id"],
            how="inner",
        ).sort_values("race_key")

    rows: list[dict[str, Any]] = []
    rookie_codes: list[str] = []

    for _, ent in entrants.iterrows():
        did = str(ent["driver_id"])
        cons_id = str(ent["constructor_id"])
        lineage_id = str(ent["constructor_lineage_id"])

        d_all = hist[hist["driver_id"] == did] if not hist.empty else pd.DataFrame()
        d_season = season_hist[season_hist["driver_id"] == did] if not season_hist.empty else pd.DataFrame()
        t_season = (
            season_hist[season_hist["constructor_id"] == cons_id]
            if not season_hist.empty
            else pd.DataFrame()
        )
        t_lineage_all = (
            hist[hist["constructor_lineage_id"] == lineage_id] if not hist.empty else pd.DataFrame()
        )

        # Estreante / mudança de equipe
        career_starts = float(len(d_all))
        is_rookie = 1.0 if career_starts == 0 else 0.0
        if is_rookie > 0:
            rookie_codes.append(str(ent.get("driver_code", did)))

        driver_team_tenure = (
            float((d_all["constructor_lineage_id"] == lineage_id).sum()) if not d_all.empty else 0.0
        )
        is_new_team = 0.0
        if not d_all.empty:
            prev_year_rows = d_all[d_all["year"] < target_year]
            if not prev_year_rows.empty:
                last_prev_lineage = str(prev_year_rows.iloc[-1]["constructor_lineage_id"])
                is_new_team = 1.0 if last_prev_lineage != lineage_id else 0.0
            else:
                is_new_team = 1.0

        # Estatísticas do piloto na temporada atual (até r - 1)
        d_season_starts = float(len(d_season))
        d_season_avg_fin = _nanmean(d_season["finish_position"]) if not d_season.empty else float("nan")
        d_season_avg_pct = _nanmean(d_season["finish_pct"]) if not d_season.empty else float("nan")
        d_season_pts_pr = _nanmean(d_season["points"]) if not d_season.empty else float("nan")
        d_season_dnf = _nanmean(d_season["is_dnf_num"]) if not d_season.empty else float("nan")
        d_season_racecraft = _nanmean(d_season["grid_gain"]) if not d_season.empty else float("nan")

        # Quali na temporada atual
        d_season_q = (
            q_work[(q_work["year"] == target_year) & (q_work["driver_id"] == did)]
            if not q_work.empty
            else pd.DataFrame()
        )
        d_season_avg_q_pct = _nanmean(d_season_q["quali_pct"]) if not d_season_q.empty else float("nan")

        # Duelo contra companheiro de equipe na temporada atual
        teammate_delta = float("nan")
        if not d_season.empty and not t_season.empty:
            diffs: list[float] = []
            for rk, d_row in d_season.groupby("race_key"):
                mates = t_season[(t_season["race_key"] == rk) & (t_season["driver_id"] != did)]
                if not mates.empty and pd.notna(d_row["finish_pct"].iloc[0]):
                    mate_pct = _nanmean(mates["finish_pct"])
                    if not np.isnan(mate_pct):
                        diffs.append(float(d_row["finish_pct"].iloc[0]) - mate_pct)
            if diffs:
                teammate_delta = float(np.mean(diffs))

        # Forma recente multi-temporada (últimas 3 e 5 corridas estritamente anteriores)
        d_last3 = d_all.tail(3)
        d_last5 = d_all.tail(5)
        d_recent3_pct = _nanmean(d_last3["finish_pct"]) if not d_last3.empty else float("nan")
        d_recent5_pct = _nanmean(d_last5["finish_pct"]) if not d_last5.empty else float("nan")
        d_ewma_pct = _ewma_last(d_all.tail(10)["finish_pct"], halflife=3.0) if not d_all.empty else float("nan")
        d_trend = _linear_slope(d_last5["finish_pct"]) if not d_last5.empty else float("nan")
        d_recent5_dnf = _nanmean(d_last5["is_dnf_num"]) if not d_last5.empty else float("nan")
        d_recent5_mech_dnf = _nanmean(d_last5["is_mech_dnf_num"]) if not d_last5.empty else float("nan")

        d_q_all = q_work[q_work["driver_id"] == did].sort_values("race_key") if not q_work.empty else pd.DataFrame()
        d_recent5_q_pct = _ewma_last(d_q_all.tail(5)["quali_pct"], halflife=2.5) if not d_q_all.empty else float("nan")

        # Estatísticas da equipe na temporada atual e recente por linhagem
        t_season_starts = float(t_season["race_key"].nunique()) if not t_season.empty else 0.0
        t_season_avg_pct = _nanmean(t_season["finish_pct"]) if not t_season.empty else float("nan")
        t_season_pts_pr = (
            float(t_season.groupby("race_key")["points"].sum().mean())
            if not t_season.empty
            else float("nan")
        )
        t_season_dnf = _nanmean(t_season["is_dnf_num"]) if not t_season.empty else float("nan")

        # Últimas 5 corridas da linhagem da equipe (agregadas por corrida para não pesar 2x)
        t_lin_by_race = (
            t_lineage_all.groupby("race_key", as_index=False)["finish_pct"].mean().sort_values("race_key")
            if not t_lineage_all.empty
            else pd.DataFrame()
        )
        t_lineage_recent5_pct = (
            _ewma_last(t_lin_by_race.tail(5)["finish_pct"], halflife=2.5)
            if not t_lin_by_race.empty
            else float("nan")
        )

        # Combinação explícita com regra de fallback (temporada atual > recente com decaimento)
        w_d_season = min(1.0, d_season_starts / 3.0)
        if not np.isnan(d_season_avg_pct) and not np.isnan(d_ewma_pct):
            d_prior_adj = 0.5 + (d_ewma_pct - 0.5) * prior_season_decay
            d_effective_pct = w_d_season * d_season_avg_pct + (1.0 - w_d_season) * d_prior_adj
        elif not np.isnan(d_season_avg_pct):
            d_effective_pct = d_season_avg_pct
        elif not np.isnan(d_ewma_pct):
            d_effective_pct = 0.5 + (d_ewma_pct - 0.5) * prior_season_decay
        else:
            d_effective_pct = float("nan")

        w_t_season = min(1.0, t_season_starts / 3.0)
        if not np.isnan(t_season_avg_pct) and not np.isnan(t_lineage_recent5_pct):
            t_prior_adj = 0.5 + (t_lineage_recent5_pct - 0.5) * prior_season_decay
            t_effective_pct = w_t_season * t_season_avg_pct + (1.0 - w_t_season) * t_prior_adj
        elif not np.isnan(t_season_avg_pct):
            t_effective_pct = t_season_avg_pct
        elif not np.isnan(t_lineage_recent5_pct):
            t_effective_pct = 0.5 + (t_lineage_recent5_pct - 0.5) * prior_season_decay
        else:
            t_effective_pct = float("nan")

        # Histórico nas últimas <=4 corridas no mesmo `circuit_id`
        d_circ = (
            circuit_recent_df[circuit_recent_df["driver_id"] == did]
            if not circuit_recent_df.empty
            else pd.DataFrame()
        )
        t_circ = (
            circuit_recent_df[circuit_recent_df["constructor_lineage_id"] == lineage_id]
            if not circuit_recent_df.empty
            else pd.DataFrame()
        )
        t_circ_q = (
            circuit_recent_q[circuit_recent_q["constructor_lineage_id"] == lineage_id]
            if not circuit_recent_q.empty
            else pd.DataFrame()
        )

        d_circ_starts = float(len(d_circ))
        d_circ_avg_fin = _nanmean(d_circ["finish_position"]) if not d_circ.empty else float("nan")
        d_circ_avg_pct = _nanmean(d_circ["finish_pct"]) if not d_circ.empty else float("nan")
        d_circ_best_fin = (
            float(d_circ["finish_position"].min())
            if not d_circ.empty and d_circ["finish_position"].notna().any()
            else float("nan")
        )
        d_circ_grid_gain = _nanmean(d_circ["grid_gain"]) if not d_circ.empty else float("nan")
        d_circ_dnf = _nanmean(d_circ["is_dnf_num"]) if not d_circ.empty else float("nan")
        t_circ_avg_pct = _nanmean(t_circ["finish_pct"]) if not t_circ.empty else float("nan")
        t_circ_q_pct = _nanmean(t_circ_q["quali_pct"]) if not t_circ_q.empty else float("nan")

        # Ritmo e consistência de voltas em corridas PASSADAS enriquecidas pelo FastF1
        d_hist_pace_rel = float("nan")
        d_hist_lap_cv = float("nan")
        if not sr_sorted.empty:
            d_sr = sr_sorted[sr_sorted["driver_id"] == did].tail(5)
            if not d_sr.empty:
                d_hist_pace_rel = _nanmean(d_sr["race_median_lap_rel"])
                d_hist_lap_cv = _nanmean(d_sr["race_lap_consistency_cv"])

        # Eficiência histórica de pit stops da equipe
        t_hist_pit_sec = float("nan")
        if not pit_with_team.empty:
            t_p = pit_with_team[pit_with_team["constructor_lineage_id"] == lineage_id].tail(10)
            if not t_p.empty:
                t_hist_pit_sec = _nanmean(t_p["avg_pit_duration_sec"])

        row: dict[str, Any] = {
            "year": target_year,
            "round": target_round,
            "circuit_id": circuit_id,
            "regulation_era": target_era.value,
            "driver_id": did,
            "driver_code": str(ent.get("driver_code", did[:3].upper())),
            "driver_name": str(ent.get("driver_name", did)),
            "constructor_id": cons_id,
            "constructor_lineage_id": lineage_id,
            "team_name": str(ent.get("team_name", cons_id)),
            # Contexto regulatório e experiência
            "round_number": float(target_round),
            "is_new_reg_era": is_reset,
            "years_since_reg_change": yrs_since_reset,
            "driver_career_starts": career_starts,
            "is_rookie": is_rookie,
            "driver_team_tenure_races": driver_team_tenure,
            "is_new_team_this_season": is_new_team,
            # Desempenho na temporada atual (até r - 1)
            "driver_season_starts": d_season_starts,
            "driver_season_avg_finish": d_season_avg_fin,
            "driver_season_avg_finish_pct": d_season_avg_pct,
            "driver_season_points_per_race": d_season_pts_pr,
            "driver_season_dnf_rate": d_season_dnf,
            "driver_season_avg_quali_pct": d_season_avg_q_pct,
            "driver_season_racecraft_delta": d_season_racecraft,
            "driver_vs_teammate_season_delta": teammate_delta,
            # Forma recente multi-temporada
            "driver_recent3_avg_finish_pct": d_recent3_pct,
            "driver_recent5_avg_finish_pct": d_recent5_pct,
            "driver_ewma_finish_pct": d_ewma_pct,
            "driver_recent_trend": d_trend,
            "driver_recent5_dnf_rate": d_recent5_dnf,
            "driver_recent5_mech_dnf_rate": d_recent5_mech_dnf,
            "driver_recent5_quali_pct": d_recent5_q_pct,
            # Equipe (temporada atual + linhagem histórica)
            "team_season_starts": t_season_starts,
            "team_season_avg_finish_pct": t_season_avg_pct,
            "team_season_points_per_race": t_season_pts_pr,
            "team_season_dnf_rate": t_season_dnf,
            "team_lineage_recent5_finish_pct": t_lineage_recent5_pct,
            # Forma efetiva com fallback documentado
            "driver_effective_form_pct": d_effective_pct,
            "team_effective_form_pct": t_effective_pct,
            # Histórico nas últimas <=4 corridas no mesmo circuito
            "driver_circuit_starts": d_circ_starts,
            "driver_circuit_avg_finish": d_circ_avg_fin,
            "driver_circuit_avg_finish_pct": d_circ_avg_pct,
            "driver_circuit_best_finish": d_circ_best_fin,
            "driver_circuit_avg_grid_gain": d_circ_grid_gain,
            "driver_circuit_dnf_rate": d_circ_dnf,
            "team_lineage_circuit_avg_finish_pct": t_circ_avg_pct,
            "team_lineage_circuit_avg_quali_pct": t_circ_q_pct,
            # Enriquecimento histórico FastF1 / Pit stops (corridas passadas)
            "driver_hist_race_pace_rel": d_hist_pace_rel,
            "driver_hist_lap_consistency_cv": d_hist_lap_cv,
            "team_hist_pit_duration_sec": t_hist_pit_sec,
            **circuit_stats,
        }
        rows.append(row)

    if rookie_codes:
        fallback_notes.append(
            f"Piloto(s) sem histórico prévio na janela ({', '.join(rookie_codes)}): "
            "atributos individuais mantidos como NaN e flag is_rookie=1."
        )

    return pd.DataFrame(rows), fallback_notes
