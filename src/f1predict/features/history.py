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


def _to_clean_float_array(values: pd.Series | np.ndarray) -> np.ndarray:
    """Converte rapidamente série/array numérico para vetor NumPy sem NaNs."""
    if isinstance(values, pd.Series):
        arr = values.to_numpy(dtype=float, na_value=np.nan)
    else:
        arr = np.asarray(values, dtype=float)
    return arr[np.isfinite(arr)]


def _nanmean(values: pd.Series | np.ndarray) -> float:
    arr = _to_clean_float_array(values)
    return float(arr.mean()) if arr.size > 0 else float("nan")


def _ewma_last(values: pd.Series | np.ndarray, halflife: float = 3.0) -> float:
    arr = _to_clean_float_array(values)
    if arr.size == 0:
        return float("nan")
    weights = np.power(0.5, np.arange(arr.size - 1, -1, -1, dtype=float) / halflife)
    return float(np.dot(arr, weights) / weights.sum())


def _linear_slope(values: pd.Series | np.ndarray) -> float:
    """Inclinação linear da série recente (negativo = melhorando posição, positivo = piorando)."""
    arr = _to_clean_float_array(values)
    if arr.size < 3:
        return float("nan")
    x = np.arange(arr.size, dtype=float)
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

    # Pre-indexa agrupamentos por piloto e equipe uma unica vez por corrida (evita fatiamentos repetidos)
    d_all_map = {str(k): g for k, g in hist.groupby("driver_id", sort=False)} if not hist.empty else {}
    d_season_map = (
        {str(k): g for k, g in season_hist.groupby("driver_id", sort=False)}
        if not season_hist.empty
        else {}
    )
    t_season_map = (
        {str(k): g for k, g in season_hist.groupby("constructor_id", sort=False)}
        if not season_hist.empty
        else {}
    )
    # Lookup O(1) para duelo contra companheiro de equipe: (constructor_id, race_key) -> [(driver_id, finish_pct)]
    team_race_finishes: dict[tuple[str, int], list[tuple[str, float]]] = {}
    if not season_hist.empty:
        for cons_k, rk_k, did_k, fp_k in zip(
            season_hist["constructor_id"].tolist(),
            season_hist["race_key"].tolist(),
            season_hist["driver_id"].tolist(),
            season_hist["finish_pct"].to_numpy(dtype=float, na_value=np.nan),
            strict=False,
        ):
            if np.isfinite(fp_k):
                team_race_finishes.setdefault((str(cons_k), int(rk_k)), []).append(
                    (str(did_k), float(fp_k))
                )

    # Pre-calcula EWMA recente de cada linhagem de equipe uma unica vez por corrida
    t_lineage_recent5_map: dict[str, float] = {}
    if not hist.empty:
        lin_by_race = hist.groupby(["constructor_lineage_id", "race_key"], sort=True)[
            "finish_pct"
        ].mean()
        for lin_id, grp_s in lin_by_race.groupby(level=0, sort=False):
            arr = grp_s.to_numpy(dtype=float, na_value=np.nan)[-5:]
            t_lineage_recent5_map[str(lin_id)] = _ewma_last(arr, halflife=2.5)

    # Pre-calcula estatísticas da equipe na temporada uma única vez por equipe
    t_season_stats_map: dict[str, tuple[float, float, float, float]] = {}
    for cid_k, grp in t_season_map.items():
        starts = float(grp["race_key"].nunique())
        avg_pct = _nanmean(grp["finish_pct"])
        pts_pr = float(grp.groupby("race_key")["points"].sum().mean())
        dnf_r = _nanmean(grp["is_dnf_num"])
        t_season_stats_map[cid_k] = (starts, avg_pct, pts_pr, dnf_r)

    q_driver_map = (
        {str(k): g.sort_values("race_key") for k, g in q_work.groupby("driver_id", sort=False)}
        if not q_work.empty
        else {}
    )
    d_circ_map = (
        {str(k): g for k, g in circuit_recent_df.groupby("driver_id", sort=False)}
        if not circuit_recent_df.empty
        else {}
    )
    t_circ_map = (
        {str(k): g for k, g in circuit_recent_df.groupby("constructor_lineage_id", sort=False)}
        if not circuit_recent_df.empty
        else {}
    )
    t_circ_q_map = (
        {str(k): g for k, g in circuit_recent_q.groupby("constructor_lineage_id", sort=False)}
        if not circuit_recent_q.empty
        else {}
    )
    sr_driver_map = (
        {str(k): g for k, g in sr_sorted.groupby("driver_id", sort=False)}
        if not sr_sorted.empty
        else {}
    )
    pit_lineage_map = (
        {str(k): g for k, g in pit_with_team.groupby("constructor_lineage_id", sort=False)}
        if not pit_with_team.empty
        else {}
    )
    empty_df = pd.DataFrame()

    rows: list[dict[str, Any]] = []
    rookie_codes: list[str] = []

    for _, ent in entrants.iterrows():
        did = str(ent["driver_id"])
        cons_id = str(ent["constructor_id"])
        lineage_id = str(ent["constructor_lineage_id"])

        d_all = d_all_map.get(did, empty_df)
        d_season = d_season_map.get(did, empty_df)

        # Estreante / mudança de equipe (usando listas/arrays NumPy sem copiar DataFrames)
        career_starts = float(len(d_all))
        is_rookie = 1.0 if career_starts == 0 else 0.0
        if is_rookie > 0:
            rookie_codes.append(str(ent.get("driver_code", did)))

        if not d_all.empty:
            d_all_lin = d_all["constructor_lineage_id"].tolist()
            d_all_years = d_all["year"].to_numpy(dtype=int)
            driver_team_tenure = float(sum(1 for x in d_all_lin if str(x) == lineage_id))
            prev_indices = np.nonzero(d_all_years < target_year)[0]
            if prev_indices.size > 0:
                last_prev_lineage = str(d_all_lin[int(prev_indices[-1])])
                is_new_team = 1.0 if last_prev_lineage != lineage_id else 0.0
            else:
                is_new_team = 1.0
        else:
            driver_team_tenure = 0.0
            is_new_team = 0.0

        # Estatísticas do piloto na temporada atual (até r - 1)
        d_season_starts = float(len(d_season))
        if not d_season.empty:
            d_season_avg_fin = _nanmean(d_season["finish_position"])
            d_season_avg_pct = _nanmean(d_season["finish_pct"])
            d_season_pts_pr = _nanmean(d_season["points"])
            d_season_dnf = _nanmean(d_season["is_dnf_num"])
            d_season_racecraft = _nanmean(d_season["grid_gain"])
        else:
            d_season_avg_fin = float("nan")
            d_season_avg_pct = float("nan")
            d_season_pts_pr = float("nan")
            d_season_dnf = float("nan")
            d_season_racecraft = float("nan")

        # Quali na temporada atual e recente
        d_q_all = q_driver_map.get(did, empty_df)
        if not d_q_all.empty:
            q_years = d_q_all["year"].to_numpy(dtype=int)
            q_pcts = d_q_all["quali_pct"].to_numpy(dtype=float, na_value=np.nan)
            d_season_avg_q_pct = _nanmean(q_pcts[q_years == target_year])
            d_recent5_q_pct = _ewma_last(q_pcts[-5:], halflife=2.5)
        else:
            d_season_avg_q_pct = float("nan")
            d_recent5_q_pct = float("nan")

        # Duelo contra companheiro de equipe na temporada atual (O(1) via lookup)
        teammate_delta = float("nan")
        if not d_season.empty:
            diffs: list[float] = []
            for rk_val, fp_val in zip(
                d_season["race_key"].tolist(),
                d_season["finish_pct"].to_numpy(dtype=float, na_value=np.nan),
                strict=False,
            ):
                if not np.isfinite(fp_val):
                    continue
                entries = team_race_finishes.get((cons_id, int(rk_val)), [])
                mate_vals = [val for m_did, val in entries if m_did != did]
                if mate_vals:
                    diffs.append(float(fp_val) - float(np.mean(mate_vals)))
            if diffs:
                teammate_delta = float(np.mean(diffs))

        # Forma recente multi-temporada via fatiamento NumPy (zero cópias DataFrame)
        if not d_all.empty:
            all_fp = d_all["finish_pct"].to_numpy(dtype=float, na_value=np.nan)
            all_dnf = d_all["is_dnf_num"].to_numpy(dtype=float, na_value=np.nan)
            all_mech = d_all["is_mech_dnf_num"].to_numpy(dtype=float, na_value=np.nan)
            d_recent3_pct = _nanmean(all_fp[-3:])
            d_recent5_pct = _nanmean(all_fp[-5:])
            d_ewma_pct = _ewma_last(all_fp[-10:], halflife=3.0)
            d_trend = _linear_slope(all_fp[-5:])
            d_recent5_dnf = _nanmean(all_dnf[-5:])
            d_recent5_mech_dnf = _nanmean(all_mech[-5:])
        else:
            d_recent3_pct = float("nan")
            d_recent5_pct = float("nan")
            d_ewma_pct = float("nan")
            d_trend = float("nan")
            d_recent5_dnf = float("nan")
            d_recent5_mech_dnf = float("nan")

        # Estatísticas da equipe na temporada atual e recente por linhagem (pré-calculadas)
        t_season_starts, t_season_avg_pct, t_season_pts_pr, t_season_dnf = t_season_stats_map.get(
            cons_id, (0.0, float("nan"), float("nan"), float("nan"))
        )
        t_lineage_recent5_pct = t_lineage_recent5_map.get(lineage_id, float("nan"))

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
        d_circ = d_circ_map.get(did, empty_df)
        t_circ = t_circ_map.get(lineage_id, empty_df)
        t_circ_q = t_circ_q_map.get(lineage_id, empty_df)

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
        d_sr = sr_driver_map.get(did, empty_df).tail(5)
        if not d_sr.empty:
            d_hist_pace_rel = _nanmean(d_sr["race_median_lap_rel"])
            d_hist_lap_cv = _nanmean(d_sr["race_lap_consistency_cv"])

        # Eficiência histórica de pit stops da equipe
        t_hist_pit_sec = float("nan")
        t_p = pit_lineage_map.get(lineage_id, empty_df).tail(10)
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
