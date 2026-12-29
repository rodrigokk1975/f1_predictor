"""Enriquecimento opcional de sessões FastF1 (treinos livres, classificação e corridas passadas).

Regras de segurança temporal:
- `get_race_session_summary` só deve ser usado para corridas estritamente ANTERIORES à corrida-alvo.
- `get_weekend_pre_race_summary` extrai apenas FP1/FP2/FP3 e Classificação (nunca a corrida),
  e só é utilizado no modo `post-qualifying`.
- Sessões sem cobertura (ex.: temporadas < 2018 ou falhas de telemetria) retornam relatório
  explícito de disponibilidade sem gerar exceções fatais nem preencher zeros artificiais.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from f1predict.config import FASTF1_TIMING_MIN_YEAR, AppConfig
from f1predict.data.cache import LocalDataCache
from f1predict.data.entities import canonicalize_driver_id
from f1predict.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class DataAvailabilityReport:
    """Relatório explícito sobre disponibilidade de dados ricos de uma sessão FastF1."""

    year: int
    round_number: int
    session_code: str
    available: bool = False
    has_laps: bool = False
    has_weather: bool = False
    has_race_control: bool = False
    source: str = "unavailable"
    notes: list[str] = field(default_factory=list)


def _timedelta_to_seconds(series: pd.Series) -> pd.Series:
    """Converte uma série de Timedelta/float para segundos em float (NaN quando ausente)."""
    if series.empty:
        return pd.Series(dtype=float)
    if pd.api.types.is_timedelta64_dtype(series):
        return series.dt.total_seconds()
    return pd.to_numeric(series, errors="coerce")


def _safe_session_attr(session: Any, attr: str) -> Any:
    """Acessa propriedades do FastF1 com segurança contra `DataNotLoadedError`."""
    try:
        return getattr(session, attr, None)
    except Exception:
        return None


def _extract_driver_code_to_id(session: Any) -> dict[str, str]:
    """Cria mapa Abbreviation -> driver_id canônico a partir de `session.results`."""
    mapping: dict[str, str] = {}
    results = _safe_session_attr(session, "results")
    if results is None or len(results) == 0:
        return mapping
    for _, row in results.iterrows():
        abbr = str(row.get("Abbreviation", "") or "").strip().upper()
        raw_did = row.get("DriverId", None)
        full_name = row.get("FullName", None)
        did = canonicalize_driver_id(
            driver_id=None if pd.isna(raw_did) else str(raw_did),
            driver_code=abbr or None,
            driver_name=None if pd.isna(full_name) else str(full_name),
        )
        if abbr:
            mapping[abbr] = did
    return mapping


class SessionEnricher:
    """Extrai e faz cache de resumos compactos de sessões FastF1 com verificação de cobertura."""

    def __init__(self, cache: LocalDataCache, config: AppConfig) -> None:
        self.cache = cache
        self.config = config

    def get_race_session_summary(
        self, year: int, round_number: int
    ) -> tuple[pd.DataFrame, DataAvailabilityReport]:
        """Retorna métricas resumidas de uma CORRIDA PASSADA (ritmo, pneus, SC, clima passado).

        Nunca deve ser chamado para a corrida que está sendo prevista.
        """
        report = DataAvailabilityReport(year=year, round_number=round_number, session_code="R")
        if year < FASTF1_TIMING_MIN_YEAR:
            report.notes.append(
                f"Dados detalhados de sessão FastF1 não têm cobertura antes de {FASTF1_TIMING_MIN_YEAR}."
            )
            return pd.DataFrame(), report

        cache_key = f"{year}_R{round_number:02d}"
        cached = self.cache.load_dataframe("session_race", cache_key)
        if cached is not None:
            report.available = not cached.empty
            report.has_laps = not cached.empty
            report.has_weather = "race_had_rain" in cached.columns
            report.has_race_control = "race_sc_vsc_ratio" in cached.columns
            report.source = "cache"
            return cached, report

        self.cache.enable_fastf1_cache()
        try:
            import fastf1

            logger.info("[FASTF1] Carregando sessão de corrida %d R%02d...", year, round_number)
            session = fastf1.get_session(year, round_number, "R")
            session.load(laps=True, telemetry=False, weather=True, messages=True)
        except Exception as exc:
            report.notes.append(f"Falha ao obter sessão R {year} R{round_number:02d}: {exc}")
            logger.warning("Sessão R %d R%02d indisponível no FastF1: %s", year, round_number, exc)
            return pd.DataFrame(), report

        summary_df = self._summarize_race_session(session, year, round_number, report)
        if not summary_df.empty:
            self.cache.save_dataframe("session_race", cache_key, summary_df)
            report.available = True
            report.source = "fastf1"
        return summary_df, report

    def _summarize_race_session(
        self,
        session: Any,
        year: int,
        round_number: int,
        report: DataAvailabilityReport,
    ) -> pd.DataFrame:
        """Agrega voltas, compostos, safety cars e clima de uma corrida concluída."""
        laps = _safe_session_attr(session, "laps")
        if laps is None or laps.empty:
            report.notes.append("Tabela de voltas indisponível para esta corrida.")
            return pd.DataFrame()

        report.has_laps = True
        driver_map = _extract_driver_code_to_id(session)

        # Clima histórico da corrida (exclusivo para análises de corridas já concluídas)
        race_had_rain = np.nan
        race_avg_track_temp = np.nan
        weather = _safe_session_attr(session, "weather_data")
        if weather is not None and not weather.empty:
            report.has_weather = True
            if "Rainfall" in weather.columns:
                rain_vals = weather["Rainfall"].dropna()
                race_had_rain = float(bool(rain_vals.astype(bool).any())) if not rain_vals.empty else np.nan
            if "TrackTemp" in weather.columns:
                tt = pd.to_numeric(weather["TrackTemp"], errors="coerce").dropna()
                if not tt.empty:
                    race_avg_track_temp = float(tt.mean())

        # Status de pista / Safety Car / Bandeira vermelha
        race_sc_vsc_ratio = np.nan
        race_red_flag_count = np.nan
        if "TrackStatus" in laps.columns:
            statuses = laps["TrackStatus"].astype(str)
            sc_mask = statuses.str.contains(r"[4567]", regex=True, na=False)
            race_sc_vsc_ratio = float(sc_mask.mean()) if len(statuses) > 0 else np.nan
            report.has_race_control = True

        rcm = _safe_session_attr(session, "race_control_messages")
        if rcm is not None and not rcm.empty:
            report.has_race_control = True
            msg_col = rcm.get("Message")
            flag_col = rcm.get("Flag")
            red_count = 0
            if flag_col is not None:
                red_count = int(flag_col.astype(str).str.upper().str.contains("RED").sum())
            elif msg_col is not None:
                red_count = int(msg_col.astype(str).str.upper().str.contains("RED FLAG").sum())
            race_red_flag_count = float(red_count)

        laps_df = laps.copy()
        laps_df["lap_sec"] = _timedelta_to_seconds(laps_df["LapTime"])
        valid_mask = laps_df["lap_sec"].notna() & (laps_df["lap_sec"] > 0)
        if "PitInTime" in laps_df.columns:
            valid_mask &= laps_df["PitInTime"].isna()
        if "PitOutTime" in laps_df.columns:
            valid_mask &= laps_df["PitOutTime"].isna()
        if "TrackStatus" in laps_df.columns:
            valid_mask &= laps_df["TrackStatus"].astype(str) == "1"

        clean_laps = laps_df[valid_mask].copy()
        # Remove outliers extremos (> 112% da mediana da corrida)
        race_median_lap = np.nan
        if not clean_laps.empty:
            raw_med = float(clean_laps["lap_sec"].median())
            clean_laps = clean_laps[clean_laps["lap_sec"] <= raw_med * 1.12]
            if not clean_laps.empty:
                race_median_lap = float(clean_laps["lap_sec"].median())

        race_median_speed = np.nan
        if "SpeedST" in laps_df.columns:
            speeds = pd.to_numeric(laps_df["SpeedST"], errors="coerce").dropna()
            if not speeds.empty:
                race_median_speed = float(speeds.median())

        rows: list[dict[str, Any]] = []
        for abbr, grp in laps_df.groupby("Driver", dropna=True):
            abbr_str = str(abbr).strip().upper()
            driver_id = driver_map.get(abbr_str, canonicalize_driver_id(driver_code=abbr_str))

            d_clean = clean_laps[clean_laps["Driver"] == abbr]
            lap_rel = np.nan
            lap_cv = np.nan
            if len(d_clean) >= 3 and pd.notna(race_median_lap) and race_median_lap > 0:
                d_med = float(d_clean["lap_sec"].median())
                lap_rel = d_med / race_median_lap
                if d_med > 0:
                    lap_cv = float(d_clean["lap_sec"].std(ddof=0) / d_med)

            stint_count = (
                float(grp["Stint"].dropna().nunique()) if "Stint" in grp.columns else np.nan
            )
            compounds_used = (
                float(grp["Compound"].dropna().nunique()) if "Compound" in grp.columns else np.nan
            )
            pit_stops = (
                float(grp["PitInTime"].notna().sum()) if "PitInTime" in grp.columns else np.nan
            )
            speed_rel = np.nan
            if "SpeedST" in grp.columns and pd.notna(race_median_speed) and race_median_speed > 0:
                d_speed = pd.to_numeric(grp["SpeedST"], errors="coerce").dropna()
                if not d_speed.empty:
                    speed_rel = float(d_speed.max() / race_median_speed)

            rows.append(
                {
                    "year": year,
                    "round": round_number,
                    "driver_id": driver_id,
                    "driver_code": abbr_str,
                    "race_median_lap_rel": lap_rel,
                    "race_lap_consistency_cv": lap_cv,
                    "race_stint_count": stint_count,
                    "race_compounds_used": compounds_used,
                    "race_pit_stops_fastf1": pit_stops,
                    "race_speed_trap_rel": speed_rel,
                    "race_had_rain": race_had_rain,
                    "race_avg_track_temp": race_avg_track_temp,
                    "race_sc_vsc_ratio": race_sc_vsc_ratio,
                    "race_red_flag_count": race_red_flag_count,
                }
            )

        return pd.DataFrame(rows)

    def get_weekend_pre_race_summary(
        self, year: int, round_number: int
    ) -> tuple[pd.DataFrame, list[DataAvailabilityReport]]:
        """Extrai resumo de TREINOS LIVRES (FP1-FP3) e CLASSIFICAÇÃO (Q) de um fim de semana.

        Usado exclusivamente no modo `post-qualifying` (nunca acessa dados da corrida 'R').
        """
        reports: list[DataAvailabilityReport] = []
        if year < FASTF1_TIMING_MIN_YEAR:
            reports.append(
                DataAvailabilityReport(
                    year=year,
                    round_number=round_number,
                    session_code="FP/Q",
                    available=False,
                    notes=[
                        f"Dados de treinos/classificação FastF1 indisponíveis antes de {FASTF1_TIMING_MIN_YEAR}."
                    ],
                )
            )
            return pd.DataFrame(), reports

        cache_key = f"{year}_R{round_number:02d}"
        cached = self.cache.load_dataframe("session_weekend", cache_key)
        if cached is not None:
            reports.append(
                DataAvailabilityReport(
                    year=year,
                    round_number=round_number,
                    session_code="FP/Q",
                    available=not cached.empty,
                    has_laps=not cached.empty,
                    has_weather="quali_track_temp" in cached.columns,
                    source="cache",
                )
            )
            return cached, reports

        self.cache.enable_fastf1_cache()
        import fastf1

        fp_frames: list[pd.DataFrame] = []
        quali_df = pd.DataFrame()

        # Carrega treinos livres disponíveis (em fins de semana Sprint, FP2/FP3 podem não existir)
        for sess_code in ("FP1", "FP2", "FP3"):
            rep = DataAvailabilityReport(year=year, round_number=round_number, session_code=sess_code)
            try:
                session = fastf1.get_session(year, round_number, sess_code)
                session.load(laps=True, telemetry=False, weather=False, messages=False)
                df_fp = self._summarize_practice_session(session, sess_code)
                if not df_fp.empty:
                    fp_frames.append(df_fp)
                    rep.available = True
                    rep.has_laps = True
                    rep.source = "fastf1"
                else:
                    rep.notes.append("Sem voltas válidas registradas.")
            except Exception as exc:
                rep.notes.append(f"Sessão {sess_code} indisponível: {exc}")
            reports.append(rep)

        # Carrega detalhes de classificação (Q)
        q_rep = DataAvailabilityReport(year=year, round_number=round_number, session_code="Q")
        try:
            q_session = fastf1.get_session(year, round_number, "Q")
            q_session.load(laps=True, telemetry=False, weather=True, messages=False)
            quali_df = self._summarize_qualifying_session(q_session, q_rep)
            if not quali_df.empty:
                q_rep.available = True
                q_rep.has_laps = True
                q_rep.source = "fastf1"
        except Exception as exc:
            q_rep.notes.append(f"Sessão Q indisponível no FastF1: {exc}")
        reports.append(q_rep)

        merged = self._combine_weekend_frames(fp_frames, quali_df, year, round_number)
        if not merged.empty:
            self.cache.save_dataframe("session_weekend", cache_key, merged)
        return merged, reports

    def _summarize_practice_session(self, session: Any, sess_code: str) -> pd.DataFrame:
        """Extrai ritmo de volta rápida, ritmo de long run e consistência de um treino livre."""
        laps = _safe_session_attr(session, "laps")
        if laps is None or laps.empty:
            return pd.DataFrame()

        driver_map = _extract_driver_code_to_id(session)
        df = laps.copy()
        df["lap_sec"] = _timedelta_to_seconds(df["LapTime"])
        valid = df[df["lap_sec"].notna() & (df["lap_sec"] > 0)].copy()
        if valid.empty:
            return pd.DataFrame()

        session_best = float(valid["lap_sec"].min())
        # Long runs: stints com >= 5 voltas válidas (sem pit-in/out)
        clean = valid.copy()
        if "PitInTime" in clean.columns:
            clean = clean[clean["PitInTime"].isna()]
        if "PitOutTime" in clean.columns:
            clean = clean[clean["PitOutTime"].isna()]
        clean = clean[clean["lap_sec"] <= session_best * 1.15]

        long_run_rows: dict[str, float] = {}
        if not clean.empty and "Stint" in clean.columns:
            stint_sizes = clean.groupby(["Driver", "Stint"])["lap_sec"].transform("count")
            lr = clean[stint_sizes >= 5]
            if not lr.empty:
                field_lr_med = float(lr["lap_sec"].median())
                if field_lr_med > 0:
                    for drv, grp in lr.groupby("Driver"):
                        long_run_rows[str(drv).strip().upper()] = float(
                            grp["lap_sec"].median() / field_lr_med
                        )

        rows: list[dict[str, Any]] = []
        for abbr, grp in valid.groupby("Driver", dropna=True):
            abbr_str = str(abbr).strip().upper()
            driver_id = driver_map.get(abbr_str, canonicalize_driver_id(driver_code=abbr_str))
            d_best = float(grp["lap_sec"].min())
            d_clean = clean[clean["Driver"] == abbr]
            cv = np.nan
            if len(d_clean) >= 3:
                d_med = float(d_clean["lap_sec"].median())
                if d_med > 0:
                    cv = float(d_clean["lap_sec"].std(ddof=0) / d_med)
            rows.append(
                {
                    "driver_id": driver_id,
                    "driver_code": abbr_str,
                    "session": sess_code,
                    "fp_best_lap_rel": d_best / session_best if session_best > 0 else np.nan,
                    "fp_long_run_pace_rel": long_run_rows.get(abbr_str, np.nan),
                    "fp_lap_consistency_cv": cv,
                    "fp_laps": float(len(grp)),
                }
            )
        return pd.DataFrame(rows)

    def _summarize_qualifying_session(
        self, session: Any, report: DataAvailabilityReport
    ) -> pd.DataFrame:
        """Extrai métricas de setores, velocidade final e clima da sessão de classificação."""
        laps = _safe_session_attr(session, "laps")
        if laps is None or laps.empty:
            return pd.DataFrame()

        driver_map = _extract_driver_code_to_id(session)
        quali_track_temp = np.nan
        quali_had_rain = np.nan
        weather = _safe_session_attr(session, "weather_data")
        if weather is not None and not weather.empty:
            report.has_weather = True
            if "TrackTemp" in weather.columns:
                tt = pd.to_numeric(weather["TrackTemp"], errors="coerce").dropna()
                if not tt.empty:
                    quali_track_temp = float(tt.mean())
            if "Rainfall" in weather.columns:
                rain_vals = weather["Rainfall"].dropna()
                quali_had_rain = float(bool(rain_vals.astype(bool).any())) if not rain_vals.empty else np.nan

        df = laps.copy()
        df["lap_sec"] = _timedelta_to_seconds(df["LapTime"])
        for col in ("Sector1Time", "Sector2Time", "Sector3Time"):
            if col in df.columns:
                df[col + "_sec"] = _timedelta_to_seconds(df[col])

        med_speed = np.nan
        if "SpeedST" in df.columns:
            sp = pd.to_numeric(df["SpeedST"], errors="coerce").dropna()
            if not sp.empty:
                med_speed = float(sp.median())

        rows: list[dict[str, Any]] = []
        for abbr, grp in df.groupby("Driver", dropna=True):
            abbr_str = str(abbr).strip().upper()
            driver_id = driver_map.get(abbr_str, canonicalize_driver_id(driver_code=abbr_str))
            valid_laps = grp["lap_sec"].dropna()
            best_lap = float(valid_laps.min()) if not valid_laps.empty else np.nan

            # Diferença percentual entre melhor volta real e volta teórica ideal (soma dos melhores setores)
            sector_gap_pct = np.nan
            if (
                pd.notna(best_lap)
                and best_lap > 0
                and all((c + "_sec") in grp.columns for c in ("Sector1Time", "Sector2Time", "Sector3Time"))
            ):
                s1 = grp["Sector1Time_sec"].dropna()
                s2 = grp["Sector2Time_sec"].dropna()
                s3 = grp["Sector3Time_sec"].dropna()
                if not s1.empty and not s2.empty and not s3.empty:
                    theoretical = float(s1.min() + s2.min() + s3.min())
                    if theoretical > 0:
                        sector_gap_pct = max(0.0, (best_lap - theoretical) / theoretical)

            speed_rel = np.nan
            if "SpeedST" in grp.columns and pd.notna(med_speed) and med_speed > 0:
                dsp = pd.to_numeric(grp["SpeedST"], errors="coerce").dropna()
                if not dsp.empty:
                    speed_rel = float(dsp.max() / med_speed)

            rows.append(
                {
                    "driver_id": driver_id,
                    "driver_code": abbr_str,
                    "quali_sector_gap_pct": sector_gap_pct,
                    "quali_speed_trap_rel": speed_rel,
                    "quali_track_temp": quali_track_temp,
                    "quali_had_rain": quali_had_rain,
                }
            )
        return pd.DataFrame(rows)

    def _combine_weekend_frames(
        self,
        fp_frames: list[pd.DataFrame],
        quali_df: pd.DataFrame,
        year: int,
        round_number: int,
    ) -> pd.DataFrame:
        """Agrega todos os treinos livres disponíveis e faz merge com métricas da classificação."""
        fp_agg = pd.DataFrame()
        if fp_frames:
            all_fp = pd.concat(fp_frames, ignore_index=True)
            fp_agg = (
                all_fp.groupby("driver_id", as_index=False)
                .agg(
                    fp_best_lap_rel=("fp_best_lap_rel", "min"),
                    fp_long_run_pace_rel=("fp_long_run_pace_rel", "mean"),
                    fp_lap_consistency_cv=("fp_lap_consistency_cv", "mean"),
                    fp_total_laps=("fp_laps", "sum"),
                    fp_sessions_count=("session", "nunique"),
                )
            )

        if fp_agg.empty and quali_df.empty:
            return pd.DataFrame()
        if fp_agg.empty:
            merged = quali_df.copy()
        elif quali_df.empty:
            merged = fp_agg.copy()
        else:
            merged = pd.merge(
                quali_df,
                fp_agg,
                on="driver_id",
                how="outer",
            )

        merged["year"] = year
        merged["round"] = round_number
        return merged
