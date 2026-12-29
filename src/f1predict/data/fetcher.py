"""Aquisição de dados via FastF1 e integração Jolpica-F1 (`fastf1.ergast.Ergast`).

Características principais:
- Usa FastF1 (com cache em disco ativado) + cache local em Parquet para evitar downloads repetidos.
- Pagina automaticamente respostas da Jolpica-F1 com controle conservador de rate-limit e retry.
- Garante busca estendida por `circuit_id` quando um circuito possui menos de 3 corridas anteriores
  na janela principal (ex.: circuitos que retornaram ao calendário).
- Integra `SessionEnricher` para enriquecimento com treinos livres, classificação e corridas passadas.
"""

from __future__ import annotations

import time
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from f1predict.config import (
    JOLPICA_PITSTOPS_MIN_YEAR,
    AppConfig,
    FinishCategory,
    get_regulation_era,
)
from f1predict.data.cache import LocalDataCache
from f1predict.data.entities import (
    canonicalize_circuit_id,
    canonicalize_constructor,
    canonicalize_driver_id,
    classify_finish_status,
    get_circuit_track_type,
)
from f1predict.data.session_enricher import DataAvailabilityReport, SessionEnricher
from f1predict.logging_utils import get_logger

logger = get_logger(__name__)


class DataFetchError(RuntimeError):
    """Erro explícito ao obter dados externos do FastF1/Jolpica-F1."""


@dataclass
class HistoricalDataset:
    """Conjunto estruturado de tabelas históricas carregadas e normalizadas."""

    schedules: pd.DataFrame = field(default_factory=pd.DataFrame)
    race_results: pd.DataFrame = field(default_factory=pd.DataFrame)
    qualifying: pd.DataFrame = field(default_factory=pd.DataFrame)
    sprints: pd.DataFrame = field(default_factory=pd.DataFrame)
    pit_stops: pd.DataFrame = field(default_factory=pd.DataFrame)
    session_race: pd.DataFrame = field(default_factory=pd.DataFrame)
    session_weekend: pd.DataFrame = field(default_factory=pd.DataFrame)
    availability_reports: list[DataAvailabilityReport] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _norm_text(value: str) -> str:
    return (
        unicodedata.normalize("NFKD", str(value))
        .encode("ascii", "ignore")
        .decode("ascii")
        .strip()
        .lower()
    )


def _parse_time_to_seconds(value: Any) -> float:
    """Converte Timedelta, string `M:SS.mmm` ou float para segundos (NaN quando ausente)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return float("nan")
    if pd.isna(value):
        return float("nan")
    if isinstance(value, pd.Timedelta):
        return float(value.total_seconds())
    if isinstance(value, (int, float, np.number)):
        return float(value)
    text = str(value).strip()
    if not text or text.lower() in {"nan", "nat", "none", ""}:
        return float("nan")
    try:
        td = pd.to_timedelta(text if text.count(":") == 2 else f"00:{text}" if ":" in text else f"00:00:{text}")
        return float(td.total_seconds())
    except Exception:
        return float("nan")


def _safe_float(value: Any) -> float:
    if value is None or pd.isna(value):
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


class F1DataFetcher:
    """Cliente de coleta de dados F1 baseado em FastF1 e Jolpica-F1 com cache local."""

    def __init__(
        self,
        config: AppConfig | None = None,
        cache: LocalDataCache | None = None,
        ergast_client: Any | None = None,
        session_enricher: SessionEnricher | None = None,
    ) -> None:
        self.config = config or AppConfig()
        self.cache = cache or LocalDataCache(self.config)
        self._ergast = ergast_client
        self.enricher = session_enricher or SessionEnricher(self.cache, self.config)
        self._last_api_call = 0.0

    @property
    def ergast(self) -> Any:
        """Instancia sob demanda o cliente `fastf1.ergast.Ergast` (Jolpica-F1)."""
        if self._ergast is None:
            self.cache.enable_fastf1_cache()
            from fastf1.ergast import Ergast

            self._ergast = Ergast(result_type="pandas", auto_cast=True)
        return self._ergast

    def _throttle(self) -> None:
        delay = self.config.jolpica_min_delay_seconds
        if delay <= 0:
            return
        elapsed = time.monotonic() - self._last_api_call
        if elapsed < delay:
            time.sleep(delay - elapsed)
        self._last_api_call = time.monotonic()

    def _call_with_retry(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Executa chamada externa com backoff exponencial em erros transitórios / HTTP 429."""
        last_exc: Exception | None = None
        for attempt in range(1, self.config.jolpica_max_retries + 1):
            self._throttle()
            try:
                return fn(*args, **kwargs)
            except ValueError:
                raise
            except Exception as exc:
                last_exc = exc
                msg = str(exc).lower()
                is_rate_limit = "429" in msg or "too many requests" in msg or "rate" in msg
                wait = (5.0 * (2 ** (attempt - 1))) if is_rate_limit else (1.0 * attempt)
                if attempt < self.config.jolpica_max_retries:
                    logger.warning(
                        "Falha na chamada FastF1/Jolpica (tentativa %d/%d): %s. "
                        "Aguardando %.1fs...",
                        attempt,
                        self.config.jolpica_max_retries,
                        exc,
                        wait,
                    )
                    time.sleep(wait)
        raise DataFetchError(f"Erro ao obter dados externos após retentativas: {last_exc}") from last_exc

    def _collect_paginated_multi(
        self,
        fn: Callable[..., Any],
        **kwargs: Any,
    ) -> list[tuple[pd.Series, pd.DataFrame]]:
        """Coleta todas as páginas de um endpoint ErgastMultiResponse (Jolpica limita 100/página)."""
        pairs: list[tuple[pd.Series, pd.DataFrame]] = []
        resp = self._call_with_retry(fn, limit=100, **kwargs)
        page_guard = 0

        while resp is not None and page_guard < 50:
            page_guard += 1
            desc = getattr(resp, "description", None)
            content = getattr(resp, "content", None)
            if desc is not None and content is not None and len(desc) > 0:
                for i in range(min(len(desc), len(content))):
                    df_item = content[i]
                    if isinstance(df_item, pd.DataFrame) and not df_item.empty:
                        pairs.append((desc.iloc[i], df_item))

            # FastF1 marca is_complete=False em toda página com offset > 0;
            # verificamos offset + limit >= total e também tratamos ValueError("No more data").
            headers = getattr(resp, "_response_headers", None)
            if isinstance(headers, dict) and "total" in headers and "limit" in headers:
                n_last = int(headers.get("offset", 0)) + int(headers.get("limit", 0))
                if n_last >= int(headers.get("total", 0)):
                    break
            elif getattr(resp, "is_complete", True):
                break

            next_fn = getattr(resp, "get_next_result_page", None)
            if next_fn is None:
                break
            try:
                resp = self._call_with_retry(next_fn)
            except ValueError:
                break

        return pairs

    # ------------------------------------------------------------------
    # Calendário da temporada
    # ------------------------------------------------------------------
    def get_season_schedule(self, year: int, force_refresh: bool = False) -> pd.DataFrame:
        """Retorna calendário normalizado da temporada com `circuit_id` canônico."""
        cache_key = str(year)
        if not force_refresh:
            cached = self.cache.load_dataframe("schedules", cache_key)
            if cached is not None and not cached.empty:
                return cached

        logger.info("[JOLPICA/FASTF1] Baixando calendário da temporada %d...", year)
        df = self._fetch_schedule_from_ergast(year)
        if df.empty:
            df = self._fetch_schedule_from_fastf1(year)
        if df.empty:
            raise DataFetchError(
                f"Não foi possível obter o calendário da temporada {year} via FastF1/Jolpica-F1."
            )

        df = df.sort_values(["year", "round"]).reset_index(drop=True)
        self.cache.save_dataframe("schedules", cache_key, df)
        return df

    def _fetch_schedule_from_ergast(self, year: int) -> pd.DataFrame:
        try:
            raw = self._call_with_retry(self.ergast.get_race_schedule, season=year, limit=100)
        except Exception as exc:
            logger.warning("Calendário %d indisponível na Jolpica (%s); tentando FastF1...", year, exc)
            return pd.DataFrame()

        if raw is None or len(raw) == 0:
            return pd.DataFrame()

        rows: list[dict[str, Any]] = []
        for _, row in raw.iterrows():
            rnd = int(_safe_float(row.get("round", np.nan)))
            event_name = str(row.get("raceName", "") or "").strip()
            raw_cid = str(row.get("circuitId", "") or "").strip()
            cname = str(row.get("circuitName", "") or "").strip()
            country = str(row.get("country", "") or "").strip()
            locality = str(row.get("locality", "") or "").strip()
            raw_date = row.get("raceDate", row.get("date", None))
            event_date = pd.to_datetime(raw_date, errors="coerce")
            cid = canonicalize_circuit_id(
                circuit_id=raw_cid or None,
                circuit_name=cname or None,
                location=locality or None,
                event_name=event_name or None,
                year=year,
            )
            rows.append(
                {
                    "year": year,
                    "round": rnd,
                    "event_name": event_name,
                    "circuit_id": cid,
                    "jolpica_circuit_id": raw_cid or cid,
                    "circuit_name": cname or event_name,
                    "country": country,
                    "location": locality,
                    "event_date": event_date,
                    "track_type": get_circuit_track_type(cid),
                    "regulation_era": get_regulation_era(year).value,
                }
            )
        return pd.DataFrame(rows)

    def _fetch_schedule_from_fastf1(self, year: int) -> pd.DataFrame:
        self.cache.enable_fastf1_cache()
        try:
            import fastf1

            sched = fastf1.get_event_schedule(year, include_testing=False)
        except Exception as exc:
            logger.warning("Calendário FastF1 %d falhou: %s", year, exc)
            return pd.DataFrame()

        if sched is None or sched.empty:
            return pd.DataFrame()

        rows: list[dict[str, Any]] = []
        for _, row in sched.iterrows():
            rnd = _safe_float(row.get("RoundNumber", np.nan))
            if np.isnan(rnd) or rnd <= 0:
                continue
            event_name = str(row.get("EventName", "") or "").strip()
            location = str(row.get("Location", "") or "").strip()
            country = str(row.get("Country", "") or "").strip()
            event_date = pd.to_datetime(row.get("EventDate", None), errors="coerce")
            cid = canonicalize_circuit_id(
                location=location or None,
                event_name=event_name or None,
                year=year,
            )
            rows.append(
                {
                    "year": year,
                    "round": int(rnd),
                    "event_name": event_name,
                    "circuit_id": cid,
                    "jolpica_circuit_id": cid,
                    "circuit_name": location or event_name,
                    "country": country,
                    "location": location,
                    "event_date": event_date,
                    "track_type": get_circuit_track_type(cid),
                    "regulation_era": get_regulation_era(year).value,
                }
            )
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Resultados de corrida, classificação, sprint e pit stops
    # ------------------------------------------------------------------
    def _normalize_race_pairs(
        self, pairs: list[tuple[pd.Series, pd.DataFrame]]
    ) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for desc, content_df in pairs:
            year = int(_safe_float(desc.get("season", np.nan)))
            rnd = int(_safe_float(desc.get("round", np.nan)))
            event_name = str(desc.get("raceName", "") or "").strip()
            raw_cid = str(desc.get("circuitId", "") or "").strip()
            cname = str(desc.get("circuitName", "") or "").strip()
            locality = str(desc.get("locality", "") or "").strip()
            event_date = pd.to_datetime(desc.get("raceDate", desc.get("date", None)), errors="coerce")
            cid = canonicalize_circuit_id(
                circuit_id=raw_cid or None,
                circuit_name=cname or None,
                location=locality or None,
                event_name=event_name or None,
                year=year,
            )

            for _, r in content_df.iterrows():
                raw_did = r.get("driverId", None)
                code = str(r.get("driverCode", "") or "").strip().upper()
                given = str(r.get("givenName", "") or "").strip()
                family = str(r.get("familyName", "") or "").strip()
                full_name = f"{given} {family}".strip() or code
                did = canonicalize_driver_id(
                    driver_id=None if pd.isna(raw_did) else str(raw_did),
                    driver_code=code or None,
                    driver_name=full_name or None,
                )
                raw_cons = r.get("constructorId", None)
                tname = str(r.get("constructorName", "") or "").strip()
                cons_id, lineage_id = canonicalize_constructor(
                    constructor_id=None if pd.isna(raw_cons) else str(raw_cons),
                    team_name=tname or None,
                )

                grid_raw = _safe_float(r.get("grid", np.nan))
                # Na Jolpica, grid == 0 representa largada do pit lane / sem grid definido
                grid_pos = np.nan if (np.isnan(grid_raw) or grid_raw <= 0) else grid_raw
                fin_pos = _safe_float(r.get("position", np.nan))
                pos_text = str(r.get("positionText", "") or "").strip()
                status = str(r.get("status", "") or "").strip()
                fcat = classify_finish_status(status)

                is_dns = fcat == FinishCategory.DNS or pos_text.upper() in {"W", "N"}
                is_dsq = fcat == FinishCategory.DSQ or pos_text.upper() == "D"
                is_dnf = fcat in {
                    FinishCategory.DNF_MECHANICAL,
                    FinishCategory.DNF_INCIDENT,
                    FinishCategory.DNF_OTHER,
                } or (pos_text.upper() == "R" and not is_dns and not is_dsq)

                rows.append(
                    {
                        "year": year,
                        "round": rnd,
                        "circuit_id": cid,
                        "event_date": event_date,
                        "driver_id": did,
                        "driver_code": code or did[:3].upper(),
                        "driver_name": full_name,
                        "constructor_id": cons_id,
                        "constructor_lineage_id": lineage_id,
                        "team_name": tname or cons_id.replace("_", " ").title(),
                        "grid_position": grid_pos,
                        "finish_position": np.nan if is_dns else fin_pos,
                        "classified_position": pos_text,
                        "points": _safe_float(r.get("points", 0.0)),
                        "laps_completed": _safe_float(r.get("laps", np.nan)),
                        "status": status,
                        "finish_category": fcat.value,
                        "is_dnf": bool(is_dnf),
                        "is_dsq": bool(is_dsq),
                        "is_dns": bool(is_dns),
                    }
                )
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows)
        return df.drop_duplicates(subset=["year", "round", "driver_id"]).sort_values(
            ["year", "round", "finish_position"], na_position="last"
        ).reset_index(drop=True)

    def get_season_race_results(self, year: int, force_refresh: bool = False) -> pd.DataFrame:
        """Obtém resultados oficiais de todas as corridas concluídas de uma temporada."""
        cache_key = str(year)
        if not force_refresh:
            cached = self.cache.load_dataframe("race_results", cache_key)
            if cached is not None:
                return cached

        logger.info("[JOLPICA] Baixando resultados de corrida da temporada %d...", year)
        try:
            pairs = self._collect_paginated_multi(self.ergast.get_race_results, season=year)
            df = self._normalize_race_pairs(pairs)
        except Exception as exc:
            logger.warning("Falha ao baixar resultados de corrida %d: %s", year, exc)
            return pd.DataFrame()

        if not df.empty:
            self.cache.save_dataframe("race_results", cache_key, df)
        return df

    def _normalize_qualifying_pairs(
        self, pairs: list[tuple[pd.Series, pd.DataFrame]]
    ) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for desc, content_df in pairs:
            year = int(_safe_float(desc.get("season", np.nan)))
            rnd = int(_safe_float(desc.get("round", np.nan)))
            for _, r in content_df.iterrows():
                raw_did = r.get("driverId", None)
                code = str(r.get("driverCode", "") or "").strip().upper()
                given = str(r.get("givenName", "") or "").strip()
                family = str(r.get("familyName", "") or "").strip()
                full_name = f"{given} {family}".strip() or code
                did = canonicalize_driver_id(
                    driver_id=None if pd.isna(raw_did) else str(raw_did),
                    driver_code=code or None,
                    driver_name=full_name or None,
                )
                raw_cons = r.get("constructorId", None)
                tname = str(r.get("constructorName", "") or "").strip()
                cons_id, lineage_id = canonicalize_constructor(
                    constructor_id=None if pd.isna(raw_cons) else str(raw_cons),
                    team_name=tname or None,
                )
                q1 = _parse_time_to_seconds(r.get("Q1", None))
                q2 = _parse_time_to_seconds(r.get("Q2", None))
                q3 = _parse_time_to_seconds(r.get("Q3", None))
                valid_q = [t for t in (q1, q2, q3) if not np.isnan(t) and t > 0]
                best_q = min(valid_q) if valid_q else float("nan")

                rows.append(
                    {
                        "year": year,
                        "round": rnd,
                        "driver_id": did,
                        "driver_code": code or did[:3].upper(),
                        "driver_name": full_name,
                        "constructor_id": cons_id,
                        "constructor_lineage_id": lineage_id,
                        "team_name": tname or cons_id.replace("_", " ").title(),
                        "quali_position": _safe_float(r.get("position", np.nan)),
                        "q1_sec": q1,
                        "q2_sec": q2,
                        "q3_sec": q3,
                        "best_quali_sec": best_q,
                    }
                )
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows)
        return df.drop_duplicates(subset=["year", "round", "driver_id"]).sort_values(
            ["year", "round", "quali_position"], na_position="last"
        ).reset_index(drop=True)

    def get_season_qualifying_results(self, year: int, force_refresh: bool = False) -> pd.DataFrame:
        """Obtém resultados de classificação de todas as etapas disponíveis da temporada."""
        cache_key = str(year)
        if not force_refresh:
            cached = self.cache.load_dataframe("qualifying", cache_key)
            if cached is not None:
                return cached

        logger.info("[JOLPICA] Baixando resultados de classificação da temporada %d...", year)
        try:
            pairs = self._collect_paginated_multi(self.ergast.get_qualifying_results, season=year)
            df = self._normalize_qualifying_pairs(pairs)
        except Exception as exc:
            logger.warning("Falha ao baixar classificação %d: %s", year, exc)
            return pd.DataFrame()

        if not df.empty:
            self.cache.save_dataframe("qualifying", cache_key, df)
        return df

    def get_season_sprint_results(self, year: int, force_refresh: bool = False) -> pd.DataFrame:
        """Obtém resultados de corridas Sprint (temporadas >= 2021)."""
        if year < 2021:
            return pd.DataFrame()

        cache_key = str(year)
        if not force_refresh:
            cached = self.cache.load_dataframe("sprints", cache_key)
            if cached is not None:
                return cached

        logger.info("[JOLPICA] Baixando resultados de Sprint da temporada %d...", year)
        try:
            pairs = self._collect_paginated_multi(self.ergast.get_sprint_results, season=year)
        except Exception as exc:
            logger.debug("Sprint %d indisponível ou ausente: %s", year, exc)
            return pd.DataFrame()

        rows: list[dict[str, Any]] = []
        for desc, content_df in pairs:
            rnd = int(_safe_float(desc.get("round", np.nan)))
            for _, r in content_df.iterrows():
                raw_did = r.get("driverId", None)
                code = str(r.get("driverCode", "") or "").strip().upper()
                did = canonicalize_driver_id(
                    driver_id=None if pd.isna(raw_did) else str(raw_did),
                    driver_code=code or None,
                )
                rows.append(
                    {
                        "year": year,
                        "round": rnd,
                        "driver_id": did,
                        "sprint_position": _safe_float(r.get("position", np.nan)),
                        "sprint_points": _safe_float(r.get("points", 0.0)),
                    }
                )
        df = pd.DataFrame(rows)
        if not df.empty:
            df = df.drop_duplicates(subset=["year", "round", "driver_id"])
            self.cache.save_dataframe("sprints", cache_key, df)
        return df

    def get_race_pit_stops(
        self, year: int, round_number: int, force_refresh: bool = False
    ) -> pd.DataFrame:
        """Obtém resumo de pit stops por piloto para uma corrida passada (>= 2011)."""
        if year < JOLPICA_PITSTOPS_MIN_YEAR:
            return pd.DataFrame()

        cache_key = f"{year}_R{round_number:02d}"
        if not force_refresh:
            cached = self.cache.load_dataframe("pit_stops", cache_key)
            if cached is not None:
                return cached

        try:
            pairs = self._collect_paginated_multi(
                self.ergast.get_pit_stops, season=year, round=round_number
            )
        except Exception as exc:
            logger.debug("Pit stops %d R%02d indisponíveis: %s", year, round_number, exc)
            return pd.DataFrame()

        rows: list[dict[str, Any]] = []
        for _desc, content_df in pairs:
            for _, r in content_df.iterrows():
                raw_did = r.get("driverId", None)
                did = canonicalize_driver_id(driver_id=None if pd.isna(raw_did) else str(raw_did))
                dur = _parse_time_to_seconds(r.get("duration", None))
                rows.append({"driver_id": did, "duration_sec": dur})

        if not rows:
            return pd.DataFrame()

        raw_df = pd.DataFrame(rows)
        agg = (
            raw_df.groupby("driver_id", as_index=False)
            .agg(
                pit_stop_count=("duration_sec", "size"),
                avg_pit_duration_sec=("duration_sec", "mean"),
            )
        )
        agg["year"] = year
        agg["round"] = round_number
        self.cache.save_dataframe("pit_stops", cache_key, agg)
        return agg

    # ------------------------------------------------------------------
    # Busca estendida de histórico por circuito (pelo menos últimas 3-4 corridas)
    # ------------------------------------------------------------------
    def get_extended_circuit_history(
        self,
        circuit_id: str,
        before_year: int,
        jolpica_circuit_id: str | None = None,
        max_races: int = 4,
        existing_years: set[int] | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Busca na Jolpica-F1 edições anteriores do mesmo circuito fora da janela principal.

        Garante que circuitos que retornaram ao calendário (ex.: Xangai, Ímola) obtenham
        ao menos as últimas 3 (até `max_races`) corridas anteriores quando existirem no histórico,
        sempre respeitando o corte temporal estrito (`year < before_year`) e pulando anos que já
        foram carregados na janela principal para economizar requisições.
        """
        query_cid = jolpica_circuit_id or circuit_id
        cache_key = f"{circuit_id}_before_{before_year}"
        cached_r = self.cache.load_dataframe("circuit_history_races", cache_key)
        cached_q = self.cache.load_dataframe("circuit_history_quali", cache_key)
        if cached_r is not None:
            return cached_r, (cached_q if cached_q is not None else pd.DataFrame())

        logger.info(
            "[JOLPICA] Buscando histórico estendido para circuito '%s' anterior a %d...",
            circuit_id,
            before_year,
        )
        try:
            seasons_df = self._call_with_retry(
                self.ergast.get_seasons, circuit=query_cid, limit=100
            )
        except Exception as exc:
            logger.warning(
                "Histórico estendido indisponível para circuito '%s': %s", circuit_id, exc
            )
            return pd.DataFrame(), pd.DataFrame()

        if seasons_df is None or len(seasons_df) == 0 or "season" not in seasons_df.columns:
            self.cache.save_dataframe("circuit_history_races", cache_key, pd.DataFrame())
            return pd.DataFrame(), pd.DataFrame()

        skip_years = existing_years or set()
        candidate_years = sorted(
            {
                int(_safe_float(val))
                for val in seasons_df["season"].tolist()
                if not np.isnan(_safe_float(val)) and int(_safe_float(val)) < before_year
            }
        )[-max_races:]
        past_years = [y for y in candidate_years if y not in skip_years]

        race_frames: list[pd.DataFrame] = []
        quali_frames: list[pd.DataFrame] = []

        for y in past_years:
            try:
                r_pairs = self._collect_paginated_multi(
                    self.ergast.get_race_results, season=y, circuit=query_cid
                )
                r_df = self._normalize_race_pairs(r_pairs)
                if not r_df.empty:
                    r_df = r_df[r_df["circuit_id"] == circuit_id]
                    if not r_df.empty:
                        race_frames.append(r_df)
            except Exception as exc:
                logger.debug("Falha em resultado histórico %d (%s): %s", y, circuit_id, exc)
            try:
                q_pairs = self._collect_paginated_multi(
                    self.ergast.get_qualifying_results, season=y, circuit=query_cid
                )
                q_df = self._normalize_qualifying_pairs(q_pairs)
                if not q_df.empty:
                    quali_frames.append(q_df)
            except Exception as exc:
                logger.debug("Falha em quali histórico %d (%s): %s", y, circuit_id, exc)

        out_r = pd.concat(race_frames, ignore_index=True) if race_frames else pd.DataFrame()
        out_q = pd.concat(quali_frames, ignore_index=True) if quali_frames else pd.DataFrame()
        # Salva inclusive DataFrame vazio no cache para circuitos novos (ex.: Miami/Las Vegas)
        # não consultarem novamente a API a cada execução
        self.cache.save_dataframe("circuit_history_races", cache_key, out_r)
        self.cache.save_dataframe("circuit_history_quali", cache_key, out_q)
        return out_r, out_q

    # ------------------------------------------------------------------
    # Resolução de evento e disponibilidade da classificação
    # ------------------------------------------------------------------
    def resolve_event(
        self,
        year: int,
        round_number: int | None = None,
        event_name: str | None = None,
    ) -> pd.Series:
        """Identifica uma corrida do calendário por número de etapa ou nome do GP/circuito."""
        schedule = self.get_season_schedule(year)
        if round_number is not None:
            match = schedule[schedule["round"] == round_number]
            if not match.empty:
                return match.iloc[0]
            valid = ", ".join(f"{int(r.round)} ({r.event_name})" for _, r in schedule.iterrows())
            raise DataFetchError(
                f"Etapa {round_number} não encontrada no calendário de {year}. "
                f"Etapas disponíveis: {valid}"
            )

        if event_name is not None:
            query = _norm_text(event_name)
            canonical_query = canonicalize_circuit_id(event_name=event_name, year=year)
            for _, row in schedule.iterrows():
                haystack = " ".join(
                    [
                        _norm_text(row.get("event_name", "")),
                        _norm_text(row.get("circuit_name", "")),
                        _norm_text(row.get("location", "")),
                        _norm_text(row.get("country", "")),
                        _norm_text(row.get("circuit_id", "")),
                    ]
                )
                if query in haystack or row.get("circuit_id") == canonical_query:
                    return row
            valid = ", ".join(f"R{int(r.round)} {r.event_name}" for _, r in schedule.iterrows())
            raise DataFetchError(
                f"Corrida '{event_name}' não encontrada em {year}. Etapas disponíveis: {valid}"
            )

        raise ValueError("Informe `--round` ou `--event` para identificar a corrida.")

    def check_qualifying_availability(
        self, year: int, round_number: int
    ) -> tuple[bool, pd.DataFrame, str]:
        """Verifica se há classificação disponível (Jolpica-F1 ou sessão 'Q' do FastF1)."""
        # 1. Tenta Jolpica-F1 (cached ou remoto)
        try:
            q_season = self.get_season_qualifying_results(year)
            if not q_season.empty:
                q_round = q_season[q_season["round"] == round_number].copy()
                if not q_round.empty:
                    return True, q_round, "jolpica"
        except Exception as exc:
            logger.debug("Classificação Jolpica %d R%02d indisponível: %s", year, round_number, exc)

        # 2. Fallback para sessão 'Q' direta do FastF1 (útil logo após o fim da classificação)
        self.cache.enable_fastf1_cache()
        try:
            import fastf1

            sess = fastf1.get_session(year, round_number, "Q")
            sess.load(laps=False, telemetry=False, weather=False, messages=False)
            res = getattr(sess, "results", None)
            if res is not None and not res.empty and res["Position"].notna().any():
                rows: list[dict[str, Any]] = []
                for _, r in res.iterrows():
                    abbr = str(r.get("Abbreviation", "") or "").strip().upper()
                    full_name = str(r.get("FullName", "") or abbr).strip()
                    did = canonicalize_driver_id(
                        driver_id=None if pd.isna(r.get("DriverId")) else str(r.get("DriverId")),
                        driver_code=abbr or None,
                        driver_name=full_name or None,
                    )
                    tname = str(r.get("TeamName", "") or "").strip()
                    cons_id, lineage_id = canonicalize_constructor(
                        constructor_id=None if pd.isna(r.get("TeamId")) else str(r.get("TeamId")),
                        team_name=tname or None,
                    )
                    q1 = _parse_time_to_seconds(r.get("Q1", None))
                    q2 = _parse_time_to_seconds(r.get("Q2", None))
                    q3 = _parse_time_to_seconds(r.get("Q3", None))
                    valid_q = [t for t in (q1, q2, q3) if not np.isnan(t) and t > 0]
                    rows.append(
                        {
                            "year": year,
                            "round": round_number,
                            "driver_id": did,
                            "driver_code": abbr or did[:3].upper(),
                            "driver_name": full_name,
                            "constructor_id": cons_id,
                            "constructor_lineage_id": lineage_id,
                            "team_name": tname,
                            "quali_position": _safe_float(r.get("Position", np.nan)),
                            "q1_sec": q1,
                            "q2_sec": q2,
                            "q3_sec": q3,
                            "best_quali_sec": min(valid_q) if valid_q else float("nan"),
                        }
                    )
                q_df = pd.DataFrame(rows)
                if not q_df.empty:
                    return True, q_df, "fastf1_session_Q"
        except Exception as exc:
            logger.debug("Sessão Q FastF1 %d R%02d indisponível: %s", year, round_number, exc)

        return False, pd.DataFrame(), "unavailable"

    def load_historical_window(
        self,
        start_year: int,
        end_year: int,
        *,
        target_circuits: list[tuple[str, str | None, int]] | None = None,
        enrich_sessions: bool | None = None,
        max_enriched_recent_races: int | None = None,
    ) -> HistoricalDataset:
        """Carrega janela completa de temporadas com busca estendida de circuitos e enriquecimento.

        Args:
            start_year: Primeira temporada da janela histórica.
            end_year: Última temporada da janela histórica.
            target_circuits: Lista opcional de `(circuit_id, jolpica_circuit_id, before_year)` para
                garantir ao menos `min_circuit_history_races` (padrão 3) corridas anteriores no circuito.
            enrich_sessions: Se True, enriquece corridas passadas e treinos/classificações com FastF1.
            max_enriched_recent_races: Limite opcional de corridas mais recentes a enriquecer
                (útil para manter previsões rápidas sem baixar centenas de sessões antigas).
        """
        use_enrich = self.config.enrich_sessions if enrich_sessions is None else enrich_sessions
        ds = HistoricalDataset()

        sched_frames: list[pd.DataFrame] = []
        race_frames: list[pd.DataFrame] = []
        quali_frames: list[pd.DataFrame] = []
        sprint_frames: list[pd.DataFrame] = []

        for year in range(start_year, end_year + 1):
            try:
                sched_frames.append(self.get_season_schedule(year))
            except DataFetchError as exc:
                ds.warnings.append(str(exc))
            r_df = self.get_season_race_results(year)
            if not r_df.empty:
                race_frames.append(r_df)
            q_df = self.get_season_qualifying_results(year)
            if not q_df.empty:
                quali_frames.append(q_df)
            s_df = self.get_season_sprint_results(year)
            if not s_df.empty:
                sprint_frames.append(s_df)

        ds.schedules = pd.concat(sched_frames, ignore_index=True) if sched_frames else pd.DataFrame()
        ds.race_results = pd.concat(race_frames, ignore_index=True) if race_frames else pd.DataFrame()
        ds.qualifying = pd.concat(quali_frames, ignore_index=True) if quali_frames else pd.DataFrame()
        ds.sprints = pd.concat(sprint_frames, ignore_index=True) if sprint_frames else pd.DataFrame()

        # Busca histórica estendida para circuitos com menos de 3 corridas anteriores na janela
        if target_circuits:
            extra_r: list[pd.DataFrame] = []
            extra_q: list[pd.DataFrame] = []
            for cid, j_cid, before_y in target_circuits:
                existing_editions = 0
                existing_years: set[int] = set()
                if not ds.race_results.empty:
                    sub = ds.race_results[
                        (ds.race_results["circuit_id"] == cid) & (ds.race_results["year"] < before_y)
                    ]
                    existing_editions = int(sub[["year", "round"]].drop_duplicates().shape[0])
                    existing_years = {int(y) for y in sub["year"].unique().tolist()}
                if existing_editions < self.config.min_circuit_history_races:
                    ext_r, ext_q = self.get_extended_circuit_history(
                        circuit_id=cid,
                        before_year=before_y,
                        jolpica_circuit_id=j_cid,
                        max_races=self.config.target_circuit_history_races,
                        existing_years=existing_years,
                    )
                    if not ext_r.empty:
                        extra_r.append(ext_r)
                    if not ext_q.empty:
                        extra_q.append(ext_q)
            if extra_r:
                ds.race_results = (
                    pd.concat([ds.race_results, *extra_r], ignore_index=True)
                    .drop_duplicates(subset=["year", "round", "driver_id"])
                    .sort_values(["year", "round", "finish_position"], na_position="last")
                    .reset_index(drop=True)
                )
            if extra_q:
                ds.qualifying = (
                    pd.concat([ds.qualifying, *extra_q], ignore_index=True)
                    .drop_duplicates(subset=["year", "round", "driver_id"])
                    .sort_values(["year", "round", "quali_position"], na_position="last")
                    .reset_index(drop=True)
                )

        # Enriquecimento opcional de sessões FastF1 (corridas passadas + treinos/classificações)
        if use_enrich and not ds.race_results.empty:
            unique_races = (
                ds.race_results[["year", "round"]]
                .drop_duplicates()
                .sort_values(["year", "round"])
                .to_records(index=False)
            )
            race_keys = [(int(y), int(r)) for y, r in unique_races]
            if max_enriched_recent_races is not None and len(race_keys) > max_enriched_recent_races:
                race_keys = race_keys[-max_enriched_recent_races:]

            sr_frames: list[pd.DataFrame] = []
            sw_frames: list[pd.DataFrame] = []
            for y, r in race_keys:
                sr_df, rep = self.enricher.get_race_session_summary(y, r)
                ds.availability_reports.append(rep)
                if not sr_df.empty:
                    sr_frames.append(sr_df)
                sw_df, w_reps = self.enricher.get_weekend_pre_race_summary(y, r)
                ds.availability_reports.extend(w_reps)
                if not sw_df.empty:
                    sw_frames.append(sw_df)

            if sr_frames:
                ds.session_race = pd.concat(sr_frames, ignore_index=True).drop_duplicates(
                    subset=["year", "round", "driver_id"]
                )
            if sw_frames:
                ds.session_weekend = pd.concat(sw_frames, ignore_index=True).drop_duplicates(
                    subset=["year", "round", "driver_id"]
                )

        return ds
