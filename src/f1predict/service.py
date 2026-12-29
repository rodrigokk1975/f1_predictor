"""Camada de orquestração de previsões (`predict_race`) separada da CLI."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from f1predict.config import AppConfig, PredictionMode
from f1predict.data.fetcher import DataFetchError, F1DataFetcher
from f1predict.data.grid_loader import load_custom_grid_csv
from f1predict.data.weather import (
    CsvWeatherForecastProvider,
    NullWeatherForecastProvider,
    WeatherForecastProvider,
)
from f1predict.features.guard import TemporalCutoffGuard
from f1predict.features.pipeline import build_historical_feature_dataset, build_race_features
from f1predict.logging_utils import get_logger
from f1predict.models.registry import build_model_by_name, get_default_model_name
from f1predict.ranking.postprocess import scores_to_complete_order
from f1predict.ranking.uncertainty import UncertaintyProfile, estimate_position_uncertainty

logger = get_logger(__name__)


class LineupUnavailableError(RuntimeError):
    """Lançado quando não é possível determinar o grid de pilotos/equipes com segurança."""


@dataclass
class PredictionResult:
    """Resultado estruturado de uma previsão de corrida."""

    year: int
    round_number: int
    event_name: str
    circuit_id: str
    requested_mode: PredictionMode
    effective_mode: PredictionMode
    model_name: str
    model_display_name: str
    predictions: pd.DataFrame
    data_notes: list[str] = field(default_factory=list)
    fallback_notes: list[str] = field(default_factory=list)
    cache_summary: str = ""
    weather_note: str = ""


def _calibrate_uncertainty_on_recent_history(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    model_name: str,
    mode: PredictionMode,
    random_state: int,
    max_calib_races: int = 12,
) -> UncertaintyProfile:
    """Estima resíduos fora-da-amostra nas últimas corridas do treino para calibrar Monte Carlo."""
    if train_df.empty:
        return UncertaintyProfile.default_for_mode(mode)

    work = train_df.copy()
    work["race_key"] = TemporalCutoffGuard.race_key_series(work)
    unique_keys = sorted(work["race_key"].unique().tolist())
    if len(unique_keys) < 6:
        return UncertaintyProfile.default_for_mode(mode)

    eval_keys = unique_keys[-min(max_calib_races, len(unique_keys) // 2) :]
    split_key = eval_keys[0]
    sub_train = work[work["race_key"] < split_key].copy()
    if len(sub_train) < 30:
        return UncertaintyProfile.default_for_mode(mode)

    calib_model = build_model_by_name(model_name, random_state=random_state)
    calib_model.fit(sub_train, feature_cols, target_col="finish_position")

    pred_list: list[float] = []
    actual_list: list[float] = []
    for rk in eval_keys:
        race_slice = work[work["race_key"] == rk].copy()
        if "is_dns" in race_slice.columns:
            race_slice = race_slice[~race_slice["is_dns"].fillna(False).astype(bool)]
        race_slice = race_slice[race_slice["finish_position"].notna()]
        if len(race_slice) < 3:
            continue
        sc = calib_model.predict_scores(race_slice, feature_cols)
        ord_df = scores_to_complete_order(
            race_slice,
            sc,
            lower_score_is_better=calib_model.lower_score_is_better,
            mode=mode,
        )
        pred_list.extend(ord_df["predicted_position"].astype(float).tolist())
        actual_list.extend(ord_df["finish_position"].astype(float).tolist())

    return UncertaintyProfile.from_backtest_residuals(
        np.asarray(pred_list),
        np.asarray(actual_list),
        mode=mode,
    )


def predict_race(
    *,
    year: int,
    round_number: int | None = None,
    event_name: str | None = None,
    mode: PredictionMode = PredictionMode.AUTO,
    model_name: str = "auto",
    grid_file: Path | None = None,
    weather_file: Path | None = None,
    warmup_years: int = 3,
    enrich_sessions: bool = True,
    config: AppConfig | None = None,
    fetcher: F1DataFetcher | None = None,
) -> PredictionResult:
    """Executa o fluxo completo de previsão para uma corrida escolhida."""
    cfg = config or AppConfig(enrich_sessions=enrich_sessions)
    data_fetcher = fetcher or F1DataFetcher(config=cfg)

    data_notes: list[str] = []
    fallback_notes: list[str] = []

    # 1. Resolve evento-alvo no calendário
    event_row = data_fetcher.resolve_event(year=year, round_number=round_number, event_name=event_name)
    target_round = int(event_row["round"])
    target_event_name = str(event_row["event_name"])
    target_circuit_id = str(event_row["circuit_id"])
    jolpica_cid = str(event_row.get("jolpica_circuit_id", target_circuit_id))

    # 2. Determina disponibilidade da classificação e modo efetivo
    has_quali, target_quali_df, quali_source = data_fetcher.check_qualifying_availability(
        year, target_round
    )

    if mode == PredictionMode.AUTO:
        if has_quali:
            effective_mode = PredictionMode.POST_QUALIFYING
            data_notes.append(
                f"Modo automático selecionou 'post-qualifying' (classificação obtida via {quali_source})."
            )
        else:
            effective_mode = PredictionMode.PRE_WEEKEND
            data_notes.append(
                "Classificação ainda não ocorreu ou está indisponível; modo automático "
                "selecionou 'pre-weekend'."
            )
    elif mode == PredictionMode.POST_QUALIFYING:
        effective_mode = PredictionMode.POST_QUALIFYING
        if not has_quali and grid_file is None:
            raise DataFetchError(
                f"Classificação para {year} R{target_round:02d} ({target_event_name}) ainda não "
                "está disponível. Use `--mode pre-weekend` ou `--mode auto`, ou forneça `--grid-file`."
            )
        if has_quali:
            data_notes.append(f"Classificação obtida via {quali_source}.")
    else:
        effective_mode = PredictionMode.PRE_WEEKEND
        data_notes.append("Modo 'pre-weekend' selecionado: ignorando treinos e classificação do evento.")

    # 3. Carrega histórico anterior + busca estendida de >=3 corridas no circuito-alvo
    start_hist_year = max(2014, year - warmup_years)
    hist_ds = data_fetcher.load_historical_window(
        start_year=start_hist_year,
        end_year=year,
        target_circuits=[(target_circuit_id, jolpica_cid, year)],
        enrich_sessions=False,  # Enriquecemos seletivamente abaixo para eficiência + controle temporal
    )
    fallback_notes.extend(hist_ds.warnings)

    # Corte temporal estrito no histórico carregado
    past_races = TemporalCutoffGuard.filter_strictly_before(hist_ds.race_results, year, target_round)
    past_quali = TemporalCutoffGuard.filter_strictly_before(hist_ds.qualifying, year, target_round)
    past_sprints = TemporalCutoffGuard.filter_strictly_before(hist_ds.sprints, year, target_round)

    # Enriquecimento seletivo de sessões FastF1 (ativado por padrão):
    # - Corridas passadas recentes (últimas 6) + últimas edições anteriores no circuito-alvo
    # - Em post-qualifying: treinos livres (FP1-FP3) e classificação (Q) do fim de semana alvo
    session_race_frames: list[pd.DataFrame] = []
    session_weekend_frames: list[pd.DataFrame] = []
    target_weekend_df = pd.DataFrame()

    if enrich_sessions:
        keys_to_enrich: set[tuple[int, int]] = set()
        if not past_races.empty:
            recent_past = (
                past_races[["year", "round"]]
                .drop_duplicates()
                .sort_values(["year", "round"])
                .tail(6)
            )
            for _, row in recent_past.iterrows():
                keys_to_enrich.add((int(row["year"]), int(row["round"])))

            circ_past = (
                past_races[past_races["circuit_id"] == target_circuit_id][["year", "round"]]
                .drop_duplicates()
                .sort_values(["year", "round"])
                .tail(cfg.target_circuit_history_races)
            )
            for _, row in circ_past.iterrows():
                keys_to_enrich.add((int(row["year"]), int(row["round"])))

        enriched_ok = 0
        for py, pr in sorted(keys_to_enrich):
            sr_df, rep = data_fetcher.enricher.get_race_session_summary(py, pr)
            if not sr_df.empty:
                session_race_frames.append(sr_df)
                enriched_ok += 1
            elif rep.notes:
                logger.debug("Sessão passada %d R%02d sem enriquecimento: %s", py, pr, rep.notes[0])

        if enriched_ok > 0:
            data_notes.append(
                f"Enriquecimento FastF1 aplicado a {enriched_ok} corrida(s) passada(s) "
                "(ritmo de volta, compostos, safety car e clima histórico)."
            )

        if effective_mode == PredictionMode.POST_QUALIFYING:
            target_weekend_df, w_reps = data_fetcher.enricher.get_weekend_pre_race_summary(
                year, target_round
            )
            avail_codes = [r.session_code for r in w_reps if r.available]
            if avail_codes:
                data_notes.append(
                    f"Sessões do fim de semana enriquecidas via FastF1: {', '.join(avail_codes)}."
                )
            else:
                fallback_notes.append(
                    "Dados de voltas dos treinos livres/classificação indisponíveis no FastF1 "
                    "para esta etapa; usando resultados oficiais de classificação."
                )
    else:
        data_notes.append("Enriquecimento de sessões FastF1 desativado (--no-enrich-sessions).")

    session_race_df = (
        pd.concat(session_race_frames, ignore_index=True) if session_race_frames else pd.DataFrame()
    )
    session_weekend_df = (
        pd.concat(session_weekend_frames, ignore_index=True)
        if session_weekend_frames
        else pd.DataFrame()
    )

    # 4. Resolução do lineup (pilotos e equipes participantes)
    entrants: pd.DataFrame
    if grid_file is not None:
        entrants = load_custom_grid_csv(grid_file)
        data_notes.append(f"Grid/lineup carregado de arquivo externo: {grid_file.name}.")
    elif effective_mode == PredictionMode.POST_QUALIFYING and not target_quali_df.empty:
        entrants = target_quali_df[
            [
                "driver_id",
                "driver_code",
                "driver_name",
                "constructor_id",
                "constructor_lineage_id",
                "team_name",
            ]
        ].drop_duplicates(subset=["driver_id"]).copy()
        # Se o grid oficial já estiver disponível em race_results (ex.: corrida histórica),
        # usa apenas a coluna `grid_position` (nunca o resultado final!)
        target_race_meta = hist_ds.race_results[
            (hist_ds.race_results["year"] == year) & (hist_ds.race_results["round"] == target_round)
        ]
        if not target_race_meta.empty and "grid_position" in target_race_meta.columns:
            entrants = pd.merge(
                entrants,
                target_race_meta[["driver_id", "grid_position"]].drop_duplicates("driver_id"),
                on="driver_id",
                how="left",
            )
    else:
        # Modo pre-weekend sem --grid-file: tenta inferir da última corrida concluída da mesma temporada
        same_season_past = past_races[past_races["year"] == year]
        if not same_season_past.empty:
            last_rnd = int(same_season_past["round"].max())
            entrants = (
                same_season_past[same_season_past["round"] == last_rnd][
                    [
                        "driver_id",
                        "driver_code",
                        "driver_name",
                        "constructor_id",
                        "constructor_lineage_id",
                        "team_name",
                    ]
                ]
                .drop_duplicates(subset=["driver_id"])
                .copy()
            )
            fallback_notes.append(
                f"Grid de pilotos inferido da última etapa concluída ({year} R{last_rnd:02d}). "
                "Caso haja troca de piloto/equipe, forneça `--grid-file`."
            )
        else:
            raise LineupUnavailableError(
                f"Não foi possível identificar automaticamente o grid de pilotos/equipes para "
                f"{year} R{target_round:02d} ({target_event_name}) porque ainda não há classificação "
                f"nem etapa anterior concluída em {year}. "
                "Forneça um arquivo CSV com `--grid-file` (veja exemplo em examples/sample_grid_2026.csv)."
            )

    # Em pre-weekend, remove explicitamente qualquer grid_position do lineup para evitar vazamento
    if effective_mode == PredictionMode.PRE_WEEKEND and "grid_position" in entrants.columns:
        entrants = entrants.drop(columns=["grid_position"])

    # 5. Previsão meteorológica externa opcional (separada da FastF1; nunca fabricada)
    weather_provider: WeatherForecastProvider = (
        CsvWeatherForecastProvider(weather_file)
        if weather_file is not None
        else NullWeatherForecastProvider()
    )
    forecast = weather_provider.get_race_forecast(year, target_round)
    if forecast is not None:
        weather_note = (
            f"Previsão externa opcional ({forecast.source}): "
            f"chuva={forecast.rain_probability}, temp_ar={forecast.expected_air_temp_c}°C."
        )
    else:
        weather_note = (
            "Sem previsão meteorológica futura integrada (política anti-vazamento: "
            "clima observado da corrida nunca é usado)."
        )

    # 6. Monta dataset de treino estritamente anterior e features da corrida-alvo
    train_built = build_historical_feature_dataset(
        race_results_all=past_races,
        mode=effective_mode,
        qualifying_all=past_quali,
        sprints_all=past_sprints,
        session_race_all=session_race_df,
        session_weekend_all=session_weekend_df,
        max_circuit_editions=cfg.target_circuit_history_races,
    )
    TemporalCutoffGuard.assert_strictly_before(train_built.dataframe, year, target_round, "train_df")

    target_built = build_race_features(
        target_year=year,
        target_round=target_round,
        circuit_id=target_circuit_id,
        entrants=entrants,
        mode=effective_mode,
        race_results_all=past_races,
        qualifying_all=past_quali,
        sprints_all=hist_ds.sprints,
        session_race_all=session_race_df,
        session_weekend_all=session_weekend_df,
        target_qualifying_override=target_quali_df if effective_mode == PredictionMode.POST_QUALIFYING else None,
        target_weekend_override=target_weekend_df if effective_mode == PredictionMode.POST_QUALIFYING else None,
        max_circuit_editions=cfg.target_circuit_history_races,
    )
    fallback_notes.extend(target_built.fallback_notes)

    # 7. Treina modelo, gera ordem completa 1..N e estima incerteza/pódio
    chosen_model_name = (
        get_default_model_name(effective_mode) if model_name == "auto" else model_name
    )
    model = build_model_by_name(chosen_model_name, random_state=cfg.random_seed)
    model.fit(train_built.dataframe, target_built.feature_columns, target_col="finish_position")
    scores = model.predict_scores(target_built.dataframe, target_built.feature_columns)

    ordered = scores_to_complete_order(
        target_built.dataframe,
        scores,
        lower_score_is_better=model.lower_score_is_better,
        mode=effective_mode,
    )

    profile = _calibrate_uncertainty_on_recent_history(
        train_df=train_built.dataframe,
        feature_cols=target_built.feature_columns,
        model_name=chosen_model_name,
        mode=effective_mode,
        random_state=cfg.random_seed,
    )
    ordered = estimate_position_uncertainty(
        ordered,
        mode=effective_mode,
        lower_score_is_better=model.lower_score_is_better,
        profile=profile,
        n_simulations=cfg.monte_carlo_samples,
        seed=cfg.random_seed,
    )

    return PredictionResult(
        year=year,
        round_number=target_round,
        event_name=target_event_name,
        circuit_id=target_circuit_id,
        requested_mode=mode,
        effective_mode=effective_mode,
        model_name=model.name,
        model_display_name=model.display_name,
        predictions=ordered,
        data_notes=data_notes,
        fallback_notes=fallback_notes,
        cache_summary=data_fetcher.cache.stats.summary(),
        weather_note=weather_note,
    )
