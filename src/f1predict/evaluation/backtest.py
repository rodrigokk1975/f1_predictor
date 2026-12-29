"""Validação temporal cronológica (walk-forward backtest) por corrida ou por temporada."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from f1predict.config import PredictionMode
from f1predict.evaluation.metrics import (
    RaceEvaluationMetrics,
    aggregate_model_metrics,
    evaluate_single_race,
)
from f1predict.features.guard import TemporalCutoffGuard
from f1predict.features.pipeline import build_historical_feature_dataset
from f1predict.logging_utils import get_logger
from f1predict.models.registry import get_candidate_models_for_mode
from f1predict.ranking.postprocess import scores_to_complete_order
from f1predict.ranking.uncertainty import UncertaintyProfile, estimate_position_uncertainty

logger = get_logger(__name__)


@dataclass
class BacktestResult:
    """Resultado consolidado de um backtest temporal em um modo de previsão."""

    mode: PredictionMode
    start_year: int
    end_year: int
    retrain_frequency: str
    summary_table: pd.DataFrame
    race_level_metrics: pd.DataFrame
    predictions: pd.DataFrame
    accounting: dict[str, int] = field(default_factory=dict)
    uncertainty_profiles: dict[str, UncertaintyProfile] = field(default_factory=dict)


def run_temporal_backtest(
    *,
    race_results_all: pd.DataFrame,
    start_year: int,
    end_year: int,
    mode: PredictionMode,
    qualifying_all: pd.DataFrame | None = None,
    sprints_all: pd.DataFrame | None = None,
    pit_stops_all: pd.DataFrame | None = None,
    session_race_all: pd.DataFrame | None = None,
    session_weekend_all: pd.DataFrame | None = None,
    retrain_frequency: Literal["race", "season"] = "race",
    train_min_year: int | None = None,
    monte_carlo_samples: int = 1500,
    random_state: int = 42,
) -> BacktestResult:
    """Executa backtest walk-forward estritamente cronológico comparando baseline e modelos de ML.

    Regras anti-vazamento:
    - Os atributos de cada corrida `(y, r)` são construídos somente com corridas `< (y, r)`.
    - Em cada fold de teste `(y, r)`, o treino contém apenas corridas estritamente anteriores
      (verificado por `TemporalCutoffGuard.assert_train_test_split_temporal`).
    - Os perfis de incerteza Monte Carlo usados para estimar `p_podium` durante o backtest são
      calibrados apenas com resíduos de corridas anteriores já avaliadas.
    """
    if mode == PredictionMode.AUTO:
        raise ValueError("Informe modo concreto ('post-qualifying' ou 'pre-weekend') para backtest.")

    # Limita a geração de linhas de features à janela relevante de treino/teste,
    # mantendo todo o histórico mais antigo em `race_results_all` para consulta de circuitos!
    feat_min_year = train_min_year if train_min_year is not None else max(2014, start_year - 3)
    logger.info(
        "[BACKTEST %s] Construindo matriz temporal de atributos (%d–%d)...",
        mode.value,
        feat_min_year,
        end_year,
    )
    built = build_historical_feature_dataset(
        race_results_all=race_results_all,
        mode=mode,
        qualifying_all=qualifying_all,
        sprints_all=sprints_all,
        pit_stops_all=pit_stops_all,
        session_race_all=session_race_all,
        session_weekend_all=session_weekend_all,
        min_year=feat_min_year,
        max_year=end_year,
    )
    full_df = built.dataframe
    feature_cols = built.feature_columns
    logger.info(
        "[BACKTEST %s] Matriz pronta: %d linhas, %d atributos. Avaliando modelos...",
        mode.value,
        len(full_df),
        len(feature_cols),
    )

    if full_df.empty:
        return BacktestResult(
            mode=mode,
            start_year=start_year,
            end_year=end_year,
            retrain_frequency=retrain_frequency,
            summary_table=pd.DataFrame(),
            race_level_metrics=pd.DataFrame(),
            predictions=pd.DataFrame(),
        )

    full_df["race_key"] = TemporalCutoffGuard.race_key_series(full_df)
    test_races = (
        full_df[(full_df["year"] >= start_year) & (full_df["year"] <= end_year)][["year", "round"]]
        .drop_duplicates()
        .sort_values(["year", "round"])
        .to_records(index=False)
    )

    models = get_candidate_models_for_mode(mode, random_state=random_state)
    summary_rows: list[dict[str, object]] = []
    all_race_metric_rows: list[dict[str, object]] = []
    all_pred_frames: list[pd.DataFrame] = []
    profiles: dict[str, UncertaintyProfile] = {}

    accounting_captured = False
    accounting = {
        "total_races_evaluated": 0,
        "total_starters": 0,
        "total_dnf": 0,
        "total_dsq": 0,
        "total_dns_excluded": 0,
    }

    for model in models:
        logger.info("[BACKTEST %s] Executando walk-forward para modelo: %s", mode.value, model.name)
        race_metrics: list[RaceEvaluationMetrics] = []
        past_pred_pos: list[float] = []
        past_actual_pos: list[float] = []
        last_trained_season: int | None = None

        for y_raw, r_raw in test_races:
            y, rnd = int(y_raw), int(r_raw)
            cutoff = TemporalCutoffGuard.make_key(y, rnd)
            train_df = full_df[full_df["race_key"] < cutoff].copy()
            test_df = full_df[(full_df["year"] == y) & (full_df["round"] == rnd)].copy()

            if test_df.empty:
                continue

            # Guarda anti-leakage explícita no split de treino/teste
            TemporalCutoffGuard.assert_train_test_split_temporal(train_df, y, rnd)

            if not model.is_baseline:
                if len(train_df) < 20:
                    continue
                should_train = retrain_frequency == "race" or last_trained_season != y
                if should_train:
                    model.fit(train_df, feature_cols, target_col="finish_position")
                    last_trained_season = y
            else:
                model.fit(train_df, feature_cols, target_col="finish_position")

            scores = model.predict_scores(test_df, feature_cols)
            ordered = scores_to_complete_order(
                test_df,
                scores,
                lower_score_is_better=model.lower_score_is_better,
                mode=mode,
            )

            # Calibra incerteza SOMENTE com resíduos acumulados de corridas anteriores
            if len(past_pred_pos) >= 40:
                prof = UncertaintyProfile.from_backtest_residuals(
                    np.asarray(past_pred_pos),
                    np.asarray(past_actual_pos),
                    mode=mode,
                )
            else:
                prof = UncertaintyProfile.default_for_mode(mode)

            ordered = estimate_position_uncertainty(
                ordered,
                mode=mode,
                lower_score_is_better=model.lower_score_is_better,
                profile=prof,
                n_simulations=monte_carlo_samples,
                seed=random_state + cutoff,
            )
            ordered["model"] = model.name
            ordered["mode"] = mode.value

            metrics = evaluate_single_race(ordered)
            if metrics is not None:
                race_metrics.append(metrics)
                all_race_metric_rows.append(
                    {
                        "mode": mode.value,
                        "model": model.name,
                        "year": metrics.year,
                        "round": metrics.round_number,
                        "circuit_id": metrics.circuit_id,
                        "mae": metrics.position_mae,
                        "mae_finished_only": metrics.finished_only_mae,
                        "spearman_rho": metrics.spearman_rho,
                        "kendall_tau": metrics.kendall_tau,
                        "ndcg_at_10": metrics.ndcg_at_10,
                        "winner_hit": metrics.winner_hit,
                        "podium_recall_at_3": metrics.podium_recall_at_3,
                        "podium_exact_set": metrics.podium_exact_set,
                        "podium_brier": metrics.podium_brier,
                        "n_starters": metrics.n_starters,
                        "n_dnf": metrics.n_dnf,
                        "n_dsq": metrics.n_dsq,
                        "n_dns_excluded": metrics.n_dns_excluded,
                    }
                )
                valid_res = ordered[
                    (~ordered["is_dns"].fillna(False).astype(bool))
                    & ordered["finish_position"].notna()
                ]
                past_pred_pos.extend(valid_res["predicted_position"].astype(float).tolist())
                past_actual_pos.extend(valid_res["finish_position"].astype(float).tolist())

            keep_cols = [
                c
                for c in (
                    "mode",
                    "model",
                    "year",
                    "round",
                    "circuit_id",
                    "driver_id",
                    "driver_code",
                    "driver_name",
                    "team_name",
                    "grid_position",
                    "predicted_position",
                    "finish_position",
                    "p_win",
                    "p_podium",
                    "pos_p10",
                    "pos_p90",
                    "status",
                    "is_dnf",
                    "is_dsq",
                    "is_dns",
                )
                if c in ordered.columns
            ]
            all_pred_frames.append(ordered[keep_cols])

        if not accounting_captured and race_metrics:
            accounting = {
                "total_races_evaluated": len(race_metrics),
                "total_starters": sum(m.n_starters for m in race_metrics),
                "total_dnf": sum(m.n_dnf for m in race_metrics),
                "total_dsq": sum(m.n_dsq for m in race_metrics),
                "total_dns_excluded": sum(m.n_dns_excluded for m in race_metrics),
            }
            accounting_captured = True

        profiles[model.name] = UncertaintyProfile.from_backtest_residuals(
            np.asarray(past_pred_pos),
            np.asarray(past_actual_pos),
            mode=mode,
        )
        summary_rows.append(
            aggregate_model_metrics(
                race_metrics,
                model_name=model.name,
                display_name=model.display_name,
                is_baseline=model.is_baseline,
            )
        )

    summary_df = pd.DataFrame(summary_rows)
    if not summary_df.empty and summary_df["is_baseline"].any():
        baseline_mae = float(summary_df.loc[summary_df["is_baseline"], "mae"].iloc[0])
        summary_df["mae_delta_vs_baseline"] = summary_df["mae"] - baseline_mae
    else:
        summary_df["mae_delta_vs_baseline"] = np.nan

    return BacktestResult(
        mode=mode,
        start_year=start_year,
        end_year=end_year,
        retrain_frequency=retrain_frequency,
        summary_table=summary_df,
        race_level_metrics=pd.DataFrame(all_race_metric_rows),
        predictions=pd.concat(all_pred_frames, ignore_index=True)
        if all_pred_frames
        else pd.DataFrame(),
        accounting=accounting,
        uncertainty_profiles=profiles,
    )


def format_backtest_markdown_report(results: list[BacktestResult]) -> str:
    """Gera relatório Markdown em português pronto para documentação e portfólio."""
    lines: list[str] = [
        "# Relatório de Backtest Temporal — `f1predict`",
        "",
        "Avaliação estritamente cronológica (*walk-forward*): cada corrida histórica é prevista "
        "treinando os modelos apenas com corridas anteriores, sem vazamento temporal.",
        "",
    ]

    for res in results:
        mode_label = (
            "Pós-classificação (`post-qualifying`)"
            if res.mode == PredictionMode.POST_QUALIFYING
            else "Pré-fim de semana (`pre-weekend`)"
        )
        lines.append(f"## Modo: {mode_label} ({res.start_year}–{res.end_year})")
        lines.append("")
        acc = res.accounting
        if acc:
            lines.append(
                f"- **Corridas avaliadas:** {acc.get('total_races_evaluated', 0)} | "
                f"**Largantes avaliados:** {acc.get('total_starters', 0)}"
            )
            lines.append(
                f"- **Contabilidade de exceções (não excluídas silenciosamente):** "
                f"{acc.get('total_dnf', 0)} DNF (mantidos na classificação oficial FIA), "
                f"{acc.get('total_dsq', 0)} DSQ (mantidos na classificação oficial), "
                f"{acc.get('total_dns_excluded', 0)} DNS/WD (excluídos explicitamente por não largarem)."
            )
            lines.append("")

        if res.summary_table.empty:
            lines.append("_Sem corridas suficientes para avaliação neste intervalo._")
            lines.append("")
            continue

        lines.append(
            "| Modelo | Corridas | MAE Pos. | Δ vs Baseline | MAE (Concluíram) | "
            "Spearman ρ | Kendall τ | NDCG@10 | Vencedor | Pódio@3 | Brier Pódio |"
        )
        lines.append(
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        )
        for _, row in res.summary_table.iterrows():
            delta = row["mae_delta_vs_baseline"]
            delta_str = "—" if bool(row["is_baseline"]) or pd.isna(delta) else f"{delta:+.3f}"
            lines.append(
                f"| {row['display_name']} | {int(row['races'])} | "
                f"{row['mae']:.3f} | {delta_str} | {row['mae_finished_only']:.3f} | "
                f"{row['spearman_rho']:.3f} | {row['kendall_tau']:.3f} | "
                f"{row['ndcg_at_10']:.3f} | {row['winner_hit_rate'] * 100:.1f}% | "
                f"{row['podium_recall_at_3'] * 100:.1f}% | {row['podium_brier']:.4f} |"
            )
        lines.append("")

    lines.extend(
        [
            "### Justificativa das métricas de ordenação",
            "- **MAE de posição**: erro médio absoluto em posições (fácil interpretação esportiva).",
            "- **Spearman ρ e Kendall τ**: avaliam a qualidade da ordem completa do grid; "
            "Spearman penaliza mais inversões grandes, enquanto Kendall mede diretamente a fração "
            "de pares de pilotos ordenados corretamente.",
            "- **NDCG@10**: dá peso maior ao pódio e à zona de pontuação (Top 10).",
            "- **Brier Score (Pódio)**: mede a calibração das probabilidades estimadas de pódio.",
            "",
        ]
    )
    return "\n".join(lines)
