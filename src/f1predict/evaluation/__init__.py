"""Avaliação temporal (walk-forward backtesting) e métricas de ordenação para Fórmula 1."""

from f1predict.evaluation.backtest import (
    BacktestResult,
    format_backtest_markdown_report,
    run_temporal_backtest,
)
from f1predict.evaluation.metrics import (
    RaceEvaluationMetrics,
    aggregate_model_metrics,
    evaluate_single_race,
)

__all__ = [
    "BacktestResult",
    "RaceEvaluationMetrics",
    "aggregate_model_metrics",
    "evaluate_single_race",
    "format_backtest_markdown_report",
    "run_temporal_backtest",
]
