"""Fábrica e registro de modelos candidatos por modo de previsão."""

from __future__ import annotations

from f1predict.config import PredictionMode
from f1predict.models.base import RacePredictor
from f1predict.models.baselines import PreWeekendFormCircuitBaseline, QualifyingGridBaseline
from f1predict.models.ml_models import (
    LightGBMRaceRanker,
    LightGBMRaceRegressor,
    RidgeRaceRegressor,
)


def get_default_model_name(mode: PredictionMode) -> str:
    """Retorna o modelo padrão recomendado para cada modo (selecionado por evidência do backtest)."""
    if mode == PredictionMode.POST_QUALIFYING:
        return "ridge"
    return "ridge"


def build_model_by_name(name: str, random_state: int = 42) -> RacePredictor:
    """Instancia um modelo pelo nome canônico."""
    key = name.strip().lower()
    if key == "grid_baseline":
        return QualifyingGridBaseline()
    if key == "form_circuit_baseline":
        return PreWeekendFormCircuitBaseline()
    if key == "ridge":
        return RidgeRaceRegressor()
    if key == "lgbm_regressor":
        return LightGBMRaceRegressor(random_state=random_state)
    if key == "lgbm_ranker":
        return LightGBMRaceRanker(random_state=random_state)
    raise ValueError(
        f"Modelo desconhecido: '{name}'. Opções válidas: "
        "grid_baseline, form_circuit_baseline, ridge, lgbm_regressor, lgbm_ranker."
    )


def get_candidate_models_for_mode(
    mode: PredictionMode,
    random_state: int = 42,
) -> list[RacePredictor]:
    """Retorna baseline apropriado + modelos de ML comparados no backtest para o modo."""
    if mode == PredictionMode.POST_QUALIFYING:
        return [
            QualifyingGridBaseline(),
            RidgeRaceRegressor(),
            LightGBMRaceRegressor(random_state=random_state),
            LightGBMRaceRanker(random_state=random_state),
        ]
    if mode == PredictionMode.PRE_WEEKEND:
        return [
            PreWeekendFormCircuitBaseline(),
            RidgeRaceRegressor(),
            LightGBMRaceRegressor(random_state=random_state),
            LightGBMRaceRanker(random_state=random_state),
        ]
    raise ValueError(f"Modo concreto esperado, recebido: {mode}")
