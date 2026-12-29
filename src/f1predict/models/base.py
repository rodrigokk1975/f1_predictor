"""Interface comum para modelos de previsão de ordem de chegada."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class RacePredictor(ABC):
    """Contrato base para baselines e modelos supervisionados."""

    name: str = "base"
    display_name: str = "Base Predictor"
    is_baseline: bool = False
    lower_score_is_better: bool = True

    @abstractmethod
    def fit(
        self,
        train_df: pd.DataFrame,
        feature_cols: list[str],
        target_col: str = "finish_position",
    ) -> RacePredictor:
        """Ajusta o modelo utilizando exclusivamente dados de treino anteriores à corrida-alvo."""

    @abstractmethod
    def predict_scores(self, df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
        """Retorna um escore contínuo por piloto (sem valores NaN)."""
