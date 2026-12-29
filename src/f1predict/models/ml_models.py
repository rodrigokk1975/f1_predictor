"""Modelos de machine learning adequados à estrutura e volume de dados da Fórmula 1.

Inclui:
- `RidgeRaceRegressor`: referência linear regularizada com imputação mediana + indicador de ausência
  ajustados estritamente no conjunto de treino.
- `LightGBMRaceRegressor`: gradient boosting com perda Huber (robusta a outliers de DNF) e suporte
  nativo a valores ausentes (`NaN`).
- `LightGBMRaceRanker`: Learning-to-Rank (`lambdarank`) agrupado por corrida para otimizar
  diretamente a ordenação relativa dentro de cada Grande Prêmio.
"""

from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from f1predict.models.base import RacePredictor


def _prepare_training_frame(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Filtra linhas válidas de treino (remove DNS / target NaN) e calcula percentil de chegada."""
    work = train_df.copy()
    if "is_dns" in work.columns:
        work = work[~work["is_dns"].fillna(False).astype(bool)]
    work = work[work[target_col].notna()].copy()
    if work.empty:
        return work, np.array([], dtype=float)

    race_sizes = work.groupby(["year", "round"])["driver_id"].transform("count").clip(lower=2)
    y_pct = (work[target_col].astype(float) - 1.0) / (race_sizes.astype(float) - 1.0)
    return work, y_pct.to_numpy(dtype=float)


def _extract_numeric_matrix(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Extrai matriz estritamente numérica preservando NaN nativamente (nunca preenche com 0)."""
    out = pd.DataFrame(index=df.index)
    for col in feature_cols:
        if col in df.columns:
            out[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            out[col] = np.nan
    return out


class RidgeRaceRegressor(RacePredictor):
    """Regressão linear L2 (Ridge) sobre percentil de posição com pipeline anti-vazamento."""

    name = "ridge"
    display_name = "Ridge Regressor"
    is_baseline = False
    lower_score_is_better = True

    def __init__(self, alpha: float = 25.0) -> None:
        self.alpha = alpha
        self._pipeline: Pipeline | None = None
        self._active_cols: list[str] = []

    def fit(
        self,
        train_df: pd.DataFrame,
        feature_cols: list[str],
        target_col: str = "finish_position",
    ) -> RidgeRaceRegressor:
        work, y_pct = _prepare_training_frame(train_df, feature_cols, target_col)
        if len(work) < 10:
            self._pipeline = None
            return self

        x_df = _extract_numeric_matrix(work, feature_cols)
        # Mantém apenas colunas com pelo menos 1 valor observado no fold de treino
        self._active_cols = [c for c in feature_cols if x_df[c].notna().any()]
        if not self._active_cols:
            self._pipeline = None
            return self

        self._pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=self.alpha)),
            ]
        )
        self._pipeline.fit(x_df[self._active_cols], y_pct)
        return self

    def predict_scores(self, df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
        if self._pipeline is None or not self._active_cols:
            return np.full(len(df), 0.5, dtype=float)
        x_df = _extract_numeric_matrix(df, self._active_cols)
        preds = self._pipeline.predict(x_df)
        return np.nan_to_num(preds, nan=0.5)


class LightGBMRaceRegressor(RacePredictor):
    """LightGBM Regressor com perda Huber (robusta a DNFs) e tratamento nativo de NaN."""

    name = "lgbm_regressor"
    display_name = "LightGBM Regressor (Huber)"
    is_baseline = False
    lower_score_is_better = True

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self._model: lgb.LGBMRegressor | None = None
        self._feature_cols: list[str] = []

    def fit(
        self,
        train_df: pd.DataFrame,
        feature_cols: list[str],
        target_col: str = "finish_position",
    ) -> LightGBMRaceRegressor:
        work, y_pct = _prepare_training_frame(train_df, feature_cols, target_col)
        if len(work) < 20:
            self._model = None
            return self

        self._feature_cols = list(feature_cols)
        x_df = _extract_numeric_matrix(work, self._feature_cols)
        min_child = max(5, min(20, len(work) // 15))

        self._model = lgb.LGBMRegressor(
            objective="huber",
            n_estimators=160,
            learning_rate=0.04,
            num_leaves=15,
            max_depth=4,
            min_child_samples=min_child,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=2.0,
            random_state=self.random_state,
            n_jobs=1,
            verbose=-1,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._model.fit(x_df, y_pct)
        return self

    def predict_scores(self, df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
        if self._model is None:
            return np.full(len(df), 0.5, dtype=float)
        x_df = _extract_numeric_matrix(df, self._feature_cols)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            preds = self._model.predict(x_df)
        return np.nan_to_num(preds, nan=0.5)


class LightGBMRaceRanker(RacePredictor):
    """LightGBM LambdaRank agrupado por corrida para otimizar diretamente o ranking do GP."""

    name = "lgbm_ranker"
    display_name = "LightGBM Ranker (LambdaRank)"
    is_baseline = False
    lower_score_is_better = False  # Maior escore de relevância = melhor posição prevista

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self._model: lgb.LGBMRanker | None = None
        self._feature_cols: list[str] = []

    def fit(
        self,
        train_df: pd.DataFrame,
        feature_cols: list[str],
        target_col: str = "finish_position",
    ) -> LightGBMRaceRanker:
        work = train_df.copy()
        if "is_dns" in work.columns:
            work = work[~work["is_dns"].fillna(False).astype(bool)]
        work = work[work[target_col].notna()].copy()
        if len(work) < 20:
            self._model = None
            return self

        work = work.sort_values(["year", "round", target_col]).reset_index(drop=True)
        group_sizes = work.groupby(["year", "round"], sort=False).size().to_numpy(dtype=int)
        if len(group_sizes) < 2:
            self._model = None
            return self

        # Rótulo de relevância inteiro por corrida: P1 recebe maior relevância (até 25)
        max_pos_in_race = work.groupby(["year", "round"], sort=False)[target_col].transform("max")
        rel = (max_pos_in_race - work[target_col].astype(float)).round().astype(int).clip(0, 25)

        self._feature_cols = list(feature_cols)
        x_df = _extract_numeric_matrix(work, self._feature_cols)
        min_child = max(5, min(20, len(work) // 15))
        label_gain = [float(i) for i in range(26)]

        self._model = lgb.LGBMRanker(
            objective="lambdarank",
            metric="ndcg",
            label_gain=label_gain,
            n_estimators=150,
            learning_rate=0.04,
            num_leaves=15,
            max_depth=4,
            min_child_samples=min_child,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=2.0,
            random_state=self.random_state,
            n_jobs=1,
            verbose=-1,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._model.fit(x_df, rel.to_numpy(dtype=int), group=group_sizes)
        return self

    def predict_scores(self, df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
        if self._model is None:
            return np.zeros(len(df), dtype=float)
        x_df = _extract_numeric_matrix(df, self._feature_cols)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            preds = self._model.predict(x_df)
        return np.nan_to_num(preds, nan=0.0)
