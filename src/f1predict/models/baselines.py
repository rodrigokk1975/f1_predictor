"""Modelos de referência (baselines) simples e explicáveis para cada modo."""

from __future__ import annotations

import numpy as np
import pandas as pd

from f1predict.models.base import RacePredictor


class QualifyingGridBaseline(RacePredictor):
    """Baseline pós-classificação: prevê a chegada na ordem do grid de largada.

    Cadeia explícita de fallback quando `grid_position` está ausente para algum piloto:
    1. `quali_position`
    2. `driver_effective_form_pct` reescalado para 1..N
    3. `team_effective_form_pct` reescalado para 1..N
    4. Posição neutra conservadora (`0.70 * N`, fundo do pelotão intermediário)
    """

    name = "grid_baseline"
    display_name = "Baseline (Grid/Classificação)"
    is_baseline = True
    lower_score_is_better = True

    def fit(
        self,
        train_df: pd.DataFrame,
        feature_cols: list[str],
        target_col: str = "finish_position",
    ) -> QualifyingGridBaseline:
        return self

    def predict_scores(self, df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
        n = max(len(df), 2)
        scores = np.empty(len(df), dtype=float)
        for i, (_, row) in enumerate(df.iterrows()):
            grid = row.get("grid_position", np.nan)
            quali = row.get("quali_position", np.nan)
            d_form = row.get("driver_effective_form_pct", np.nan)
            t_form = row.get("team_effective_form_pct", np.nan)

            if pd.notna(grid):
                # Pequeno fator de desempate por quali_position se dois pilotos tiverem mesmo grid
                q_tie = float(quali) * 1e-3 if pd.notna(quali) else 0.0
                scores[i] = float(grid) + q_tie
            elif pd.notna(quali):
                scores[i] = float(quali) + 0.05
            elif pd.notna(d_form):
                scores[i] = 1.0 + float(d_form) * (n - 1)
            elif pd.notna(t_form):
                scores[i] = 1.0 + float(t_form) * (n - 1)
            else:
                scores[i] = 1.0 + 0.70 * (n - 1)
        return scores


class PreWeekendFormCircuitBaseline(RacePredictor):
    """Baseline pré-fim de semana: combina forma recente (70%) + histórico no circuito (30%).

    Regras de fallback sem zerar dados ausentes:
    - Forma combina piloto (55%) e equipe (45%); para estreantes sem histórico individual,
      usa 100% da força da equipe.
    - Histórico no circuito combina piloto (60%) e linhagem da equipe (40%) nas últimas <=4 edições;
      se o circuito for novo ou o piloto/equipe não tiver histórico lá, o peso é redistribuído
      automaticamente para o componente de forma.
    """

    name = "form_circuit_baseline"
    display_name = "Baseline (Forma + Circuito)"
    is_baseline = True
    lower_score_is_better = True

    def __init__(self, form_weight: float = 0.70, circuit_weight: float = 0.30) -> None:
        self.form_weight = form_weight
        self.circuit_weight = circuit_weight

    def fit(
        self,
        train_df: pd.DataFrame,
        feature_cols: list[str],
        target_col: str = "finish_position",
    ) -> PreWeekendFormCircuitBaseline:
        return self

    def predict_scores(self, df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
        scores = np.empty(len(df), dtype=float)
        for i, (_, row) in enumerate(df.iterrows()):
            d_form = row.get("driver_effective_form_pct", np.nan)
            t_form = row.get("team_effective_form_pct", np.nan)
            d_circ = row.get("driver_circuit_avg_finish_pct", np.nan)
            t_circ = row.get("team_lineage_circuit_avg_finish_pct", np.nan)
            d_circ_starts = row.get("driver_circuit_starts", 0.0)

            # Componente de forma recente (piloto + equipe)
            if pd.notna(d_form) and pd.notna(t_form):
                form_score = 0.55 * float(d_form) + 0.45 * float(t_form)
            elif pd.notna(d_form):
                form_score = float(d_form)
            elif pd.notna(t_form):
                form_score = float(t_form)
            else:
                form_score = np.nan

            # Componente de histórico no circuito (piloto + linhagem da equipe)
            if pd.notna(d_circ) and pd.notna(t_circ):
                circ_score = 0.60 * float(d_circ) + 0.40 * float(t_circ)
            elif pd.notna(d_circ):
                circ_score = float(d_circ)
            elif pd.notna(t_circ):
                circ_score = float(t_circ)
            else:
                circ_score = np.nan

            # Combina com ponderação adaptativa conforme disponibilidade no circuito
            if pd.notna(form_score) and pd.notna(circ_score):
                avail_factor = min(1.0, max(0.35, float(d_circ_starts or 0.0) / 2.0))
                w_c = self.circuit_weight * avail_factor
                w_f = 1.0 - w_c
                scores[i] = w_f * form_score + w_c * circ_score
            elif pd.notna(form_score):
                scores[i] = form_score
            elif pd.notna(circ_score):
                scores[i] = circ_score
            else:
                # Prior neutro conservador apenas quando não há absolutamente nenhum histórico
                scores[i] = 0.65
        return scores
