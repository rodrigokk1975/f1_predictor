"""Conversão de escores contínuos em uma ordem de chegada completa e sem posições duplicadas."""

from __future__ import annotations

import numpy as np
import pandas as pd

from f1predict.config import PredictionMode


def scores_to_complete_order(
    race_df: pd.DataFrame,
    scores: np.ndarray,
    *,
    lower_score_is_better: bool = True,
    mode: PredictionMode = PredictionMode.POST_QUALIFYING,
) -> pd.DataFrame:
    """Converte escores individuais em permutação determinística `1..N` sem duplicatas.

    Critérios determinísticos de desempate em caso de escore idêntico:
    1. Escore previsto pelo modelo (menor melhor para regressores; maior melhor para rankers)
    2. `grid_position` (em `post-qualifying`) ou `driver_effective_form_pct` (em `pre-weekend`)
    3. `team_effective_form_pct`
    4. `driver_id` em ordem alfabética (garante 100% de determinismo)
    """
    if len(race_df) != len(scores):
        raise ValueError(
            f"Tamanho incompatível entre race_df ({len(race_df)}) e scores ({len(scores)})."
        )
    if race_df.empty:
        out = race_df.copy()
        out["model_score"] = pd.Series(dtype=float)
        out["predicted_position"] = pd.Series(dtype=int)
        return out

    df = race_df.copy().reset_index(drop=True)
    raw_scores = np.asarray(scores, dtype=float)
    df["model_score"] = raw_scores

    # Chave primária sempre crescente (menor = melhor posição)
    primary = np.where(np.isnan(raw_scores), np.inf, raw_scores if lower_score_is_better else -raw_scores)

    if mode == PredictionMode.POST_QUALIFYING and "grid_position" in df.columns:
        tie1 = pd.to_numeric(df["grid_position"], errors="coerce").fillna(999.0).to_numpy(dtype=float)
    elif "driver_effective_form_pct" in df.columns:
        tie1 = pd.to_numeric(df["driver_effective_form_pct"], errors="coerce").fillna(999.0).to_numpy(dtype=float)
    else:
        tie1 = np.full(len(df), 999.0, dtype=float)

    if "team_effective_form_pct" in df.columns:
        tie2 = pd.to_numeric(df["team_effective_form_pct"], errors="coerce").fillna(999.0).to_numpy(dtype=float)
    else:
        tie2 = np.full(len(df), 999.0, dtype=float)

    driver_ids = df["driver_id"].astype(str).tolist()
    order_indices = sorted(
        range(len(df)),
        key=lambda i: (float(primary[i]), float(tie1[i]), float(tie2[i]), driver_ids[i]),
    )

    ordered = df.iloc[order_indices].copy().reset_index(drop=True)
    ordered["predicted_position"] = np.arange(1, len(ordered) + 1, dtype=int)

    # Invariante explícita: ordem completa 1..N sem duplicatas nem lacunas
    expected = list(range(1, len(ordered) + 1))
    actual = ordered["predicted_position"].tolist()
    if actual != expected:  # pragma: no cover - guarda defensiva
        raise RuntimeError(f"Ordem prevista inválida: {actual} != {expected}")

    return ordered
