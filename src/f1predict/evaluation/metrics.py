"""Métricas de avaliação para previsão de ordem completa de chegada em Fórmula 1.

Métricas reportadas:
- MAE de posição (geral com todos os largantes + diagnóstico apenas para pilotos que terminaram)
- Correlação de Spearman (rho) e Tau de Kendall para qualidade da ordem completa
- NDCG@10 (valoriza mais erros no pódio e zona de pontuação)
- Taxa de acerto do vencedor (Top-1) e cobertura de pódio (Podium Recall@3 e acerto exato do trio)
- Brier Score para calibração da probabilidade estimada de pódio

Política explícita de exceções (nunca silenciosa):
- DNS/WD: excluídos da avaliação da corrida e contabilizados explicitamente em `n_dns_excluded`.
- DNF e DSQ: mantidos na classificação oficial da FIA/Jolpica na métrica principal e contabilizados
  separadamente (`n_dnf`, `n_dsq`), acompanhados de `finished_only_mae`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr


@dataclass(frozen=True)
class RaceEvaluationMetrics:
    """Métricas calculadas para uma única corrida."""

    year: int
    round_number: int
    circuit_id: str
    position_mae: float
    finished_only_mae: float
    spearman_rho: float
    kendall_tau: float
    ndcg_at_10: float
    winner_hit: float
    podium_recall_at_3: float
    podium_exact_set: float
    podium_brier: float
    n_starters: int
    n_dnf: int
    n_dsq: int
    n_dns_excluded: int


def _compute_ndcg_at_k(pred_ranks: np.ndarray, actual_ranks: np.ndarray, k: int = 10) -> float:
    """NDCG@k usando relevância decrescente baseada na classificação real (P1 maior ganho)."""
    n = len(pred_ranks)
    if n == 0:
        return float("nan")
    cutoff = min(k, n)
    order = np.argsort(pred_ranks)
    rel_ordered = np.maximum(0.0, float(cutoff + 1) - actual_ranks[order])[:cutoff]
    discounts = np.log2(np.arange(2, cutoff + 2, dtype=float))
    dcg = float(np.sum((np.power(2.0, rel_ordered / max(cutoff, 1)) - 1.0) / discounts))

    ideal_rel = np.sort(np.maximum(0.0, float(cutoff + 1) - actual_ranks))[::-1][:cutoff]
    idcg = float(np.sum((np.power(2.0, ideal_rel / max(cutoff, 1)) - 1.0) / discounts))
    if idcg <= 0:
        return float("nan")
    return dcg / idcg


def evaluate_single_race(race_df: pd.DataFrame) -> RaceEvaluationMetrics | None:
    """Avalia as previsões de uma única corrida com contabilidade explícita de DNF/DSQ/DNS."""
    if race_df.empty:
        return None

    year = int(race_df["year"].iloc[0])
    rnd = int(race_df["round"].iloc[0])
    circuit_id = str(race_df.get("circuit_id", pd.Series(["unknown"])).iloc[0])

    is_dns_col = (
        race_df["is_dns"].fillna(False).astype(bool)
        if "is_dns" in race_df.columns
        else pd.Series(False, index=race_df.index)
    )
    n_dns_excluded = int(is_dns_col.sum())

    # Exclui DNS explicitamente e reindexa a ordem prevista entre os largantes efetivos
    starters = race_df.loc[~is_dns_col].copy()
    starters["finish_position"] = pd.to_numeric(starters["finish_position"], errors="coerce")
    starters = starters[starters["finish_position"].notna()].copy()
    if len(starters) < 3:
        return None

    starters = starters.sort_values("predicted_position").reset_index(drop=True)
    pred_rank = np.arange(1, len(starters) + 1, dtype=float)
    # Reindexa a classificação real para 1..M consistente com o número de largantes avaliados
    actual_order = np.argsort(starters["finish_position"].to_numpy(dtype=float))
    actual_rank = np.empty(len(starters), dtype=float)
    actual_rank[actual_order] = np.arange(1, len(starters) + 1, dtype=float)

    is_dnf = (
        starters["is_dnf"].fillna(False).astype(bool).to_numpy()
        if "is_dnf" in starters.columns
        else np.zeros(len(starters), dtype=bool)
    )
    is_dsq = (
        starters["is_dsq"].fillna(False).astype(bool).to_numpy()
        if "is_dsq" in starters.columns
        else np.zeros(len(starters), dtype=bool)
    )

    abs_err = np.abs(pred_rank - actual_rank)
    position_mae = float(np.mean(abs_err))

    clean_mask = (~is_dnf) & (~is_dsq)
    finished_only_mae = float(np.mean(abs_err[clean_mask])) if clean_mask.any() else float("nan")

    rho, _ = spearmanr(pred_rank, actual_rank)
    tau, _ = kendalltau(pred_rank, actual_rank)
    ndcg10 = _compute_ndcg_at_k(pred_rank, actual_rank, k=10)

    pred_winner_idx = int(np.argmin(pred_rank))
    actual_winner_idx = int(np.argmin(actual_rank))
    winner_hit = 1.0 if pred_winner_idx == actual_winner_idx else 0.0

    pred_top3 = set(np.argsort(pred_rank)[:3].tolist())
    actual_top3 = set(np.argsort(actual_rank)[:3].tolist())
    podium_recall = len(pred_top3 & actual_top3) / 3.0
    podium_exact = 1.0 if pred_top3 == actual_top3 else 0.0

    podium_brier = float("nan")
    if "p_podium" in starters.columns and starters["p_podium"].notna().all():
        p_pod = pd.to_numeric(starters["p_podium"], errors="coerce").to_numpy(dtype=float)
        y_pod = (actual_rank <= 3.0).astype(float)
        podium_brier = float(np.mean((p_pod - y_pod) ** 2))

    return RaceEvaluationMetrics(
        year=year,
        round_number=rnd,
        circuit_id=circuit_id,
        position_mae=position_mae,
        finished_only_mae=finished_only_mae,
        spearman_rho=float(rho) if not np.isnan(rho) else float("nan"),
        kendall_tau=float(tau) if not np.isnan(tau) else float("nan"),
        ndcg_at_10=ndcg10,
        winner_hit=winner_hit,
        podium_recall_at_3=podium_recall,
        podium_exact_set=podium_exact,
        podium_brier=podium_brier,
        n_starters=len(starters),
        n_dnf=int(is_dnf.sum()),
        n_dsq=int(is_dsq.sum()),
        n_dns_excluded=n_dns_excluded,
    )


def aggregate_model_metrics(
    race_metrics: list[RaceEvaluationMetrics],
    *,
    model_name: str,
    display_name: str,
    is_baseline: bool,
) -> dict[str, Any]:
    """Agrega métricas por corrida em um resumo comparável entre modelos."""
    if not race_metrics:
        return {
            "model": model_name,
            "display_name": display_name,
            "is_baseline": is_baseline,
            "races": 0,
            "mae": float("nan"),
            "mae_finished_only": float("nan"),
            "spearman_rho": float("nan"),
            "kendall_tau": float("nan"),
            "ndcg_at_10": float("nan"),
            "winner_hit_rate": float("nan"),
            "podium_recall_at_3": float("nan"),
            "podium_exact_rate": float("nan"),
            "podium_brier": float("nan"),
        }

    def _mean(attr: str) -> float:
        vals = [getattr(m, attr) for m in race_metrics if not np.isnan(getattr(m, attr))]
        return float(np.mean(vals)) if vals else float("nan")

    return {
        "model": model_name,
        "display_name": display_name,
        "is_baseline": is_baseline,
        "races": len(race_metrics),
        "mae": _mean("position_mae"),
        "mae_finished_only": _mean("finished_only_mae"),
        "spearman_rho": _mean("spearman_rho"),
        "kendall_tau": _mean("kendall_tau"),
        "ndcg_at_10": _mean("ndcg_at_10"),
        "winner_hit_rate": _mean("winner_hit"),
        "podium_recall_at_3": _mean("podium_recall_at_3"),
        "podium_exact_rate": _mean("podium_exact_set"),
        "podium_brier": _mean("podium_brier"),
    }
