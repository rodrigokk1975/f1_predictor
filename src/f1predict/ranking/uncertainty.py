"""Estimativa empírica de incerteza e probabilidades de pódio/vitória via Monte Carlo.

Metodologia:
- Utiliza resíduos empíricos fora-da-amostra (posição real - posição prevista) coletados no
  backtest cronológico, ou desvios-padrão calibrados por modo quando o histórico de resíduos
  não for fornecido.
- Projeta os escores contínuos do modelo em uma escala latente de posição preservando as
  diferenças relativas entre pilotos, aplica perturbações estocásticas em `N` simulações com
  semente determinística (e pequeno risco de abandono calibrado quando disponível), e ranqueia
  os pilotos em cada simulação.
- Limitações explícitas: assume independência condicional dos ruídos fora da competição por
  posições e não prevê incidentes raros (bandeiras vermelhas súbitas, falhas mecânicas inéditas
  ou viradas climáticas inesperadas).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from f1predict.config import PredictionMode


@dataclass(frozen=True)
class UncertaintyProfile:
    """Perfil de erro empírico usado para calibrar simulações Monte Carlo."""

    sigma_top: float
    sigma_mid: float
    sigma_back: float
    source: str
    empirical_residuals: np.ndarray | None = None

    @classmethod
    def default_for_mode(cls, mode: PredictionMode) -> UncertaintyProfile:
        """Retorna perfil conservador padrão quando não há resíduos de backtest disponíveis."""
        if mode == PredictionMode.POST_QUALIFYING:
            return cls(
                sigma_top=2.2,
                sigma_mid=3.1,
                sigma_back=3.4,
                source="prior_empirico_post_qualifying",
            )
        return cls(
            sigma_top=2.9,
            sigma_mid=3.8,
            sigma_back=4.0,
            source="prior_empirico_pre_weekend",
        )

    @classmethod
    def from_backtest_residuals(
        cls,
        predicted_positions: np.ndarray,
        actual_positions: np.ndarray,
        mode: PredictionMode,
    ) -> UncertaintyProfile:
        """Calibra desvios empíricos por faixa de posição (Top 5, Meio 6-12, Fundo 13+)."""
        pred = np.asarray(predicted_positions, dtype=float)
        actual = np.asarray(actual_positions, dtype=float)
        valid = ~np.isnan(pred) & ~np.isnan(actual)
        if valid.sum() < 20:
            return cls.default_for_mode(mode)

        pred = pred[valid]
        resid = actual[valid] - pred
        global_std = float(np.clip(np.std(resid), 1.0, 6.5))

        def _band_std(mask: np.ndarray) -> float:
            if mask.sum() >= 10:
                return float(np.clip(np.std(resid[mask]), 1.0, 6.5))
            return global_std

        return cls(
            sigma_top=_band_std(pred <= 5),
            sigma_mid=_band_std((pred > 5) & (pred <= 12)),
            sigma_back=_band_std(pred > 12),
            source=f"residuos_backtest_n={int(valid.sum())}",
            empirical_residuals=resid,
        )


def _scores_to_latent_positions(
    ordered_df: pd.DataFrame,
    lower_score_is_better: bool,
) -> np.ndarray:
    """Converte escores em posições latentes contínuas no intervalo `[1, N]` preservando espaçamento."""
    n = len(ordered_df)
    if n <= 1:
        return np.ones(n, dtype=float)

    raw = pd.to_numeric(ordered_df["model_score"], errors="coerce").to_numpy(dtype=float)
    oriented = raw if lower_score_is_better else -raw
    finite = oriented[np.isfinite(oriented)]
    if len(finite) < 2 or float(np.ptp(finite)) < 1e-9:
        return np.arange(1, n + 1, dtype=float)

    lo, hi = float(np.min(finite)), float(np.max(finite))
    scaled = 1.0 + (oriented - lo) / (hi - lo) * (n - 1.0)
    # Mistura 75% do espaçamento contínuo com 25% do rank discreto para estabilidade contra outliers
    rank_pos = ordered_df["predicted_position"].to_numpy(dtype=float)
    latent = 0.75 * np.where(np.isfinite(scaled), scaled, rank_pos) + 0.25 * rank_pos
    return latent


def estimate_position_uncertainty(
    ordered_df: pd.DataFrame,
    *,
    mode: PredictionMode,
    lower_score_is_better: bool = True,
    profile: UncertaintyProfile | None = None,
    n_simulations: int = 5000,
    seed: int = 42,
) -> pd.DataFrame:
    """Adiciona `p_win`, `p_podium`, `p_points`, `pos_p10`, `pos_p90` e `expected_position`.

    Garante coerência probabilística por corrida:
    - `0.0 <= p <= 1.0` para todas as probabilidades;
    - `sum(p_win) == 1.0` e `sum(p_podium) == min(3, N)`.
    """
    df = ordered_df.copy()
    n = len(df)
    if n == 0:
        return df

    prof = profile or UncertaintyProfile.default_for_mode(mode)
    rng = np.random.default_rng(seed)

    latent = _scores_to_latent_positions(df, lower_score_is_better=lower_score_is_better)
    pred_pos = df["predicted_position"].to_numpy(dtype=float)

    sigmas = np.where(
        pred_pos <= 5,
        prof.sigma_top,
        np.where(pred_pos <= 12, prof.sigma_mid, prof.sigma_back),
    )

    # Ruído base calibrado: bootstrap dos resíduos empíricos reescalados por faixa ou Normal
    if prof.empirical_residuals is not None and len(prof.empirical_residuals) >= 20:
        global_std = max(float(np.std(prof.empirical_residuals)), 1e-6)
        sampled = rng.choice(prof.empirical_residuals, size=(n_simulations, n), replace=True)
        noise = sampled * (sigmas / global_std)[None, :]
    else:
        noise = rng.normal(loc=0.0, scale=sigmas[None, :], size=(n_simulations, n))

    # Pequeno ajuste de cauda para probabilidade histórica de abandono (limitado a [0, 0.25])
    if "driver_recent5_dnf_rate" in df.columns:
        dnf_driver = pd.to_numeric(df["driver_recent5_dnf_rate"], errors="coerce").to_numpy(dtype=float)
    else:
        dnf_driver = np.full(n, np.nan)
    if "circuit_hist_dnf_rate" in df.columns:
        dnf_circ = pd.to_numeric(df["circuit_hist_dnf_rate"], errors="coerce").to_numpy(dtype=float)
    else:
        dnf_circ = np.full(n, np.nan)

    dnf_prob = np.where(
        np.isfinite(dnf_driver) & np.isfinite(dnf_circ),
        0.5 * dnf_driver + 0.5 * dnf_circ,
        np.where(np.isfinite(dnf_driver), dnf_driver, np.where(np.isfinite(dnf_circ), dnf_circ, 0.08)),
    )
    dnf_prob = np.clip(dnf_prob, 0.02, 0.25)

    sim_scores = latent[None, :] + noise
    dnf_events = rng.random(size=(n_simulations, n)) < dnf_prob[None, :]
    # Em caso de abandono simulado, o piloto cai para o fundo da classificação daquele sorteio
    sim_scores = np.where(dnf_events, n + 10.0 + rng.random(size=(n_simulations, n)), sim_scores)

    # Converte cada simulação em ranking completo 1..N (argsort duas vezes)
    order = np.argsort(sim_scores, axis=1)
    ranks = np.empty_like(order)
    rows_idx = np.arange(n_simulations)[:, None]
    ranks[rows_idx, order] = np.arange(1, n + 1)[None, :]

    df["p_win"] = (ranks == 1).mean(axis=0)
    df["p_podium"] = (ranks <= min(3, n)).mean(axis=0)
    df["p_points"] = (ranks <= min(10, n)).mean(axis=0)
    df["expected_position"] = ranks.mean(axis=0)
    df["pos_p10"] = np.percentile(ranks, 10, axis=0).round().astype(int)
    df["pos_p90"] = np.percentile(ranks, 90, axis=0).round().astype(int)
    df["uncertainty_source"] = prof.source
    return df
