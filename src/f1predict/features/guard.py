"""Controles explícitos contra vazamento temporal (data leakage) entre corridas e modos."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from f1predict.config import PredictionMode


class DataLeakageError(RuntimeError):
    """Exceção lançada quando é detectado uso indevido de dados futuros ou da sessão-alvo."""


# Colunas que pertencem ao desfecho da própria corrida-alvo e JAMAIS podem entrar como features
FORBIDDEN_TARGET_COLUMNS: frozenset[str] = frozenset(
    {
        "finish_position",
        "classified_position",
        "points",
        "laps_completed",
        "status",
        "finish_category",
        "is_dnf",
        "is_dsq",
        "is_dns",
        "race_median_lap_rel",
        "race_lap_consistency_cv",
        "race_stint_count",
        "race_compounds_used",
        "race_pit_stops_fastf1",
        "race_speed_trap_rel",
        "race_had_rain",
        "race_avg_track_temp",
        "race_sc_vsc_ratio",
        "race_red_flag_count",
        "pit_stop_count",
        "avg_pit_duration_sec",
    }
)

# Atributos permitidos EXCLUSIVAMENTE no modo `post-qualifying` (proibidos em `pre-weekend`)
POST_QUALIFYING_ONLY_FEATURES: frozenset[str] = frozenset(
    {
        "grid_position",
        "grid_pct",
        "quali_position",
        "quali_pct",
        "grid_penalty_delta",
        "quali_gap_to_pole_pct",
        "quali_gap_to_teammate_pct",
        "quali_vs_season_avg_delta",
        "reached_q2",
        "reached_q3",
        "sprint_position",
        "sprint_pct",
        "fp_best_lap_rel",
        "fp_long_run_pace_rel",
        "fp_lap_consistency_cv",
        "fp_total_laps",
        "fp_sessions_count",
        "quali_sector_gap_pct",
        "quali_speed_trap_rel",
        "quali_track_temp",
        "quali_had_rain",
    }
)


class TemporalCutoffGuard:
    """Validador rigoroso de corte temporal `(year, round) < (target_year, target_round)`."""

    @staticmethod
    def race_key_series(df: pd.DataFrame) -> pd.Series:
        """Converte `(year, round)` em chave inteira estritamente monotônica `year * 100 + round`."""
        return df["year"].astype(int) * 100 + df["round"].astype(int)

    @staticmethod
    def make_key(year: int, round_number: int) -> int:
        return int(year) * 100 + int(round_number)

    @classmethod
    def filter_strictly_before(
        cls,
        df: pd.DataFrame,
        target_year: int,
        target_round: int,
    ) -> pd.DataFrame:
        """Filtra um DataFrame mantendo apenas registros estritamente anteriores à corrida-alvo."""
        if df.empty:
            return df.copy()
        cutoff = cls.make_key(target_year, target_round)
        mask = cls.race_key_series(df) < cutoff
        return df.loc[mask].copy()

    @classmethod
    def assert_strictly_before(
        cls,
        df: pd.DataFrame,
        target_year: int,
        target_round: int,
        label: str = "history",
    ) -> None:
        """Garante que nenhuma linha de `df` pertence à corrida-alvo ou a corridas futuras."""
        if df.empty:
            return
        if "year" not in df.columns or "round" not in df.columns:
            raise DataLeakageError(
                f"Tabela '{label}' não possui colunas ('year', 'round') para verificação temporal."
            )
        cutoff = cls.make_key(target_year, target_round)
        keys = cls.race_key_series(df)
        leaked = df.loc[keys >= cutoff]
        if not leaked.empty:
            max_y = int(leaked["year"].max())
            max_r = int(leaked.loc[leaked["year"] == max_y, "round"].max())
            raise DataLeakageError(
                f"Vazamento temporal detectado em '{label}': contém dados de ({max_y}, R{max_r:02d}) "
                f"para previsão da corrida ({target_year}, R{target_round:02d})."
            )

    @classmethod
    def assert_feature_matrix_safe(
        cls,
        feature_df: pd.DataFrame,
        feature_cols: Iterable[str],
        mode: PredictionMode,
    ) -> None:
        """Verifica que a matriz de atributos não contém colunas proibidas ou vazamento de modo."""
        cols_set = set(feature_cols)
        forbidden_present = cols_set & FORBIDDEN_TARGET_COLUMNS
        if forbidden_present:
            raise DataLeakageError(
                f"Colunas de desfecho da corrida encontradas na matriz de features: "
                f"{sorted(forbidden_present)}"
            )

        if mode == PredictionMode.PRE_WEEKEND:
            quali_leaks = cols_set & POST_QUALIFYING_ONLY_FEATURES
            if quali_leaks:
                raise DataLeakageError(
                    f"Vazamento de modo: features pós-classificação presentes no modo pre-weekend: "
                    f"{sorted(quali_leaks)}"
                )
            # Verifica também se colunas pós-classificação não foram injetadas com valores não nulos
            for col in POST_QUALIFYING_ONLY_FEATURES:
                if col in feature_df.columns and feature_df[col].notna().any():
                    raise DataLeakageError(
                        f"Vazamento de modo: coluna '{col}' contém valores não nulos em pre-weekend."
                    )

    @classmethod
    def assert_train_test_split_temporal(
        cls,
        train_df: pd.DataFrame,
        test_year: int,
        test_round: int,
    ) -> None:
        """Garante que o conjunto de treino de um fold contém apenas corridas anteriores ao teste."""
        cls.assert_strictly_before(train_df, test_year, test_round, label="train_fold")
