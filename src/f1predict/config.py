"""Configurações globais, enums de modo/era regulatória e constantes do projeto."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path


class PredictionMode(str, Enum):
    """Modos suportados para geração de previsões."""

    AUTO = "auto"
    POST_QUALIFYING = "post-qualifying"
    PRE_WEEKEND = "pre-weekend"


class FinishCategory(str, Enum):
    """Classificação padronizada do status final de um piloto na corrida."""

    FINISHED = "finished"
    LAPPED = "lapped"
    DNF_MECHANICAL = "dnf_mechanical"
    DNF_INCIDENT = "dnf_incident"
    DNF_OTHER = "dnf_other"
    DSQ = "dsq"
    DNS = "dns"
    UNKNOWN = "unknown"


class RegulationEra(str, Enum):
    """Grandes eras técnicas da Fórmula 1 moderna."""

    PRE_HYBRID = "pre_2014"
    HYBRID_2014_2016 = "2014_2016"
    AERO_2017_2021 = "2017_2021"
    GROUND_EFFECT_2022_2025 = "2022_2025"
    NEW_REGS_2026_PLUS = "2026_plus"


REGULATION_RESET_YEARS: frozenset[int] = frozenset({2014, 2017, 2022, 2026})
FASTF1_TIMING_MIN_YEAR: int = 2018
JOLPICA_PITSTOPS_MIN_YEAR: int = 2011


def get_regulation_era(year: int) -> RegulationEra:
    """Retorna a era regulatória correspondente a uma temporada."""
    if year < 2014:
        return RegulationEra.PRE_HYBRID
    if year <= 2016:
        return RegulationEra.HYBRID_2014_2016
    if year <= 2021:
        return RegulationEra.AERO_2017_2021
    if year <= 2025:
        return RegulationEra.GROUND_EFFECT_2022_2025
    return RegulationEra.NEW_REGS_2026_PLUS


def is_new_regulation_era(year: int) -> bool:
    """Indica se a temporada marca uma mudança regulatória estrutural."""
    return year in REGULATION_RESET_YEARS


def years_since_reg_change(year: int) -> int:
    """Quantidade de anos desde a última grande mudança de regulamento."""
    resets = [y for y in sorted(REGULATION_RESET_YEARS) if y <= year]
    if not resets:
        return 0
    return year - resets[-1]


@dataclass(frozen=True)
class AppConfig:
    """Configuração de caminhos, cache e parâmetros de execução."""

    base_dir: Path = field(default_factory=lambda: Path.cwd())
    cache_root: Path = field(default_factory=lambda: Path("data"))
    min_circuit_history_races: int = 3
    target_circuit_history_races: int = 4
    default_warmup_years: int = 3
    jolpica_min_delay_seconds: float = 0.35
    jolpica_max_retries: int = 3
    enrich_sessions: bool = True
    random_seed: int = 42
    monte_carlo_samples: int = 5000

    @property
    def fastf1_cache_dir(self) -> Path:
        return self.cache_root / "cache" / "fastf1"

    @property
    def processed_cache_dir(self) -> Path:
        return self.cache_root / "processed"

    @property
    def default_output_dir(self) -> Path:
        return Path("outputs")

    def ensure_directories(self) -> None:
        """Cria diretórios de cache local caso ainda não existam."""
        self.fastf1_cache_dir.mkdir(parents=True, exist_ok=True)
        self.processed_cache_dir.mkdir(parents=True, exist_ok=True)
