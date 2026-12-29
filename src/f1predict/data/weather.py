"""Integração externa opcional para previsão meteorológica futura.

Política estrita do projeto:
- Nunca usar o clima observado durante uma corrida para prever essa mesma corrida.
- Nunca inventar previsões meteorológicas futuras.
- Previsões futuras são uma integração externa opcional, desabilitada por padrão.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import pandas as pd


@dataclass(frozen=True)
class WeatherForecast:
    """Previsão meteorológica externa opcional para o dia da corrida."""

    rain_probability: float | None = None
    expected_air_temp_c: float | None = None
    expected_track_temp_c: float | None = None
    source: str = "none"


class WeatherForecastProvider(Protocol):
    """Protocolo para provedores externos opcionais de previsão meteorológica."""

    def get_race_forecast(self, year: int, round_number: int) -> WeatherForecast | None:
        """Retorna previsão meteorológica futura ou None se indisponível."""
        ...


class NullWeatherForecastProvider:
    """Provedor padrão: não fabrica dados meteorológicos futuros."""

    def get_race_forecast(self, year: int, round_number: int) -> WeatherForecast | None:
        return None


class CsvWeatherForecastProvider:
    """Provedor opcional baseado em CSV fornecido explicitamente pelo usuário."""

    def __init__(self, csv_path: Path) -> None:
        self.csv_path = csv_path
        self._df = pd.read_csv(csv_path)

    def get_race_forecast(self, year: int, round_number: int) -> WeatherForecast | None:
        required = {"year", "round"}
        if not required.issubset(self._df.columns):
            raise ValueError("CSV de previsão meteorológica deve conter colunas 'year' e 'round'.")
        matches = self._df[(self._df["year"] == year) & (self._df["round"] == round_number)]
        if matches.empty:
            return None
        row = matches.iloc[0]
        return WeatherForecast(
            rain_probability=float(row["rain_probability"])
            if "rain_probability" in row and pd.notna(row["rain_probability"])
            else None,
            expected_air_temp_c=float(row["expected_air_temp_c"])
            if "expected_air_temp_c" in row and pd.notna(row["expected_air_temp_c"])
            else None,
            expected_track_temp_c=float(row["expected_track_temp_c"])
            if "expected_track_temp_c" in row and pd.notna(row["expected_track_temp_c"])
            else None,
            source=f"external_csv:{self.csv_path.name}",
        )
