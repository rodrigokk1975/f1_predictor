"""Testes offline de normalização de entidades, cache local, clima e carregamento de grid."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from f1predict.config import AppConfig, FinishCategory, RegulationEra, get_regulation_era
from f1predict.data.cache import LocalDataCache
from f1predict.data.entities import (
    canonicalize_circuit_id,
    canonicalize_constructor,
    canonicalize_driver_id,
    classify_finish_status,
)
from f1predict.data.grid_loader import GridFileError, load_custom_grid_csv
from f1predict.data.weather import CsvWeatherForecastProvider, NullWeatherForecastProvider


def test_canonical_circuits_never_collide() -> None:
    """Circuitos distintos no mesmo país ou com nomes parecidos mantêm IDs distintos."""
    assert canonicalize_circuit_id(event_name="Italian Grand Prix", location="Monza") == "monza"
    assert (
        canonicalize_circuit_id(event_name="Emilia Romagna Grand Prix", location="Imola") == "imola"
    )
    assert canonicalize_circuit_id(location="Austin") == "americas"
    assert canonicalize_circuit_id(location="Miami") == "miami"
    assert canonicalize_circuit_id(location="Las Vegas") == "vegas"
    # Sakhir GP 2020 (traçado externo) deve ser distinto do GP do Bahrein convencional
    assert (
        canonicalize_circuit_id(circuit_id="bahrain", event_name="Sakhir Grand Prix", year=2020)
        == "bahrain_outer"
    )
    assert (
        canonicalize_circuit_id(circuit_id="bahrain", event_name="Bahrain Grand Prix", year=2020)
        == "bahrain"
    )
    assert canonicalize_circuit_id(event_name="São Paulo Grand Prix") == "interlagos"


def test_constructor_lineage_tracks_rebrands() -> None:
    """Rebrands mantêm constructor_id próprio mas compartilham constructor_lineage_id."""
    c1, lin1 = canonicalize_constructor(team_name="Force India")
    c2, lin2 = canonicalize_constructor(team_name="Racing Point")
    c3, lin3 = canonicalize_constructor(team_name="Aston Martin Aramco")
    assert c1 != c3
    assert lin1 == lin2 == lin3 == "silverstone_factory"

    c_at, lin_at = canonicalize_constructor(team_name="AlphaTauri")
    c_rb, lin_rb = canonicalize_constructor(team_name="RB F1 Team")
    assert c_at == "alphatauri"
    assert c_rb == "rb"
    assert lin_at == lin_rb == "faenza"


def test_driver_id_and_status_classification() -> None:
    assert canonicalize_driver_id(driver_code="VER") == "max_verstappen"
    assert canonicalize_driver_id(driver_name="Lewis Hamilton") == "hamilton"
    assert classify_finish_status("Finished") == FinishCategory.FINISHED
    assert classify_finish_status("+1 Lap") == FinishCategory.LAPPED
    assert classify_finish_status("Engine") == FinishCategory.DNF_MECHANICAL
    assert classify_finish_status("Collision") == FinishCategory.DNF_INCIDENT
    assert classify_finish_status("Disqualified") == FinishCategory.DSQ
    assert classify_finish_status("Did Not Start") == FinishCategory.DNS


def test_regulation_eras() -> None:
    assert get_regulation_era(2021) == RegulationEra.AERO_2017_2021
    assert get_regulation_era(2022) == RegulationEra.GROUND_EFFECT_2022_2025
    assert get_regulation_era(2026) == RegulationEra.NEW_REGS_2026_PLUS


def test_local_cache_hit_and_miss(tmp_app_config: AppConfig) -> None:
    cache = LocalDataCache(tmp_app_config)
    assert cache.load_dataframe("schedules", "2024") is None
    assert cache.stats.misses == 1
    assert cache.stats.hits == 0

    df = pd.DataFrame({"year": [2024], "round": [1], "circuit_id": ["bahrain"]})
    cache.save_dataframe("schedules", "2024", df)
    loaded = cache.load_dataframe("schedules", "2024")
    assert loaded is not None
    assert len(loaded) == 1
    assert cache.stats.hits == 1
    assert cache.stats.writes == 1


def test_custom_grid_loader_valid_and_errors(tmp_path: Path) -> None:
    valid_csv = tmp_path / "grid.csv"
    valid_csv.write_text(
        "driver_code,driver_name,team_name,grid_position\n"
        "VER,Max Verstappen,Oracle Red Bull Racing,1\n"
        "LEC,Charles Leclerc,Scuderia Ferrari,\n",
        encoding="utf-8",
    )
    df = load_custom_grid_csv(valid_csv)
    assert list(df["driver_id"]) == ["max_verstappen", "leclerc"]
    assert list(df["constructor_id"]) == ["red_bull", "ferrari"]
    assert df.loc[0, "grid_position"] == 1.0
    assert pd.isna(df.loc[1, "grid_position"])

    dup_csv = tmp_path / "dup.csv"
    dup_csv.write_text(
        "driver_id,team_name\nmax_verstappen,Red Bull\nmax_verstappen,Red Bull\n",
        encoding="utf-8",
    )
    with pytest.raises(GridFileError, match="duplicado"):
        load_custom_grid_csv(dup_csv)

    with pytest.raises(GridFileError, match="não encontrado"):
        load_custom_grid_csv(tmp_path / "nao_existe.csv")


def test_weather_providers(tmp_path: Path) -> None:
    null_provider = NullWeatherForecastProvider()
    assert null_provider.get_race_forecast(2026, 1) is None

    wcsv = tmp_path / "forecast.csv"
    wcsv.write_text("year,round,rain_probability,expected_air_temp_c\n2026,10,0.4,24.5\n", encoding="utf-8")
    csv_provider = CsvWeatherForecastProvider(wcsv)
    fc = csv_provider.get_race_forecast(2026, 10)
    assert fc is not None
    assert fc.rain_probability == pytest.approx(0.4)
    assert fc.expected_air_temp_c == pytest.approx(24.5)
    assert csv_provider.get_race_forecast(2026, 11) is None


class _FakeMultiResponse:
    def __init__(self, pages: list[tuple[pd.DataFrame, list[pd.DataFrame]]], idx: int = 0) -> None:
        self._pages = pages
        self._idx = idx
        self.description, self.content = pages[idx]
        self.is_complete = idx >= len(pages) - 1

    def get_next_result_page(self) -> _FakeMultiResponse:
        return _FakeMultiResponse(self._pages, self._idx + 1)


class _FakeErgast:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def get_seasons(self, circuit: str | None = None, limit: int = 100) -> pd.DataFrame:
        self.calls.append(f"seasons:{circuit}")
        if circuit == "shanghai":
            return pd.DataFrame({"season": [2017, 2018, 2019, 2024]})
        return pd.DataFrame({"season": [2024]})

    def get_race_schedule(
        self, season: int | None = None, circuit: str | None = None, limit: int = 100
    ) -> pd.DataFrame:
        self.calls.append(f"schedule:{season}:{circuit}")
        return pd.DataFrame(
            [
                {
                    "season": season or 2024,
                    "round": 1,
                    "raceName": "São Paulo Grand Prix",
                    "circuitId": "interlagos",
                    "circuitName": "Autodromo Jose Carlos Pace",
                    "country": "Brazil",
                    "locality": "Sao Paulo",
                    "raceDate": "2024-11-03",
                }
            ]
        )

    def get_race_results(
        self,
        season: int | None = None,
        round: int | None = None,
        circuit: str | None = None,
        limit: int = 100,
    ) -> _FakeMultiResponse:
        self.calls.append(f"results:{season}:{round}:{circuit}")
        desc1 = pd.DataFrame(
            [
                {
                    "season": season or 2024,
                    "round": round or 1,
                    "raceName": "Chinese GP",
                    "circuitId": circuit or "shanghai",
                    "raceDate": f"{season or 2024}-04-14",
                }
            ]
        )
        content1 = [
            pd.DataFrame(
                [
                    {
                        "driverId": "hamilton",
                        "driverCode": "HAM",
                        "givenName": "Lewis",
                        "familyName": "Hamilton",
                        "constructorId": "mercedes",
                        "constructorName": "Mercedes",
                        "grid": 1,
                        "position": 1,
                        "positionText": "1",
                        "points": 25,
                        "laps": 56,
                        "status": "Finished",
                    }
                ]
            )
        ]
        # Simula 2 páginas quando chamado para temporada inteira (round e circuit ausentes)
        if round is None and circuit is None:
            desc2 = pd.DataFrame(
                [
                    {
                        "season": season or 2024,
                        "round": 2,
                        "raceName": "Italian GP",
                        "circuitId": "monza",
                        "raceDate": f"{season or 2024}-09-01",
                    }
                ]
            )
            content2 = [
                pd.DataFrame(
                    [
                        {
                            "driverId": "leclerc",
                            "driverCode": "LEC",
                            "givenName": "Charles",
                            "familyName": "Leclerc",
                            "constructorId": "ferrari",
                            "constructorName": "Ferrari",
                            "grid": 1,
                            "position": 1,
                            "positionText": "1",
                            "points": 25,
                            "laps": 53,
                            "status": "Finished",
                        }
                    ]
                )
            ]
            return _FakeMultiResponse([(desc1, content1), (desc2, content2)])
        return _FakeMultiResponse([(desc1, content1)])

    def get_qualifying_results(
        self,
        season: int | None = None,
        round: int | None = None,
        circuit: str | None = None,
        limit: int = 100,
    ) -> _FakeMultiResponse:
        self.calls.append(f"quali:{season}:{round}:{circuit}")
        desc = pd.DataFrame([{"season": season or 2024, "round": round or 1}])
        content = [
            pd.DataFrame(
                [
                    {
                        "driverId": "hamilton",
                        "driverCode": "HAM",
                        "givenName": "Lewis",
                        "familyName": "Hamilton",
                        "constructorId": "mercedes",
                        "constructorName": "Mercedes",
                        "position": 1,
                        "Q1": "1:33.500",
                        "Q2": "1:32.800",
                        "Q3": "1:32.100",
                    }
                ]
            )
        ]
        return _FakeMultiResponse([(desc, content)])


def test_fetcher_pagination_cache_and_extended_circuit_history(tmp_app_config: AppConfig) -> None:
    """Valida paginação Jolpica, cache-hit na 2ª leitura e busca estendida de >=3 corridas no circuito."""
    from f1predict.data.fetcher import F1DataFetcher

    fake_ergast = _FakeErgast()
    fetcher = F1DataFetcher(config=tmp_app_config, ergast_client=fake_ergast)

    # Paginação coleta ambas as páginas
    res1 = fetcher.get_season_race_results(2024)
    assert len(res1) == 2
    assert set(res1["circuit_id"]) == {"shanghai", "monza"}

    # 2ª chamada vem do cache (nenhuma nova chamada remota)
    calls_before = len(fake_ergast.calls)
    res2 = fetcher.get_season_race_results(2024)
    assert len(res2) == 2
    assert len(fake_ergast.calls) == calls_before
    assert fetcher.cache.stats.hits >= 1

    # Busca estendida para Xangai anterior a 2024 deve trazer 2017, 2018 e 2019 (estritamente < 2024)
    ext_r, ext_q = fetcher.get_extended_circuit_history("shanghai", before_year=2024, max_races=4)
    assert sorted(ext_r["year"].unique().tolist()) == [2017, 2018, 2019]
    assert not ext_q.empty
    assert (ext_r["year"] < 2024).all()

    # Resolução de evento por nome (com acento) e por número da etapa
    ev_by_name = fetcher.resolve_event(2024, event_name="Interlagos")
    assert ev_by_name["circuit_id"] == "interlagos"
    ev_by_round = fetcher.resolve_event(2024, round_number=1)
    assert ev_by_round["circuit_id"] == "interlagos"

