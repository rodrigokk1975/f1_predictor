"""Testes offline da camada de serviço (`predict_race`) e CLI (`predict`, `version`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from typer.testing import CliRunner

from f1predict.cli import app
from f1predict.config import AppConfig, PredictionMode
from f1predict.data.fetcher import HistoricalDataset
from f1predict.data.session_enricher import DataAvailabilityReport
from f1predict.service import LineupUnavailableError, predict_race

runner = CliRunner()


class _FakeEnricher:
    def __init__(self, ds: dict[str, pd.DataFrame]) -> None:
        self._ds = ds

    def get_race_session_summary(
        self, year: int, round_number: int
    ) -> tuple[pd.DataFrame, DataAvailabilityReport]:
        sub = self._ds["session_race"]
        out = sub[(sub["year"] == year) & (sub["round"] == round_number)].copy()
        return out, DataAvailabilityReport(year, round_number, "R", available=not out.empty, source="cache")

    def get_weekend_pre_race_summary(
        self, year: int, round_number: int
    ) -> tuple[pd.DataFrame, list[DataAvailabilityReport]]:
        sub = self._ds["session_weekend"]
        out = sub[(sub["year"] == year) & (sub["round"] == round_number)].copy()
        return out, [DataAvailabilityReport(year, round_number, "FP/Q", available=not out.empty, source="cache")]


class _FakeStats:
    def summary(self) -> str:
        return "cache hits=5, downloads/misses=0, gravacoes=0, falhas=0"


class _FakeCache:
    stats = _FakeStats()


class _FakeFetcher:
    def __init__(self, ds: dict[str, pd.DataFrame], *, quali_available: bool = True) -> None:
        self._ds = ds
        self._quali_available = quali_available
        self.enricher = _FakeEnricher(ds)
        self.cache = _FakeCache()

    def resolve_event(
        self, year: int, round_number: int | None = None, event_name: str | None = None
    ) -> pd.Series:
        sched = self._ds["schedules"]
        if year == 2025:
            return pd.Series(
                {
                    "year": 2025,
                    "round": round_number or 1,
                    "event_name": "Australian Grand Prix",
                    "circuit_id": "albert_park",
                    "jolpica_circuit_id": "albert_park",
                }
            )
        if round_number is not None:
            return sched[(sched["year"] == year) & (sched["round"] == round_number)].iloc[0]
        assert event_name is not None
        return sched[
            (sched["year"] == year)
            & (sched["event_name"].str.contains(event_name, case=False, na=False))
        ].iloc[0]

    def check_qualifying_availability(
        self, year: int, round_number: int
    ) -> tuple[bool, pd.DataFrame, str]:
        if not self._quali_available:
            return False, pd.DataFrame(), "unavailable"
        q = self._ds["qualifying"]
        sub = q[(q["year"] == year) & (q["round"] == round_number)].copy()
        if sub.empty:
            return False, pd.DataFrame(), "unavailable"
        # Anexa metadados de piloto/equipe para simular resposta normalizada
        r = self._ds["race_results"]
        meta = r[(r["year"] == year) & (r["round"] == round_number)][
            ["driver_id", "driver_name", "constructor_lineage_id", "team_name"]
        ].drop_duplicates("driver_id")
        sub = pd.merge(sub, meta, on="driver_id", how="left")
        return True, sub, "jolpica"

    def load_historical_window(
        self,
        start_year: int,
        end_year: int,
        *,
        target_circuits: list[Any] | None = None,
        enrich_sessions: bool | None = None,
        max_enriched_recent_races: int | None = None,
    ) -> HistoricalDataset:
        return HistoricalDataset(
            schedules=self._ds["schedules"].copy(),
            race_results=self._ds["race_results"].copy(),
            qualifying=self._ds["qualifying"].copy(),
            pit_stops=self._ds["pit_stops"].copy(),
        )


def test_predict_race_auto_mode_switches_cleanly(
    synthetic_dataset: dict[str, pd.DataFrame],
    tmp_app_config: AppConfig,
) -> None:
    """Modo auto usa post-qualifying quando há classificação e pre-weekend quando não há."""
    # Com classificação disponível -> post-qualifying
    res_q = predict_race(
        year=2024,
        round_number=5,
        mode=PredictionMode.AUTO,
        config=tmp_app_config,
        fetcher=_FakeFetcher(synthetic_dataset, quali_available=True),  # type: ignore[arg-type]
    )
    assert res_q.effective_mode == PredictionMode.POST_QUALIFYING
    assert res_q.predictions["predicted_position"].tolist() == list(range(1, len(res_q.predictions) + 1))

    # Sem classificação disponível -> pre-weekend (inferindo lineup da etapa anterior)
    res_pre = predict_race(
        year=2024,
        round_number=5,
        mode=PredictionMode.AUTO,
        config=tmp_app_config,
        fetcher=_FakeFetcher(synthetic_dataset, quali_available=False),  # type: ignore[arg-type]
    )
    assert res_pre.effective_mode == PredictionMode.PRE_WEEKEND
    assert res_pre.predictions["predicted_position"].tolist() == list(range(1, len(res_pre.predictions) + 1))
    assert any("inferido" in n.lower() for n in res_pre.fallback_notes)


def test_predict_future_season_requires_grid_file_and_succeeds_with_csv(
    synthetic_dataset: dict[str, pd.DataFrame],
    tmp_app_config: AppConfig,
    tmp_path: Path,
) -> None:
    """Etapa 1 de temporada futura sem dados exige --grid-file com mensagem clara, e funciona com CSV."""
    fake_fetcher = _FakeFetcher(synthetic_dataset, quali_available=False)

    with pytest.raises(LineupUnavailableError, match="--grid-file"):
        predict_race(
            year=2025,
            round_number=1,
            mode=PredictionMode.PRE_WEEKEND,
            config=tmp_app_config,
            fetcher=fake_fetcher,  # type: ignore[arg-type]
        )

    grid_csv = tmp_path / "grid_2025.csv"
    grid_csv.write_text(
        "driver_id,driver_code,driver_name,team_name\n"
        "max_verstappen,VER,Max Verstappen,Red Bull\n"
        "leclerc,LEC,Charles Leclerc,Ferrari\n"
        "norris,NOR,Lando Norris,McLaren\n"
        "hamilton,HAM,Lewis Hamilton,Ferrari\n",
        encoding="utf-8",
    )
    res = predict_race(
        year=2025,
        round_number=1,
        mode=PredictionMode.PRE_WEEKEND,
        grid_file=grid_csv,
        config=tmp_app_config,
        fetcher=fake_fetcher,  # type: ignore[arg-type]
    )
    assert len(res.predictions) == 4
    assert res.predictions["predicted_position"].tolist() == [1, 2, 3, 4]


def test_cli_version_and_predict_csv_export(
    synthetic_dataset: dict[str, pd.DataFrame],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Testa CLI `version` e `predict --output` usando CliRunner sem rede."""
    v_res = runner.invoke(app, ["version"])
    assert v_res.exit_code == 0
    assert "f1predict" in v_res.stdout

    # Valida erro amigável quando nem --round nem --event são fornecidos
    bad_res = runner.invoke(app, ["predict", "--year", "2024"])
    assert bad_res.exit_code == 2

    # Injeta fetcher offline via monkeypatch em f1predict.service.F1DataFetcher
    monkeypatch.setattr(
        "f1predict.service.F1DataFetcher",
        lambda config=None: _FakeFetcher(synthetic_dataset, quali_available=True),
    )
    out_csv = tmp_path / "pred_interlagos.csv"
    cli_res = runner.invoke(
        app,
        [
            "predict",
            "--year",
            "2024",
            "--event",
            "Sao Paulo",
            "--mode",
            "auto",
            "--output",
            str(out_csv),
        ],
    )
    assert cli_res.exit_code == 0, cli_res.stdout
    assert out_csv.exists()
    exported = pd.read_csv(out_csv)
    assert exported["predicted_position"].tolist() == list(range(1, len(exported) + 1))
    assert "p_podium" in exported.columns
