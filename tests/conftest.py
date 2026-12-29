"""Fixtures sintéticas multi-temporada para testes 100% offline."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from f1predict.config import AppConfig, FinishCategory, get_regulation_era
from f1predict.data.entities import canonicalize_constructor, get_circuit_track_type


def build_synthetic_f1_dataset(seed: int = 42) -> dict[str, pd.DataFrame]:
    """Gera um conjunto realista e determinístico de 4 temporadas (2021-2024) para testes offline.

    Inclui:
    - Circuitos distintos no mesmo país (monza vs imola; americas vs miami)
    - Mudança regulatória em 2022
    - Rebranding de equipe (alphatauri -> rb em 2024)
    - Piloto estreante entrando em 2023 (`piastri`)
    - Penalidades de grid, DNFs mecânicos/incidentes, 1 DSQ e 1 DNS
    - Classificação (Q1/Q2/Q3), pit stops e resumos de sessão (treinos/corrida passada)
    """
    rng = np.random.default_rng(seed)

    circuits = [
        ("monza", "Autodromo Nazionale di Monza", "Italy", "Monza", "Italian Grand Prix"),
        ("imola", "Autodromo Enzo e Dino Ferrari", "Italy", "Imola", "Emilia Romagna Grand Prix"),
        ("americas", "Circuit of the Americas", "USA", "Austin", "United States Grand Prix"),
        ("miami", "Miami International Autodrome", "USA", "Miami", "Miami Grand Prix"),
        ("interlagos", "Autodromo Jose Carlos Pace", "Brazil", "Sao Paulo", "Sao Paulo Grand Prix"),
        ("monaco", "Circuit de Monaco", "Monaco", "Monte-Carlo", "Monaco Grand Prix"),
    ]

    # Força base de pilotos (menor = melhor)
    driver_base_skill = {
        "max_verstappen": 1.2,
        "leclerc": 2.3,
        "hamilton": 2.5,
        "norris": 2.8,
        "russell": 3.5,
        "sainz": 3.8,
        "alonso": 4.8,
        "gasly": 6.2,
        "tsunoda": 7.0,
        "piastri": 3.2,
        "ricciardo": 6.5,
        "albon": 7.5,
    }
    driver_codes = {
        "max_verstappen": ("VER", "Max Verstappen"),
        "leclerc": ("LEC", "Charles Leclerc"),
        "hamilton": ("HAM", "Lewis Hamilton"),
        "norris": ("NOR", "Lando Norris"),
        "russell": ("RUS", "George Russell"),
        "sainz": ("SAI", "Carlos Sainz"),
        "alonso": ("ALO", "Fernando Alonso"),
        "gasly": ("GAS", "Pierre Gasly"),
        "tsunoda": ("TSU", "Yuki Tsunoda"),
        "piastri": ("PIA", "Oscar Piastri"),
        "ricciardo": ("RIC", "Daniel Ricciardo"),
        "albon": ("ALB", "Alexander Albon"),
    }

    schedule_rows: list[dict[str, object]] = []
    race_rows: list[dict[str, object]] = []
    quali_rows: list[dict[str, object]] = []
    pit_rows: list[dict[str, object]] = []
    session_race_rows: list[dict[str, object]] = []
    session_weekend_rows: list[dict[str, object]] = []

    points_table = [25, 18, 15, 12, 10, 8, 6, 4, 2, 1]

    for year in (2021, 2022, 2023, 2024):
        faenza_team = "rb" if year == 2024 else "alphatauri"
        faenza_name = "RB F1 Team" if year == 2024 else "AlphaTauri"

        if year <= 2022:
            lineup = [
                ("max_verstappen", "red_bull", "Red Bull"),
                ("ricciardo", "mclaren", "McLaren"),
                ("leclerc", "ferrari", "Ferrari"),
                ("sainz", "ferrari", "Ferrari"),
                ("hamilton", "mercedes", "Mercedes"),
                ("russell", "mercedes", "Mercedes"),
                ("norris", "mclaren", "McLaren"),
                ("alonso", "alpine", "Alpine F1 Team"),
                ("gasly", faenza_team, faenza_name),
                ("tsunoda", faenza_team, faenza_name),
            ]
        else:
            # 2023+: Piastri estreia na McLaren, Gasly vai para Alpine, Alonso para Aston Martin
            lineup = [
                ("max_verstappen", "red_bull", "Red Bull"),
                ("piastri", "mclaren", "McLaren"),
                ("leclerc", "ferrari", "Ferrari"),
                ("sainz", "ferrari", "Ferrari"),
                ("hamilton", "mercedes", "Mercedes"),
                ("russell", "mercedes", "Mercedes"),
                ("norris", "mclaren", "McLaren"),
                ("alonso", "aston_martin", "Aston Martin"),
                ("gasly", "alpine", "Alpine F1 Team"),
                ("tsunoda", faenza_team, faenza_name),
            ]

        team_strength = {
            "red_bull": 0.4 if year >= 2022 else 0.9,
            "ferrari": 1.1 if year >= 2022 else 2.2,
            "mercedes": 1.8 if year >= 2022 else 0.7,
            "mclaren": 0.7 if year == 2024 else 2.4,
            "aston_martin": 2.9,
            "alpine": 4.0,
            "alphatauri": 4.8,
            "rb": 4.6,
        }

        for r_idx, (cid, cname, country, loc, ename) in enumerate(circuits, start=1):
            # Miami só existe a partir de 2022 (para testar circuito com menos de 4 edições)
            if cid == "miami" and year == 2021:
                continue

            event_dt = date(year, 3, 15) + timedelta(days=28 * (r_idx - 1))
            schedule_rows.append(
                {
                    "year": year,
                    "round": r_idx,
                    "event_name": ename,
                    "circuit_id": cid,
                    "circuit_name": cname,
                    "country": country,
                    "location": loc,
                    "event_date": pd.Timestamp(event_dt),
                    "track_type": get_circuit_track_type(cid),
                    "regulation_era": get_regulation_era(year).value,
                }
            )

            # Gera tempos de classificação ordenados por habilidade + equipe + ruído
            q_scores = []
            for did, cons_id, tname in lineup:
                circuit_bias = -0.7 if (did == "leclerc" and cid == "monaco") else 0.0
                circuit_bias += -0.6 if (did == "max_verstappen" and cid == "interlagos") else 0.0
                q_score = (
                    driver_base_skill[did]
                    + team_strength[cons_id]
                    + circuit_bias
                    + float(rng.normal(0, 0.7))
                )
                q_scores.append((did, cons_id, tname, q_score))

            q_scores.sort(key=lambda x: x[3])
            pole_sec = 78.0 + (r_idx * 1.5)
            quali_pos_map: dict[str, int] = {}
            grid_pos_map: dict[str, int] = {}

            for q_pos, (did, cons_id, _tname, q_score) in enumerate(q_scores, start=1):
                quali_pos_map[did] = q_pos
                gap = max(0.0, (q_score - q_scores[0][3]) * 0.28)
                best_q = pole_sec + gap
                q1 = best_q + 0.35
                q2 = best_q + 0.15 if q_pos <= 8 else np.nan
                q3 = best_q if q_pos <= 5 else np.nan
                code, _full = driver_codes[did]
                quali_rows.append(
                    {
                        "year": year,
                        "round": r_idx,
                        "driver_id": did,
                        "driver_code": code,
                        "constructor_id": cons_id,
                        "quali_position": float(q_pos),
                        "q1_sec": q1,
                        "q2_sec": q2,
                        "q3_sec": q3,
                        "best_quali_sec": best_q,
                    }
                )
                # Simula penalidade de grid para o 3º colocado em Monza 2023/2024
                grid_p = q_pos
                if cid == "monza" and year >= 2023 and q_pos == 3:
                    grid_p = 8
                grid_pos_map[did] = grid_p

                session_weekend_rows.append(
                    {
                        "year": year,
                        "round": r_idx,
                        "driver_id": did,
                        "driver_code": code,
                        "fp_best_lap_rel": 1.0 + gap / pole_sec,
                        "fp_long_run_pace_rel": 0.992 + 0.002 * q_pos + float(rng.normal(0, 0.001)),
                        "fp_lap_consistency_cv": 0.004 + 0.0005 * q_pos,
                        "fp_total_laps": float(45 + int(rng.integers(-5, 10))),
                        "fp_sessions_count": 3.0,
                        "quali_sector_gap_pct": float(abs(rng.normal(0.0015, 0.0005))),
                        "quali_speed_trap_rel": 1.0 + float(rng.normal(0, 0.01)),
                        "quali_track_temp": 34.0 + r_idx,
                        "quali_had_rain": 0.0,
                    }
                )

            # Gera ordem final de chegada fortemente correlacionada com grid + ritmo + aleatoriedade
            race_perf = []
            for did, cons_id, tname in lineup:
                gp = grid_pos_map[did]
                # Em Mônaco ultrapassar é difícil -> peso maior do grid
                grid_weight = 0.85 if cid == "monaco" else 0.62
                perf = (
                    grid_weight * gp
                    + (1 - grid_weight) * (driver_base_skill[did] + team_strength[cons_id])
                    + float(rng.normal(0, 1.15))
                )
                status = "Finished"
                fcat = FinishCategory.FINISHED
                is_dnf = False
                is_dsq = False
                is_dns = False

                # Eventos especiais controlados para validar contabilidade no backtest
                if year == 2024 and cid == "interlagos" and did == "tsunoda":
                    status = "Engine"
                    fcat = FinishCategory.DNF_MECHANICAL
                    is_dnf = True
                    perf = 90.0
                elif year == 2023 and cid == "americas" and did == "hamilton":
                    status = "Disqualified"
                    fcat = FinishCategory.DSQ
                    is_dsq = True
                    perf = 95.0
                elif year == 2024 and cid == "monza" and did == "gasly":
                    status = "Did Not Start"
                    fcat = FinishCategory.DNS
                    is_dns = True
                    perf = 99.0

                race_perf.append(
                    (did, cons_id, tname, gp, perf, status, fcat, is_dnf, is_dsq, is_dns)
                )

            race_perf.sort(key=lambda x: x[4])
            had_rain = 1.0 if (cid == "interlagos" and year in (2022, 2024)) else 0.0
            sc_ratio = 0.14 if cid in ("monaco", "interlagos") else 0.04

            for fin_pos, (
                did,
                cons_id,
                tname,
                gp,
                _perf,
                status,
                fcat,
                is_dnf,
                is_dsq,
                is_dns,
            ) in enumerate(race_perf, start=1):
                code, full = driver_codes[did]
                c_id, lineage_id = canonicalize_constructor(cons_id, tname)
                pts = float(points_table[fin_pos - 1]) if (not is_dnf and not is_dsq and not is_dns and fin_pos <= len(points_table)) else 0.0
                race_rows.append(
                    {
                        "year": year,
                        "round": r_idx,
                        "circuit_id": cid,
                        "event_date": pd.Timestamp(event_dt),
                        "driver_id": did,
                        "driver_code": code,
                        "driver_name": full,
                        "constructor_id": c_id,
                        "constructor_lineage_id": lineage_id,
                        "team_name": tname,
                        "grid_position": float(gp),
                        "finish_position": np.nan if is_dns else float(fin_pos),
                        "classified_position": "W" if is_dns else ("D" if is_dsq else ("R" if is_dnf else str(fin_pos))),
                        "points": pts,
                        "laps_completed": 0.0 if is_dns else (30.0 if is_dnf else 60.0),
                        "status": status,
                        "finish_category": fcat.value,
                        "is_dnf": is_dnf,
                        "is_dsq": is_dsq,
                        "is_dns": is_dns,
                    }
                )
                pit_rows.append(
                    {
                        "year": year,
                        "round": r_idx,
                        "driver_id": did,
                        "pit_stop_count": 0.0 if is_dns else float(1 + (fin_pos % 2)),
                        "avg_pit_duration_sec": np.nan if is_dns else float(23.5 + 0.1 * fin_pos),
                    }
                )
                session_race_rows.append(
                    {
                        "year": year,
                        "round": r_idx,
                        "driver_id": did,
                        "driver_code": code,
                        "race_median_lap_rel": np.nan if is_dns else (0.992 + 0.002 * fin_pos),
                        "race_lap_consistency_cv": np.nan if is_dns else (0.006 + 0.0005 * fin_pos),
                        "race_stint_count": np.nan if is_dns else 2.0,
                        "race_compounds_used": np.nan if is_dns else 2.0,
                        "race_pit_stops_fastf1": np.nan if is_dns else 1.0,
                        "race_speed_trap_rel": 1.0 + float(rng.normal(0, 0.01)),
                        "race_had_rain": had_rain,
                        "race_avg_track_temp": 32.0 + r_idx,
                        "race_sc_vsc_ratio": sc_ratio,
                        "race_red_flag_count": 0.0,
                    }
                )

    return {
        "schedules": pd.DataFrame(schedule_rows),
        "race_results": pd.DataFrame(race_rows),
        "qualifying": pd.DataFrame(quali_rows),
        "pit_stops": pd.DataFrame(pit_rows),
        "session_race": pd.DataFrame(session_race_rows),
        "session_weekend": pd.DataFrame(session_weekend_rows),
    }


@pytest.fixture(scope="session")
def synthetic_dataset() -> dict[str, pd.DataFrame]:
    """Dataset sintético compartilhado pelos testes offline."""
    return build_synthetic_f1_dataset(seed=42)


@pytest.fixture
def tmp_app_config(tmp_path: Path) -> AppConfig:
    """Configuração isolada apontando caches para diretório temporário."""
    return AppConfig(
        base_dir=tmp_path,
        cache_root=tmp_path / "data",
        jolpica_min_delay_seconds=0.0,
        monte_carlo_samples=500,
    )
