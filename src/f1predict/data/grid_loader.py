"""Carregamento e validação de arquivos CSV de grid/lineup para corridas futuras."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from f1predict.data.entities import canonicalize_constructor, canonicalize_driver_id


class GridFileError(ValueError):
    """Erro de validação ao ler um arquivo CSV de grid de pilotos/equipes."""


def load_custom_grid_csv(path: Path) -> pd.DataFrame:
    """Lê e valida um arquivo CSV de pilotos/equipes fornecido via `--grid-file`.

    Colunas aceitas:
    - Ao menos uma coluna de identificação de piloto: `driver_id`, `driver_code` ou `driver_name`
    - Coluna de equipe: `team_name` ou `constructor_id`
    - Opcional: `grid_position` (somente utilizada se modo pós-classificação for solicitado)
    """
    if not path.exists():
        raise GridFileError(f"Arquivo de grid não encontrado: {path}")

    try:
        raw = pd.read_csv(path)
    except Exception as exc:
        raise GridFileError(f"Falha ao ler CSV de grid '{path}': {exc}") from exc

    if raw.empty:
        raise GridFileError(f"Arquivo de grid '{path}' está vazio.")

    cols = {c.strip().lower(): c for c in raw.columns}
    has_driver_col = any(k in cols for k in ("driver_id", "driver_code", "driver_name"))
    has_team_col = any(k in cols for k in ("team_name", "constructor_id"))

    if not has_driver_col:
        raise GridFileError(
            "Arquivo de grid deve conter ao menos uma coluna de piloto: "
            "'driver_id', 'driver_code' ou 'driver_name'."
        )
    if not has_team_col:
        raise GridFileError(
            "Arquivo de grid deve conter a coluna de equipe: 'team_name' ou 'constructor_id'."
        )

    rows: list[dict[str, object]] = []
    seen_drivers: set[str] = set()

    for idx, rec in raw.iterrows():
        raw_driver_id = rec[cols["driver_id"]] if "driver_id" in cols else None
        raw_code = rec[cols["driver_code"]] if "driver_code" in cols else None
        raw_name = rec[cols["driver_name"]] if "driver_name" in cols else None
        raw_team = rec[cols["team_name"]] if "team_name" in cols else None
        raw_cid = rec[cols["constructor_id"]] if "constructor_id" in cols else None

        driver_id_val = None if pd.isna(raw_driver_id) else str(raw_driver_id).strip()
        code_val = None if pd.isna(raw_code) else str(raw_code).strip().upper()
        name_val = None if pd.isna(raw_name) else str(raw_name).strip()
        team_val = None if pd.isna(raw_team) else str(raw_team).strip()
        cid_val = None if pd.isna(raw_cid) else str(raw_cid).strip()

        canonical_did = canonicalize_driver_id(
            driver_id=driver_id_val,
            driver_code=code_val,
            driver_name=name_val,
        )
        if canonical_did == "unknown_driver":
            raise GridFileError(f"Linha {idx + 2} do CSV não possui identificação válida de piloto.")
        if canonical_did in seen_drivers:
            raise GridFileError(
                f"Piloto duplicado encontrado no arquivo de grid: '{canonical_did}'."
            )
        seen_drivers.add(canonical_did)

        constructor_id, lineage_id = canonicalize_constructor(
            constructor_id=cid_val,
            team_name=team_val,
        )
        grid_pos = np.nan
        if "grid_position" in cols and pd.notna(rec[cols["grid_position"]]):
            try:
                grid_pos = float(rec[cols["grid_position"]])
            except (TypeError, ValueError) as exc:
                raise GridFileError(
                    f"Valor inválido em grid_position na linha {idx + 2}: {rec[cols['grid_position']]}"
                ) from exc

        rows.append(
            {
                "driver_id": canonical_did,
                "driver_code": code_val or canonical_did[:3].upper(),
                "driver_name": name_val or canonical_did.replace("_", " ").title(),
                "constructor_id": constructor_id,
                "constructor_lineage_id": lineage_id,
                "team_name": team_val or constructor_id.replace("_", " ").title(),
                "grid_position": grid_pos,
            }
        )

    return pd.DataFrame(rows)
