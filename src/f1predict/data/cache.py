"""Gerenciamento de cache local (FastF1 + arquivos Parquet/JSON processados)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from f1predict.config import AppConfig
from f1predict.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class CacheStats:
    """Estatísticas de uso do cache durante a execução."""

    hits: int = 0
    misses: int = 0
    writes: int = 0
    failures: int = 0

    def summary(self) -> str:
        return (
            f"cache hits={self.hits}, downloads/misses={self.misses}, "
            f"gravacoes={self.writes}, falhas={self.failures}"
        )


class LocalDataCache:
    """Camada de persistência local em Parquet/JSON + ativação do cache nativo FastF1."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.stats = CacheStats()
        self.config.ensure_directories()
        self._fastf1_enabled = False

    def enable_fastf1_cache(self) -> bool:
        """Ativa o cache em disco da biblioteca FastF1."""
        if self._fastf1_enabled:
            return True
        try:
            import fastf1

            self.config.fastf1_cache_dir.mkdir(parents=True, exist_ok=True)
            if hasattr(fastf1.Cache, "configure"):
                fastf1.Cache.configure(cache_dir=str(self.config.fastf1_cache_dir))
            else:
                fastf1.Cache.enable_cache(str(self.config.fastf1_cache_dir))
            self._fastf1_enabled = True
            logger.debug("Cache FastF1 ativado em: %s", self.config.fastf1_cache_dir)
            return True
        except Exception as exc:  # pragma: no cover - proteção de ambiente
            logger.warning("Não foi possível ativar cache nativo do FastF1: %s", exc)
            return False

    def _parquet_path(self, namespace: str, key: str) -> Path:
        safe_key = key.replace("/", "_").replace("\\", "_")
        folder = self.config.processed_cache_dir / namespace
        folder.mkdir(parents=True, exist_ok=True)
        return folder / f"{safe_key}.parquet"

    def _json_path(self, namespace: str, key: str) -> Path:
        safe_key = key.replace("/", "_").replace("\\", "_")
        folder = self.config.processed_cache_dir / namespace
        folder.mkdir(parents=True, exist_ok=True)
        return folder / f"{safe_key}.json"

    def load_dataframe(self, namespace: str, key: str) -> pd.DataFrame | None:
        """Carrega um DataFrame Parquet do cache local, retornando None em caso de miss."""
        path = self._parquet_path(namespace, key)
        if not path.exists():
            self.stats.misses += 1
            return None
        try:
            df = pd.read_parquet(path)
            self.stats.hits += 1
            logger.info("[CACHE HIT] Carregado %s/%s (%d linhas)", namespace, key, len(df))
            return df
        except Exception as exc:
            self.stats.failures += 1
            logger.warning("Falha ao ler cache %s (%s). Recoletando...", path, exc)
            return None

    def save_dataframe(self, namespace: str, key: str, df: pd.DataFrame) -> Path:
        """Salva um DataFrame em Parquet no cache local."""
        path = self._parquet_path(namespace, key)
        df.to_parquet(path, index=False)
        self.stats.writes += 1
        logger.debug("[CACHE WRITE] Salvo %s/%s (%d linhas)", namespace, key, len(df))
        return path

    def load_json(self, namespace: str, key: str) -> dict[str, Any] | None:
        """Carrega um dicionário JSON do cache local."""
        path = self._json_path(namespace, key)
        if not path.exists():
            self.stats.misses += 1
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            self.stats.hits += 1
            logger.debug("[CACHE HIT] Carregado JSON %s/%s", namespace, key)
            return data
        except Exception as exc:
            self.stats.failures += 1
            logger.warning("Falha ao ler cache JSON %s (%s).", path, exc)
            return None

    def save_json(self, namespace: str, key: str, payload: dict[str, Any]) -> Path:
        """Salva um payload JSON no cache local."""
        path = self._json_path(namespace, key)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        self.stats.writes += 1
        return path
