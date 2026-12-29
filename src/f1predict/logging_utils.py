"""Configuração de logging estruturado e mensagens amigáveis."""

from __future__ import annotations

import logging

from rich.console import Console
from rich.logging import RichHandler

_CONSOLE = Console(stderr=True)


def get_logger(name: str) -> logging.Logger:
    """Retorna um logger nomeado dentro do namespace `f1predict`."""
    return logging.getLogger(name)


def configure_logging(verbose: bool = False) -> None:
    """Configura o logging da aplicação e reduz ruído excessivo de libs externas."""
    app_level = logging.DEBUG if verbose else logging.INFO
    root_level = logging.DEBUG if verbose else logging.ERROR
    handler = RichHandler(
        console=_CONSOLE,
        show_time=False,
        show_path=verbose,
        rich_tracebacks=verbose,
        markup=False,
    )
    logging.basicConfig(
        level=root_level,
        format="%(message)s",
        handlers=[handler],
        force=True,
    )
    logging.getLogger("f1predict").setLevel(app_level)
    if not verbose:
        for noisy in ("fastf1", "urllib3", "requests", "requests_cache"):
            logging.getLogger(noisy).setLevel(logging.ERROR)
        try:
            import fastf1

            fastf1.set_log_level("ERROR")
        except Exception:
            pass
