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
    level = logging.DEBUG if verbose else logging.INFO
    handler = RichHandler(
        console=_CONSOLE,
        show_time=False,
        show_path=verbose,
        rich_tracebacks=verbose,
        markup=False,
    )
    logging.basicConfig(
        level=level,
        format="%(message)s",
        handlers=[handler],
        force=True,
    )
    # Reduz verbosidade padrão do FastF1/urllib3 quando não estiver em modo verbose
    if not verbose:
        logging.getLogger("fastf1").setLevel(logging.WARNING)
        logging.getLogger("urllib3").setLevel(logging.WARNING)
        logging.getLogger("requests").setLevel(logging.WARNING)
