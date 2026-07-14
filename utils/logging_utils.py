"""Configuracion de logging centralizada para todo el pipeline."""
from __future__ import annotations

import logging
import sys


_CONFIGURED = False


def setup_logger(level: str = "INFO", log_file: str | None = None) -> logging.Logger:
    global _CONFIGURED
    logger = logging.getLogger("scene_decomposer")

    if _CONFIGURED:
        return logger

    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    logger.addHandler(console)

    if log_file:
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    _CONFIGURED = True
    return logger


def get_logger() -> logging.Logger:
    return logging.getLogger("scene_decomposer")
