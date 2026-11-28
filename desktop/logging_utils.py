"""Structured rotating logging utilities for SurfaceForge Studio v0.2 Alpha."""
from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path


def setup_studio_logging(log_dir: Path | None = None, level: int = logging.INFO) -> logging.Logger:
    """Configure console + rotating file logger for desktop Studio."""
    if log_dir is None:
        log_dir = Path.home() / ".surfaceforge" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "surfaceforge_studio.log"

    logger = logging.getLogger("surfaceforge.studio")
    logger.setLevel(level)
    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        fh = RotatingFileHandler(log_path, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
        fh.setFormatter(fmt)
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        logger.addHandler(fh)
        logger.addHandler(sh)
    return logger
