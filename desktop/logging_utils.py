"""Structured rotating logging utilities for SurfaceForge Studio."""
from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from desktop.runtime_paths import get_logs_dir


def setup_studio_logging(log_dir: Path | None = None, level: int = logging.INFO) -> logging.Logger:
    """Configure console + rotating file logger for desktop Studio."""
    if log_dir is None:
        log_dir = get_logs_dir()
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = (log_dir / "surfaceforge_studio.log").resolve()

    logger = logging.getLogger("surfaceforge.studio")
    logger.setLevel(level)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    has_target_file = False
    for h in list(logger.handlers):
        if isinstance(h, RotatingFileHandler):
            if Path(h.baseFilename).resolve() == log_path:
                has_target_file = True
            else:
                logger.removeHandler(h)
                try:
                    h.close()
                except Exception:
                    pass

    if not has_target_file:
        fh = RotatingFileHandler(log_path, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler) for h in logger.handlers):
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        logger.addHandler(sh)
    return logger
