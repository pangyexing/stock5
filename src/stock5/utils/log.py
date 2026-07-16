"""Logging setup (loguru)."""

from __future__ import annotations

import sys
from pathlib import Path

from loguru import logger

from stock5.config import PROJECT_ROOT

_configured = False


def setup_logging(job: str | None = None, level: str = "INFO") -> None:
    global _configured
    if _configured:
        return
    logger.remove()
    logger.add(sys.stderr, level=level,
               format="<green>{time:HH:mm:ss}</green> | <level>{level:<7}</level> | {message}")
    if job:
        log_dir = PROJECT_ROOT / "artifacts" / "logs"
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        logger.add(log_dir / f"{job}_{{time:YYYYMMDD}}.log", level="DEBUG", rotation="10 MB",
                   retention="60 days")
    _configured = True
