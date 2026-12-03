"""
src/utils/config.py
-------------------
Shared config loader. All modules import load_config() from here.
"""
from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).parent.parent.parent
CONFIG_PATH = ROOT_DIR / "configs" / "config.yaml"
ENV_PATH = ROOT_DIR / ".env"


def load_dotenv_file(env_path: str | Path = ENV_PATH) -> None:
    """Load KEY=VALUE pairs from .env into os.environ without overwriting existing vars."""
    path = Path(env_path)
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and val and key not in os.environ:
                os.environ[key] = val


@lru_cache(maxsize=1)
def load_config(path: str | Path = CONFIG_PATH) -> dict[str, Any]:
    """Load and cache the YAML config file.

    Args:
        path: Path to config.yaml. Defaults to ``configs/config.yaml`` at repo root.

    Returns:
        Parsed config dictionary.
    """
    load_dotenv_file()
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    logger.info("Config loaded from %s", path)
    return cfg


def setup_logging(level: str = "INFO") -> None:
    """Configure root logger with timestamp + level prefix."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
