from __future__ import annotations

from pathlib import Path
from typing import Any, Dict
import yaml


def load_config(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg is None:
        raise ValueError(f"Empty config file: {path}")
    return cfg


def ensure_dirs(cfg: Dict[str, Any]) -> None:
    for key in ["checkpoint_dir", "output_dir", "data_root"]:
        value = cfg.get("paths", {}).get(key)
        if value:
            Path(value).mkdir(parents=True, exist_ok=True)
