from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"
DEFAULT_PATH = CONFIG_DIR / "default.yaml"
THRESHOLDS_PATH = CONFIG_DIR / "thresholds.yaml"
USER_FILE = ".docsync.yaml"

def merge(base: dict, override: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = value
    return result

def read_yaml(path: Path) -> dict:
    if not path.is_file():
        return {}
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}

def load_config(repo_root: str | Path = ".") -> dict[str, Any]:
    config = read_yaml(DEFAULT_PATH)
    calibrated = read_yaml(THRESHOLDS_PATH)
    if calibrated:
        config = merge(config, {"thresholds": calibrated.get("thresholds", {}),
                                "rule": calibrated.get("rule", {}),
                                "calibration": {k: v for k, v in calibrated.items() if k not in ("thresholds", "rule")}})
    return merge(config, read_yaml(Path(repo_root) / USER_FILE))

def save_thresholds(data: dict, path: Path = THRESHOLDS_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(data, fh, allow_unicode=True, sort_keys=False)
    return path