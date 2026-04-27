"""I/O helpers: config loading, path management, CSV / parquet helpers."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import yaml

logger = logging.getLogger(__name__)


def load_yaml(path: str | Path) -> Dict[str, Any]:
    """Load a YAML file and return a dict."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_config(path: str | Path) -> Dict[str, Any]:
    """Load the experiment config, resolving paths relative to project root."""
    cfg = load_yaml(path)
    cfg["_config_path"] = str(Path(path).resolve())
    cfg["_project_root"] = str(Path(path).resolve().parent.parent)
    return cfg


def resolve_path(cfg: Dict[str, Any], key: str) -> Path:
    """Resolve a config path relative to the project root."""
    root = Path(cfg.get("_project_root", "."))
    return root / cfg[key]


def ensure_dir(path: str | Path) -> Path:
    """Ensure directory exists and return it."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_csv(df: pd.DataFrame, path: str | Path, **kwargs: Any) -> None:
    """Save a DataFrame to CSV, creating parent dirs."""
    path = Path(path)
    ensure_dir(path.parent)
    df.to_csv(path, index=False, **kwargs)
    logger.info("Saved CSV (%d rows) -> %s", len(df), path)


def load_csv(path: str | Path, **kwargs: Any) -> pd.DataFrame:
    """Load a CSV into a DataFrame."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")
    df = pd.read_csv(path, **kwargs)
    logger.info("Loaded CSV (%d rows) <- %s", len(df), path)
    return df


def save_jsonl(records: List[Dict], path: str | Path) -> None:
    """Save a list of dicts as JSON-Lines."""
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    logger.info("Saved JSONL (%d records) -> %s", len(records), path)


def load_jsonl(path: str | Path) -> List[Dict]:
    """Load a JSON-Lines file into a list of dicts."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"JSONL not found: {path}")
    records: List[Dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    logger.info("Loaded JSONL (%d records) <- %s", len(records), path)
    return records


def get_models_from_config(
    cfg: Dict[str, Any], family: str, selection: Optional[List[str]] = None
) -> List[Dict[str, str]]:
    """Return model dicts for a given family, filtered by selection list."""
    models_cfg = load_yaml(resolve_path(cfg, "models_config"))
    models = models_cfg.get(family, [])
    if selection:
        models = [m for m in models if m["name"] in selection]
    return models
