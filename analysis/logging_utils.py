from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - runtime scripts require torch
    torch = None

try:
    import yaml
except ImportError:  # pragma: no cover - system python usually provides PyYAML
    yaml = None


def ensure_dir(path: str | Path) -> Path:
    output_dir = Path(path)
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def _to_serializable(value: Any) -> Any:
    if torch is not None and isinstance(value, torch.Tensor):
        if value.ndim == 0:
            return float(value.detach().cpu())
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {key: _to_serializable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_serializable(item) for item in value]
    return value


def save_json(path: str | Path, payload: Any) -> Path:
    output_path = Path(path)
    output_path.write_text(json.dumps(_to_serializable(payload), indent=2) + "\n", encoding="utf-8")
    return output_path


def save_yaml(path: str | Path, payload: Any) -> Path:
    output_path = Path(path)
    if yaml is None:
        output_path.write_text(json.dumps(_to_serializable(payload), indent=2) + "\n", encoding="utf-8")
        return output_path
    output_path.write_text(yaml.safe_dump(_to_serializable(payload), sort_keys=False), encoding="utf-8")
    return output_path


def save_history_csv(path: str | Path, rows: list[dict[str, Any]]) -> Path:
    output_path = Path(path)
    if not rows:
        output_path.write_text("", encoding="utf-8")
        return output_path
    fieldnames = list(rows[0].keys())
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _to_serializable(value) for key, value in row.items()})
    return output_path
