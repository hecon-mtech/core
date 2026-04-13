from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Sequence


def resolve_hospital_model_root(
    hospital_id: str,
    base_dir: str | Path | None = None,
) -> Path:
    root = Path(base_dir) if base_dir is not None else Path("model")
    return root / hospital_id


def resolve_latest_model_version_dir(
    hospital_id: str,
    model_version: str,
    base_dir: str | Path | None = None,
) -> Path:
    hospital_root = resolve_hospital_model_root(hospital_id, base_dir)
    if not hospital_root.exists():
        raise FileNotFoundError(f"Hospital model directory not found: {hospital_root}")

    prefix = f"{model_version}-"
    candidates: list[tuple[datetime, Path]] = []
    for child in hospital_root.iterdir():
        if not child.is_dir() or not child.name.startswith(prefix):
            continue
        suffix = child.name[len(prefix) :]
        try:
            training_end_date = datetime.strptime(suffix, "%Y%m%d")
        except ValueError:
            continue
        candidates.append((training_end_date, child))

    if not candidates:
        raise FileNotFoundError(
            f"No model directories found for hospital_id={hospital_id!r} "
            f"and model_version={model_version!r} under {hospital_root}"
        )

    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1]


def save_training_metadata(
    version_dir: str | Path,
    x_columns: Sequence[str],
    target_drug_ids: Sequence[str],
) -> None:
    path = Path(version_dir)
    path.mkdir(parents=True, exist_ok=True)
    (path / "x_columns.json").write_text(
        json.dumps(list(x_columns), indent=2) + "\n",
        encoding="utf-8",
    )
    (path / "target_drug_ids.json").write_text(
        json.dumps(list(target_drug_ids), indent=2) + "\n",
        encoding="utf-8",
    )


def load_string_list(path: str | Path, name: str) -> list[str]:
    values = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(values, list) or any(not isinstance(v, str) for v in values):
        raise ValueError(f"{name} must be a JSON string list: {path}")
    if len(values) == 0:
        raise ValueError(f"{name} must not be empty: {path}")
    return values
