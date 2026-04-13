from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
import psycopg2
import torch
from psycopg2 import sql

from lavar import LAVARConfig, LAVARForecaster
from lavar.artifacts import save_training_metadata
from lavar.scheduling import TrainingRequest

X_COLUMNS: list[str] = [
    "Female",
    "Male",
    "age_0_10",
    "age_10_20",
    "age_20_30",
    "age_30_40",
    "age_40_50",
    "age_50_60",
    "age_60_70",
    "age_70_80",
    "age_80_plus",
    "A",
    "B",
    "C",
    "D",
    "E",
    "F",
    "G",
    "H",
    "I",
    "J",
    "K",
    "L",
    "M",
    "N",
    "O",
    "P",
    "Q",
    "R",
    "S",
    "T",
    "U",
    "V",
    "W",
    "X",
    "Y",
    "Z",
    "Other",
    "day_after_holiday",
    "is_holiday",
    "holiday_streak_len",
    "days_since_streak_end",
    "post_streak_surge",
    "month_sin",
    "month_cos",
]


def resolve_device_name() -> str:
    configured = os.getenv("DEVICE")
    if configured:
        return torch.device(configured).type
    return "cuda" if torch.cuda.is_available() else "cpu"


class TrainingDataRepository:
    def __init__(self, dsn: str) -> None:
        self._dsn = dsn

    def fetch_x_window(
        self,
        hospital_id: str,
        start_date: date,
        end_date: date,
        x_columns: Sequence[str] = X_COLUMNS,
    ) -> pd.DataFrame:
        select_columns = [
            sql.Identifier("hospital_id"),
            sql.Identifier("date_str"),
            *[sql.Identifier(column) for column in x_columns],
        ]
        query = sql.SQL(
            """
            SELECT {columns}
            FROM {view_name}
            WHERE hospital_id = %s
              AND date_str::date >= %s::date
              AND date_str::date <= %s::date
            ORDER BY date_str::date
            """
        ).format(
            columns=sql.SQL(", ").join(select_columns),
            view_name=sql.Identifier("hospital_model_x"),
        )
        with psycopg2.connect(self._dsn) as conn:
            return pd.read_sql_query(
                query.as_string(conn),
                conn,
                params=[hospital_id, start_date.isoformat(), end_date.isoformat()],
            )

    def fetch_y_window(
        self,
        hospital_id: str,
        start_date: date,
        end_date: date,
    ) -> pd.DataFrame:
        query = """
            SELECT
                date_str,
                drug_id,
                SUM(flow)::double precision AS flow
            FROM inventory
            WHERE hospital_id = %s
              AND type_ = 'actual'
              AND date_str::date >= %s::date
              AND date_str::date <= %s::date
            GROUP BY date_str, drug_id
            ORDER BY date_str::date, drug_id
        """
        with psycopg2.connect(self._dsn) as conn:
            return pd.read_sql_query(
                query,
                conn,
                params=[hospital_id, start_date.isoformat(), end_date.isoformat()],
            )


def coerce_x_frame(
    frame: pd.DataFrame, x_columns: Sequence[str] = X_COLUMNS
) -> pd.DataFrame:
    if frame.empty:
        raise ValueError("No X rows returned for the requested training window.")
    missing = [column for column in x_columns if column not in frame.columns]
    if missing:
        raise ValueError(f"hospital_model_x is missing required columns: {missing}")

    result = frame.copy()
    result["date_str"] = pd.to_datetime(result["date_str"], format="%Y-%m-%d")
    result[list(x_columns)] = (
        result[list(x_columns)].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    )
    return result[["hospital_id", "date_str", *x_columns]]


def coerce_y_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        raise ValueError(
            "No inventory actual rows returned for the requested training window."
        )
    result = frame.copy()
    result["date_str"] = pd.to_datetime(result["date_str"], format="%Y-%m-%d")
    result["flow"] = pd.to_numeric(result["flow"], errors="coerce").fillna(0.0)
    return result[["date_str", "drug_id", "flow"]]


def pivot_y_training(
    frame: pd.DataFrame,
    expected_dates: pd.DatetimeIndex | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    target_drug_ids = sorted(frame["drug_id"].astype(str).unique().tolist())
    if not target_drug_ids:
        raise ValueError("Training window produced an empty target drug universe.")
    pivoted = frame.pivot_table(
        index="date_str",
        columns="drug_id",
        values="flow",
        aggfunc="sum",
        fill_value=0.0,
    )
    pivoted = pivoted.reindex(columns=target_drug_ids, fill_value=0.0).sort_index()
    if expected_dates is not None:
        pivoted = pivoted.reindex(expected_dates, fill_value=0.0)
    return pivoted, target_drug_ids


def align_training_matrices(
    x_frame: pd.DataFrame,
    y_frame: pd.DataFrame,
    x_columns: Sequence[str] = X_COLUMNS,
    expected_start_date: date | None = None,
    expected_end_date: date | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    x_indexed = x_frame.set_index("date_str")[list(x_columns)].sort_index()
    common_dates = x_indexed.index.intersection(y_frame.index).sort_values()
    if len(common_dates) == 0:
        raise ValueError("X and y have no overlapping dates in the training window.")

    aligned_x = x_indexed.loc[common_dates]
    aligned_y = y_frame.loc[common_dates]

    day_diffs = pd.Series(common_dates).diff().dropna()
    if not day_diffs.empty and not (day_diffs == pd.Timedelta(days=1)).all():
        raise ValueError("Aligned training dates are not consecutive calendar days.")
    if (
        expected_start_date is not None
        and common_dates[0].date() != expected_start_date
    ):
        raise ValueError("Aligned training data does not start at the expected date.")
    if expected_end_date is not None and common_dates[-1].date() != expected_end_date:
        raise ValueError("Aligned training data does not end at the expected date.")
    if expected_start_date is not None and expected_end_date is not None:
        expected_len = (expected_end_date - expected_start_date).days + 1
        if len(common_dates) != expected_len:
            raise ValueError(
                "Aligned training data does not cover the full daily window."
            )

    return aligned_x, aligned_y


def build_s04_config(device: str) -> LAVARConfig:
    return LAVARConfig(
        device=device,
        horizon=14,
        dyn_p=7,
        latent_dim=8,
        encoder_hidden=[32, 16],
        decoder_hidden=[16, 32],
        supply_hidden=[16],
        batch_size=256,
        train_days=365 * 2,
        stage2_mode="baseline",
        stage1_use_supply_history=False,
        use_supply_history=False,
        stage2_use_explicit_lag_coeff=False,
        early_stop_patience_lavar=20,
        early_stop_patience_supply=20,
        zero_gate_k=7,
        forecast_round_to_int=True,
        stage2_head_type="gru",
        gru_hidden_dim=32,
        gru_num_layers=1,
        epochs_lavar=200,
        epochs_supply=200,
    )


def build_s11_config(device: str) -> LAVARConfig:
    return LAVARConfig(
        device=device,
        horizon=14,
        dyn_p=7,
        latent_dim=16,
        encoder_hidden=[64, 32],
        decoder_hidden=[32, 64],
        supply_hidden=[16],
        batch_size=256,
        train_days=365 * 2,
        stage2_mode="baseline",
        stage1_use_supply_history=False,
        use_supply_history=False,
        stage2_use_explicit_lag_coeff=False,
        early_stop_patience_lavar=20,
        early_stop_patience_supply=20,
        zero_gate_k=7,
        forecast_round_to_int=True,
        stage2_head_type="gru",
        gru_hidden_dim=32,
        gru_num_layers=1,
        epochs_lavar=200,
        epochs_supply=300,
    )


def build_training_bundle_dir(
    hospital_id: str,
    model_version: str,
    training_end_date: date,
    base_dir: str | Path = "model",
) -> Path:
    return (
        Path(base_dir)
        / hospital_id
        / f"{model_version}-{training_end_date.strftime('%Y%m%d')}"
    )


def save_training_manifest(
    version_dir: str | Path,
    request: TrainingRequest,
    x_columns: Sequence[str],
    target_drug_ids: Sequence[str],
) -> None:
    manifest = {
        "hospital_id": request.hospital_id,
        "model_version": request.model_version,
        "training_start_date": request.training_start_date.isoformat(),
        "training_end_date": request.training_end_date.isoformat(),
        "prediction_start_date": request.prediction_start_date.isoformat(),
        "retrain_reason": request.retrain_reason,
        "unseen_drug_ids": request.unseen_drug_ids,
        "x_dim": len(x_columns),
        "target_dim": len(target_drug_ids),
    }
    path = Path(version_dir)
    path.mkdir(parents=True, exist_ok=True)
    (path / "training_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )


def save_prediction_bands(version_dir: str | Path, bands: dict[str, float]) -> None:
    path = Path(version_dir)
    path.mkdir(parents=True, exist_ok=True)
    (path / "prediction_bands.json").write_text(
        json.dumps(bands, indent=2) + "\n",
        encoding="utf-8",
    )


def load_json_object(path: str | Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object at {path}")
    return data


def compute_prediction_bands(
    y_aligned: pd.DataFrame,
    quantile: float = 0.995,
    multiplier: float = 2.0,
    min_upper: float = 1.0,
) -> dict[str, float]:
    quantile = min(max(float(quantile), 0.5), 0.9999)
    bands: dict[str, float] = {}
    for column in y_aligned.columns:
        q_value = float(y_aligned[column].quantile(quantile))
        bands[str(column)] = max(float(min_upper), q_value * float(multiplier))
    return bands


def train_and_save_models(
    request: TrainingRequest,
    x_aligned: pd.DataFrame,
    y_aligned: pd.DataFrame,
    target_drug_ids: Sequence[str],
    base_dir: str | Path = "model",
    device: str | None = None,
) -> Path:
    resolved_device = device or resolve_device_name()
    version_dir = build_training_bundle_dir(
        request.hospital_id,
        request.model_version,
        request.training_end_date,
        base_dir=base_dir,
    )
    version_dir.mkdir(parents=True, exist_ok=True)

    x_np = x_aligned.to_numpy(dtype="float32")
    y_np = y_aligned.to_numpy(dtype="float32")

    s04 = LAVARForecaster(build_s04_config(resolved_device))
    s04.fit(x_np, y_np)
    s04.save(str(version_dir / "s04_model.pth"))

    s11 = LAVARForecaster(build_s11_config(resolved_device))
    s11.fit(x_np, y_np)
    s11.save(str(version_dir / "s11_model.pth"))

    save_training_metadata(version_dir, list(x_aligned.columns), list(target_drug_ids))
    save_training_manifest(
        version_dir, request, list(x_aligned.columns), list(target_drug_ids)
    )
    save_prediction_bands(version_dir, compute_prediction_bands(y_aligned))
    return version_dir


def train_request(
    request: TrainingRequest,
    dsn: str,
    base_dir: str | Path = "model",
    device: str | None = None,
) -> tuple[Path, pd.DataFrame, pd.DataFrame, list[str]]:
    repository = TrainingDataRepository(dsn)
    x_raw = repository.fetch_x_window(
        request.hospital_id,
        request.training_start_date,
        request.training_end_date,
    )
    y_raw = repository.fetch_y_window(
        request.hospital_id,
        request.training_start_date,
        request.training_end_date,
    )

    x_frame = coerce_x_frame(x_raw)
    y_frame = coerce_y_frame(y_raw)
    expected_dates = pd.DatetimeIndex(
        x_frame["date_str"].sort_values().drop_duplicates()
    )
    y_pivot, target_drug_ids = pivot_y_training(y_frame, expected_dates=expected_dates)
    x_aligned, y_aligned = align_training_matrices(
        x_frame,
        y_pivot,
        expected_start_date=request.training_start_date,
        expected_end_date=request.training_end_date,
    )
    version_dir = train_and_save_models(
        request=request,
        x_aligned=x_aligned,
        y_aligned=y_aligned,
        target_drug_ids=target_drug_ids,
        base_dir=base_dir,
        device=device or resolve_device_name(),
    )
    return version_dir, x_aligned, y_aligned, target_drug_ids
