from __future__ import annotations

"""BentoML inference service for the versioned LAVAR S11/S04 ensemble.

Local startup:

1. Ensure Postgres is reachable via DATABASE_URL.
2. Run `uv sync`.
3. Run `uv run bentoml serve service:LAVAREnsembleService --reload`.
"""

import logging
import os
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from threading import Lock
from typing import Any

import bentoml
import numpy as np
import pandas as pd
import psycopg2
import torch
from dotenv import load_dotenv
from psycopg2 import extras, sql
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException

from lavar import LAVARForecaster
from lavar.artifacts import load_string_list, resolve_latest_model_version_dir
from lavar.scheduling import (
    RetrainReason,
    TrainingRequest,
    build_training_request_for_prediction_start,
    should_trigger_retraining,
)
from lavar.training_runtime import (
    X_COLUMNS,
    TrainingDataRepository,
    coerce_x_frame,
    coerce_y_frame,
    compute_prediction_bands,
    load_json_object,
    resolve_device_name,
    train_request,
)

load_dotenv()

LOGGER = logging.getLogger(__name__)

S11_WEIGHT = 0.55
S04_WEIGHT = 0.45
PREDICTION_TYPES = ("prediction", "prediction_upper", "prediction_lower")


class PredictionRequest(BaseModel):
    hospital_id: str = Field(min_length=1, examples=["HOSP0001"])
    prediction_start_date: date


class PredictionResponse(BaseModel):
    predicted_period_start: str
    predicted_period_end: str
    completed: bool
    retrained: bool
    message: str


class HealthResponse(BaseModel):
    status: str
    model_version: str
    device: str


@dataclass(frozen=True)
class ModelBundle:
    hospital_id: str
    model_version: str
    training_end_date: date
    device: str
    version_dir: Path
    x_columns: list[str]
    target_drug_ids: list[str]
    prediction_bands: dict[str, float]
    training_manifest: dict[str, Any]
    s11: LAVARForecaster
    s04: LAVARForecaster


class PostgresRepository:
    def __init__(self, dsn: str) -> None:
        self._dsn = dsn

    def ping(self) -> None:
        with psycopg2.connect(self._dsn) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                cur.fetchone()

    def fetch_x_history(
        self,
        hospital_id: str,
        prediction_start_date: date,
        x_columns: list[str],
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
              AND date_str::date < %s::date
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
                params=[hospital_id, prediction_start_date.isoformat()],
            )

    def fetch_y_history(
        self,
        hospital_id: str,
        prediction_start_date: date,
    ) -> pd.DataFrame:
        query = """
            SELECT
                date_str,
                drug_id,
                SUM(flow)::double precision AS flow
            FROM inventory
            WHERE hospital_id = %s
              AND type_ = 'actual'
              AND date_str::date < %s::date
            GROUP BY date_str, drug_id
            ORDER BY date_str::date, drug_id
        """
        with psycopg2.connect(self._dsn) as conn:
            return pd.read_sql_query(
                query,
                conn,
                params=[hospital_id, prediction_start_date.isoformat()],
            )

    def replace_prediction_rows(
        self,
        hospital_id: str,
        predicted_period_start: date,
        predicted_period_end: date,
        rows: list[tuple[str, str, str, float, str]],
    ) -> None:
        delete_sql = """
            DELETE FROM inventory
            WHERE hospital_id = %s
              AND date_str >= %s
              AND date_str <= %s
              AND type_ IN ('prediction', 'prediction_upper', 'prediction_lower')
        """
        insert_sql = """
            INSERT INTO inventory (
                hospital_id,
                date_str,
                drug_id,
                flow,
                type_,
                stock
            ) VALUES %s
        """
        values = [
            (hospital_id, date_str, drug_id, flow, flow_type, None)
            for hospital_id, date_str, drug_id, flow, flow_type in rows
        ]
        with psycopg2.connect(self._dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    delete_sql,
                    (
                        hospital_id,
                        predicted_period_start.isoformat(),
                        predicted_period_end.isoformat(),
                    ),
                )
                extras.execute_values(cur, insert_sql, values)
            conn.commit()


def _move_forecaster_to_device(
    forecaster: LAVARForecaster,
    device_name: str,
) -> LAVARForecaster:
    forecaster.cfg.device = device_name
    device = torch.device(device_name)
    for attr in ("_lavar", "_dense_model", "_sparse_model", "_ultra_model"):
        module = getattr(forecaster, attr)
        if module is not None:
            module.to(device)
    return forecaster


def _load_model_bundle(hospital_id: str) -> ModelBundle:
    model_version = os.getenv("MODEL_VERSION")
    if not model_version:
        raise RuntimeError("MODEL_VERSION is required")

    device_name = resolve_device_name()
    version_dir = resolve_latest_model_version_dir(
        hospital_id, model_version, Path("model")
    )
    training_end_date = date.fromisoformat(
        f"{version_dir.name[-8:-4]}-{version_dir.name[-4:-2]}-{version_dir.name[-2:]}"
    )

    x_columns = load_string_list(version_dir / "x_columns.json", "x_columns")
    target_drug_ids = load_string_list(
        version_dir / "target_drug_ids.json",
        "target_drug_ids",
    )
    training_manifest = load_json_object(version_dir / "training_manifest.json")
    prediction_bands_path = version_dir / "prediction_bands.json"
    prediction_bands = (
        {k: float(v) for k, v in load_json_object(prediction_bands_path).items()}
        if prediction_bands_path.exists()
        else {}
    )

    s11 = _move_forecaster_to_device(
        LAVARForecaster.load(
            str(version_dir / "s11_model.pth"),
            map_location=torch.device(device_name),
        ),
        device_name,
    )
    s04 = _move_forecaster_to_device(
        LAVARForecaster.load(
            str(version_dir / "s04_model.pth"),
            map_location=torch.device(device_name),
        ),
        device_name,
    )

    return ModelBundle(
        hospital_id=hospital_id,
        model_version=model_version,
        training_end_date=training_end_date,
        device=device_name,
        version_dir=version_dir,
        x_columns=x_columns,
        target_drug_ids=target_drug_ids,
        prediction_bands=prediction_bands,
        training_manifest=training_manifest,
        s11=s11,
        s04=s04,
    )


def _coerce_x_history(frame: pd.DataFrame, x_columns: list[str]) -> pd.DataFrame:
    if frame.empty:
        return frame
    missing = [column for column in x_columns if column not in frame.columns]
    if missing:
        raise ValueError(f"hospital_model_x is missing required columns: {missing}")
    result = frame.copy()
    result["date_str"] = pd.to_datetime(result["date_str"], format="%Y-%m-%d")
    result[x_columns] = (
        result[x_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    )
    return result[["hospital_id", "date_str", *x_columns]]


def _coerce_y_history(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    result = frame.copy()
    result["date_str"] = pd.to_datetime(result["date_str"], format="%Y-%m-%d")
    result["flow"] = pd.to_numeric(result["flow"], errors="coerce").fillna(0.0)
    return result[["date_str", "drug_id", "flow"]]


def _pivot_y_history(
    frame: pd.DataFrame,
    target_drug_ids: list[str],
    expected_dates: pd.DatetimeIndex,
) -> tuple[pd.DataFrame, list[str]]:
    live_drug_ids = (
        sorted(set(frame["drug_id"].astype(str).tolist())) if not frame.empty else []
    )
    pivoted = pd.DataFrame(index=expected_dates, columns=target_drug_ids).fillna(0.0)
    if frame.empty:
        return pivoted, live_drug_ids

    raw_pivot = frame.pivot_table(
        index="date_str",
        columns="drug_id",
        values="flow",
        aggfunc="sum",
        fill_value=0.0,
    )
    raw_pivot = raw_pivot.reindex(columns=target_drug_ids, fill_value=0.0).sort_index()
    pivoted = raw_pivot.reindex(expected_dates, fill_value=0.0)
    return pivoted, live_drug_ids


def _build_recent_context(
    x_history: pd.DataFrame,
    y_history: pd.DataFrame,
    x_columns: list[str],
    dyn_p: int,
) -> tuple[np.ndarray, np.ndarray]:
    if x_history.empty or y_history.empty:
        raise ValueError("Insufficient X/y history before prediction_start_date.")
    x_indexed = x_history.set_index("date_str")[x_columns].sort_index()
    common_dates = x_indexed.index.intersection(y_history.index).sort_values()
    if len(common_dates) < dyn_p:
        raise ValueError(
            f"Need at least {dyn_p} aligned history rows before prediction_start_date. Got {len(common_dates)}."
        )
    recent_dates = common_dates[-dyn_p:]
    day_diffs = pd.Series(recent_dates).diff().dropna()
    if not day_diffs.empty and not (day_diffs == pd.Timedelta(days=1)).all():
        raise ValueError("Final dyn_p context window contains non-consecutive dates.")
    return (
        x_indexed.loc[recent_dates].to_numpy(dtype=np.float32),
        y_history.loc[recent_dates].to_numpy(dtype=np.float32),
    )


def _bundle_cache_key(bundle: ModelBundle) -> tuple[str, str, str]:
    return (
        bundle.hospital_id,
        bundle.model_version,
        bundle.training_end_date.isoformat(),
    )


def _period_end(prediction_start_date: date, horizon: int = 14) -> date:
    return prediction_start_date + timedelta(days=horizon - 1)


def _build_summary(
    prediction_start_date: date,
    horizon: int,
    completed: bool,
    retrained: bool,
    message: str,
) -> PredictionResponse:
    return PredictionResponse(
        predicted_period_start=prediction_start_date.isoformat(),
        predicted_period_end=_period_end(prediction_start_date, horizon).isoformat(),
        completed=completed,
        retrained=retrained,
        message=message,
    )


def _build_inventory_rows(
    hospital_id: str,
    prediction_start_date: date,
    target_drug_ids: list[str],
    point_forecast: np.ndarray,
    prediction_bands: dict[str, float],
) -> list[tuple[str, str, str, float, str]]:
    rows: list[tuple[str, str, str, float, str]] = []
    for offset in range(point_forecast.shape[0]):
        current_date = (prediction_start_date + timedelta(days=offset)).isoformat()
        for idx, drug_id in enumerate(target_drug_ids):
            point_value = float(point_forecast[offset, idx])
            band = float(prediction_bands[drug_id])
            rows.append((hospital_id, current_date, drug_id, point_value, "prediction"))
            rows.append(
                (
                    hospital_id,
                    current_date,
                    drug_id,
                    point_value + band,
                    "prediction_upper",
                )
            )
            rows.append(
                (
                    hospital_id,
                    current_date,
                    drug_id,
                    max(0.0, point_value - band),
                    "prediction_lower",
                )
            )
    return rows


@bentoml.service(name="lavar-ensemble")
class LAVAREnsembleService:
    def __init__(self) -> None:
        database_url = os.getenv("DATABASE_URL")
        if not database_url:
            raise RuntimeError("DATABASE_URL is required")
        self._dsn = database_url
        self.repository = PostgresRepository(database_url)
        self._bundle_cache: dict[tuple[str, str, str], ModelBundle] = {}
        self._bundle_lock = Lock()

    def _cache_bundle(self, bundle: ModelBundle) -> ModelBundle:
        key = _bundle_cache_key(bundle)
        self._bundle_cache = {key: bundle, **self._bundle_cache}
        return bundle

    def _get_bundle(self, hospital_id: str) -> ModelBundle:
        model_version = os.getenv("MODEL_VERSION")
        if not model_version:
            raise RuntimeError("MODEL_VERSION is required")
        latest_dir = resolve_latest_model_version_dir(
            hospital_id, model_version, Path("model")
        )
        training_end_date = date.fromisoformat(
            f"{latest_dir.name[-8:-4]}-{latest_dir.name[-4:-2]}-{latest_dir.name[-2:]}"
        )
        cache_key = (hospital_id, model_version, training_end_date.isoformat())
        cached = self._bundle_cache.get(cache_key)
        if cached is not None:
            return cached
        with self._bundle_lock:
            cached = self._bundle_cache.get(cache_key)
            if cached is not None:
                return cached
            return self._cache_bundle(_load_model_bundle(hospital_id))

    def _train_bundle(self, request: TrainingRequest) -> ModelBundle:
        train_request(
            request, dsn=self._dsn, base_dir="model", device=resolve_device_name()
        )
        return self._cache_bundle(_load_model_bundle(request.hospital_id))

    def _ensure_bundle_ready(
        self,
        hospital_id: str,
        prediction_start_date: date,
        live_drug_ids: list[str],
    ) -> tuple[ModelBundle, bool]:
        retrained = False
        try:
            bundle = self._get_bundle(hospital_id)
        except FileNotFoundError:
            training_request = build_training_request_for_prediction_start(
                hospital_id=hospital_id,
                model_version=os.getenv("MODEL_VERSION", ""),
                prediction_start_date=prediction_start_date,
                retrain_reason=RetrainReason.BACKFILL_INITIAL_OR_AGE_GUARD,
            )
            return self._train_bundle(training_request), True

        decision = should_trigger_retraining(
            bundle_training_end_date=bundle.training_end_date,
            request_prediction_start_date=prediction_start_date,
            live_drug_ids=live_drug_ids,
            trained_drug_ids=bundle.target_drug_ids,
            horizon=int(bundle.s11.cfg.horizon),
        )
        if decision.trigger:
            training_request = build_training_request_for_prediction_start(
                hospital_id=hospital_id,
                model_version=bundle.model_version,
                prediction_start_date=prediction_start_date,
                retrain_reason=decision.reason
                or RetrainReason.BACKFILL_INITIAL_OR_AGE_GUARD,
                unseen_drug_ids=decision.unseen_drug_ids,
            )
            bundle = self._train_bundle(training_request)
            retrained = True
        return bundle, retrained

    def _load_or_compute_prediction_bands(
        self,
        bundle: ModelBundle,
    ) -> dict[str, float]:
        if bundle.prediction_bands:
            return bundle.prediction_bands
        manifest = bundle.training_manifest
        repository = TrainingDataRepository(self._dsn)
        y_raw = repository.fetch_y_window(
            bundle.hospital_id,
            date.fromisoformat(str(manifest["training_start_date"])),
            date.fromisoformat(str(manifest["training_end_date"])),
        )
        y_frame = coerce_y_frame(y_raw)
        raw_pivot = y_frame.pivot_table(
            index="date_str",
            columns="drug_id",
            values="flow",
            aggfunc="sum",
            fill_value=0.0,
        )
        raw_pivot = raw_pivot.reindex(
            columns=bundle.target_drug_ids, fill_value=0.0
        ).sort_index()
        return compute_prediction_bands(
            raw_pivot,
            quantile=float(bundle.s11.cfg.pred_guardrail_quantile),
            multiplier=float(bundle.s11.cfg.pred_guardrail_multiplier),
            min_upper=float(bundle.s11.cfg.pred_guardrail_min_upper),
        )

    @bentoml.api
    def predict(self, request: PredictionRequest) -> PredictionResponse:
        horizon = 14
        retrained = False
        try:
            provisional_x = self.repository.fetch_x_history(
                request.hospital_id,
                request.prediction_start_date,
                X_COLUMNS,
            )
            x_history_seed = coerce_x_frame(provisional_x, X_COLUMNS)
            provisional_y = self.repository.fetch_y_history(
                request.hospital_id,
                request.prediction_start_date,
            )
            y_history_seed = _coerce_y_history(provisional_y)
            live_drug_ids = (
                y_history_seed["drug_id"].astype(str).tolist()
                if not y_history_seed.empty
                else []
            )

            bundle, retrained = self._ensure_bundle_ready(
                request.hospital_id,
                request.prediction_start_date,
                live_drug_ids,
            )
            horizon = int(bundle.s11.cfg.horizon)

            x_history_raw = self.repository.fetch_x_history(
                request.hospital_id,
                request.prediction_start_date,
                bundle.x_columns,
            )
            y_history_raw = self.repository.fetch_y_history(
                request.hospital_id,
                request.prediction_start_date,
            )
            x_history = _coerce_x_history(x_history_raw, bundle.x_columns)
            y_history = _coerce_y_history(y_history_raw)
            expected_dates = pd.DatetimeIndex(
                x_history["date_str"].sort_values().drop_duplicates()
            )
            y_pivot, _live_drug_ids = _pivot_y_history(
                y_history,
                bundle.target_drug_ids,
                expected_dates=expected_dates,
            )

            dyn_p = int(bundle.s11.cfg.dyn_p)
            if int(bundle.s04.cfg.dyn_p) != dyn_p:
                raise ValueError("Model dyn_p mismatch between S11 and S04 artifacts.")
            if len(bundle.target_drug_ids) != int(bundle.s11._supply_dim or 0):
                raise ValueError(
                    "S11 target dimension does not match target_drug_ids metadata."
                )
            if len(bundle.target_drug_ids) != int(bundle.s04._supply_dim or 0):
                raise ValueError(
                    "S04 target dimension does not match target_drug_ids metadata."
                )

            x_recent, y_recent = _build_recent_context(
                x_history,
                y_pivot,
                bundle.x_columns,
                dyn_p,
            )
            if x_recent.shape[1] != len(bundle.x_columns):
                raise ValueError(
                    "X feature dimension does not match x_columns metadata."
                )

            s11_pred = bundle.s11.predict(x_recent, y_recent=y_recent).astype(
                np.float32
            )
            s04_pred = bundle.s04.predict(x_recent, y_recent=y_recent).astype(
                np.float32
            )
            point_forecast = ((S11_WEIGHT * s11_pred) + (S04_WEIGHT * s04_pred)).astype(
                np.float32
            )
            prediction_bands = self._load_or_compute_prediction_bands(bundle)
            rows = _build_inventory_rows(
                request.hospital_id,
                request.prediction_start_date,
                bundle.target_drug_ids,
                point_forecast,
                prediction_bands,
            )
            self.repository.replace_prediction_rows(
                request.hospital_id,
                request.prediction_start_date,
                _period_end(request.prediction_start_date, horizon),
                rows,
            )
            message = (
                "Model retrained, predictions generated, and inventory updated."
                if retrained
                else "Predictions generated and inventory updated."
            )
            return _build_summary(
                request.prediction_start_date,
                horizon,
                completed=True,
                retrained=retrained,
                message=message,
            )
        except Exception as exc:
            LOGGER.exception("Prediction request failed")
            return _build_summary(
                request.prediction_start_date,
                horizon,
                completed=False,
                retrained=retrained,
                message=str(exc),
            )

    @bentoml.api
    def healthz(self) -> HealthResponse:
        try:
            self.repository.ping()
        except Exception as exc:  # pragma: no cover
            raise HTTPException(
                status_code=503, detail=f"database unavailable: {exc}"
            ) from exc
        return HealthResponse(
            status="ok",
            model_version=os.getenv("MODEL_VERSION", ""),
            device=resolve_device_name(),
        )


svc = LAVAREnsembleService
