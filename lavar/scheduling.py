from __future__ import annotations

from datetime import date, timedelta
from enum import StrEnum
from typing import Iterable, Sequence

from pydantic import BaseModel, Field, model_validator


MONDAY = 0
SUNDAY = 6
DEFAULT_TRAIN_DAYS = 365 * 2
DEFAULT_HORIZON = 14
DEFAULT_MAX_MODEL_AGE_DAYS = 89
DEFAULT_DATA_START = date(2018, 1, 1)


class RetrainReason(StrEnum):
    BACKFILL_INITIAL_OR_AGE_GUARD = "backfill_initial_or_age_guard"
    AGE_GUARD = "age_guard"
    NEW_DRUG_IDS = "new_drug_ids"
    PERFORMANCE_GUARD = "performance_guard"


class TrainingRequest(BaseModel):
    hospital_id: str = Field(min_length=1)
    model_version: str = Field(min_length=1)
    training_start_date: date
    training_end_date: date
    prediction_start_date: date
    retrain_reason: RetrainReason
    unseen_drug_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_dates(self) -> "TrainingRequest":
        if self.training_end_date + timedelta(days=1) != self.prediction_start_date:
            raise ValueError(
                "prediction_start_date must be the day after training_end_date."
            )
        if self.training_end_date.weekday() != SUNDAY:
            raise ValueError("training_end_date must be a Sunday.")
        if self.prediction_start_date.weekday() != MONDAY:
            raise ValueError("prediction_start_date must be a Monday.")
        if self.training_start_date > self.training_end_date:
            raise ValueError(
                "training_start_date must be on or before training_end_date."
            )
        return self


class RetrainingDecision(BaseModel):
    trigger: bool
    reason: RetrainReason | None = None
    unseen_drug_ids: list[str] = Field(default_factory=list)
    note: str | None = None


def build_training_request_for_prediction_start(
    hospital_id: str,
    model_version: str,
    prediction_start_date: date,
    retrain_reason: RetrainReason = RetrainReason.BACKFILL_INITIAL_OR_AGE_GUARD,
    unseen_drug_ids: Sequence[str] | None = None,
    train_days: int = DEFAULT_TRAIN_DAYS,
) -> TrainingRequest:
    training_end_date = previous_sunday(prediction_start_date - timedelta(days=1))
    effective_prediction_start = training_end_date + timedelta(days=1)
    training_start_date = training_end_date - timedelta(days=train_days - 1)
    return TrainingRequest(
        hospital_id=hospital_id,
        model_version=model_version,
        training_start_date=training_start_date,
        training_end_date=training_end_date,
        prediction_start_date=effective_prediction_start,
        retrain_reason=retrain_reason,
        unseen_drug_ids=list(unseen_drug_ids or []),
    )


def is_monday(value: date) -> bool:
    return value.weekday() == MONDAY


def is_sunday(value: date) -> bool:
    return value.weekday() == SUNDAY


def next_monday_on_or_after(value: date) -> date:
    while value.weekday() != MONDAY:
        value += timedelta(days=1)
    return value


def previous_sunday(value: date) -> date:
    while value.weekday() != SUNDAY:
        value -= timedelta(days=1)
    return value


def first_prediction_start(
    data_start_date: date = DEFAULT_DATA_START,
    train_days: int = DEFAULT_TRAIN_DAYS,
) -> date:
    return next_monday_on_or_after(data_start_date + timedelta(days=train_days))


def training_window_for_prediction_start(
    prediction_start_date: date,
    train_days: int = DEFAULT_TRAIN_DAYS,
) -> tuple[date, date]:
    if not is_monday(prediction_start_date):
        raise ValueError("prediction_start_date must be a Monday.")

    training_end_date = prediction_start_date - timedelta(days=1)
    training_start_date = training_end_date - timedelta(days=train_days - 1)
    return training_start_date, training_end_date


def monday_cycle_requires_retrain(
    training_end_date: date,
    monday_prediction_start: date,
    horizon: int = DEFAULT_HORIZON,
    max_model_age_days: int = DEFAULT_MAX_MODEL_AGE_DAYS,
) -> bool:
    if not is_monday(monday_prediction_start):
        raise ValueError("monday_prediction_start must be a Monday.")

    forecast_end = monday_prediction_start + timedelta(days=horizon - 1)
    allowed_end = training_end_date + timedelta(days=max_model_age_days)
    return forecast_end > allowed_end


def next_retrain_monday(
    training_end_date: date,
    horizon: int = DEFAULT_HORIZON,
    max_model_age_days: int = DEFAULT_MAX_MODEL_AGE_DAYS,
) -> date:
    monday_start = training_end_date + timedelta(days=1)
    if not is_monday(monday_start):
        raise ValueError("training_end_date must be a Sunday.")

    while True:
        if monday_cycle_requires_retrain(
            training_end_date,
            monday_start,
            horizon=horizon,
            max_model_age_days=max_model_age_days,
        ):
            return monday_start
        monday_start += timedelta(days=7)


def build_backfill_training_requests(
    hospital_id: str,
    model_version: str,
    last_available_date: date,
    data_start_date: date = DEFAULT_DATA_START,
    train_days: int = DEFAULT_TRAIN_DAYS,
    horizon: int = DEFAULT_HORIZON,
    max_model_age_days: int = DEFAULT_MAX_MODEL_AGE_DAYS,
) -> list[TrainingRequest]:
    if not hospital_id:
        raise ValueError("hospital_id is required.")
    if not model_version:
        raise ValueError("model_version is required.")
    if last_available_date < data_start_date:
        return []

    requests: list[TrainingRequest] = []
    prediction_start_date = first_prediction_start(
        data_start_date=data_start_date,
        train_days=train_days,
    )

    while True:
        training_start_date, training_end_date = training_window_for_prediction_start(
            prediction_start_date,
            train_days=train_days,
        )
        if training_start_date < data_start_date:
            prediction_start_date += timedelta(days=7)
            continue
        if training_end_date > last_available_date:
            break

        requests.append(
            TrainingRequest(
                hospital_id=hospital_id,
                model_version=model_version,
                training_start_date=training_start_date,
                training_end_date=training_end_date,
                prediction_start_date=prediction_start_date,
                retrain_reason=RetrainReason.BACKFILL_INITIAL_OR_AGE_GUARD,
            )
        )

        prediction_start_date = next_retrain_monday(
            training_end_date,
            horizon=horizon,
            max_model_age_days=max_model_age_days,
        )

    return requests


def should_trigger_retraining(
    bundle_training_end_date: date,
    request_prediction_start_date: date,
    live_drug_ids: Iterable[str],
    trained_drug_ids: Sequence[str],
    horizon: int = DEFAULT_HORIZON,
    max_model_age_days: int = DEFAULT_MAX_MODEL_AGE_DAYS,
) -> RetrainingDecision:
    unseen_drug_ids = sorted(set(live_drug_ids).difference(trained_drug_ids))
    if unseen_drug_ids:
        return RetrainingDecision(
            trigger=True,
            reason=RetrainReason.NEW_DRUG_IDS,
            unseen_drug_ids=unseen_drug_ids,
        )

    if not is_monday(request_prediction_start_date):
        return RetrainingDecision(
            trigger=False,
            note="non_monday_requests_do_not_define_retraining_cadence",
        )

    if monday_cycle_requires_retrain(
        bundle_training_end_date,
        request_prediction_start_date,
        horizon=horizon,
        max_model_age_days=max_model_age_days,
    ):
        return RetrainingDecision(
            trigger=True,
            reason=RetrainReason.AGE_GUARD,
        )

    return RetrainingDecision(trigger=False)
