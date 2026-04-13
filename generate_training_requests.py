from __future__ import annotations

import argparse
import json
from datetime import date

from dotenv import load_dotenv

from lavar.scheduling import (
    DEFAULT_DATA_START,
    DEFAULT_HORIZON,
    DEFAULT_MAX_MODEL_AGE_DAYS,
    DEFAULT_TRAIN_DAYS,
    build_backfill_training_requests,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Monday-snapped backfill training requests.",
    )
    parser.add_argument("hospital_id", help="Hospital identifier, e.g. HOSP0001")
    parser.add_argument("model_version", help="Model version, e.g. 1.0.0")
    parser.add_argument(
        "last_available_date",
        help="Last available training date in YYYY-MM-DD format.",
    )
    parser.add_argument(
        "--data-start-date",
        default=DEFAULT_DATA_START.isoformat(),
        help="Historical data start date in YYYY-MM-DD format.",
    )
    parser.add_argument(
        "--train-days",
        type=int,
        default=DEFAULT_TRAIN_DAYS,
        help="Training window length in days.",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=DEFAULT_HORIZON,
        help="Forecast horizon in days.",
    )
    parser.add_argument(
        "--max-model-age-days",
        type=int,
        default=DEFAULT_MAX_MODEL_AGE_DAYS,
        help="Inclusive max model age used by the Monday guard.",
    )
    return parser.parse_args()


def parse_iso_date(value: str) -> date:
    return date.fromisoformat(value)


def main() -> None:
    load_dotenv()
    args = parse_args()

    requests = build_backfill_training_requests(
        hospital_id=args.hospital_id,
        model_version=args.model_version,
        last_available_date=parse_iso_date(args.last_available_date),
        data_start_date=parse_iso_date(args.data_start_date),
        train_days=args.train_days,
        horizon=args.horizon,
        max_model_age_days=args.max_model_age_days,
    )
    payload = [request.model_dump(mode="json") for request in requests]
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
