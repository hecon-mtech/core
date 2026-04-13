from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv

from lavar.scheduling import TrainingRequest
from lavar.training_runtime import (
    resolve_device_name,
    train_request,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train S04 and S11 for one request.")
    parser.add_argument("--request-file", help="Path to a TrainingRequest JSON file.")
    parser.add_argument("--hospital-id")
    parser.add_argument("--model-version")
    parser.add_argument("--training-start-date")
    parser.add_argument("--training-end-date")
    parser.add_argument("--prediction-start-date")
    parser.add_argument(
        "--retrain-reason",
        default="backfill_initial_or_age_guard",
    )
    parser.add_argument(
        "--base-dir",
        default="model",
        help="Base output directory for trained bundles.",
    )
    return parser.parse_args()


def load_request(args: argparse.Namespace) -> TrainingRequest:
    if args.request_file:
        payload = json.loads(Path(args.request_file).read_text(encoding="utf-8"))
        return TrainingRequest.model_validate(payload)

    required = {
        "hospital_id": args.hospital_id,
        "model_version": args.model_version,
        "training_start_date": args.training_start_date,
        "training_end_date": args.training_end_date,
        "prediction_start_date": args.prediction_start_date,
    }
    missing = [name for name, value in required.items() if not value]
    if missing:
        raise ValueError(f"Missing required CLI arguments: {missing}")

    return TrainingRequest.model_validate(
        {
            **required,
            "retrain_reason": args.retrain_reason,
        }
    )


def main() -> None:
    load_dotenv()
    args = parse_args()
    request = load_request(args)

    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise RuntimeError("DATABASE_URL is required")

    version_dir, x_aligned, _y_aligned, target_drug_ids = train_request(
        request=request,
        dsn=database_url,
        base_dir=args.base_dir,
        device=resolve_device_name(),
    )

    print(
        json.dumps(
            {
                "hospital_id": request.hospital_id,
                "model_version": request.model_version,
                "training_end_date": request.training_end_date.isoformat(),
                "output_dir": str(version_dir),
                "target_dim": len(target_drug_ids),
                "x_dim": len(x_aligned.columns),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
