from __future__ import annotations

import argparse
import json
import os
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

from lavar.scheduling import build_backfill_training_requests
from lavar.training_runtime import (
    build_training_bundle_dir,
    resolve_device_name,
    train_request,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Backfill missing hospital model bundles in chronological order.",
    )
    parser.add_argument("hospital_id")
    parser.add_argument("model_version")
    parser.add_argument("last_available_date", help="YYYY-MM-DD")
    parser.add_argument(
        "--base-dir",
        default="model",
        help="Base model output directory.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print missing requests without training.",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()

    database_url = os.getenv("DATABASE_URL")
    if not database_url and not args.dry_run:
        raise RuntimeError("DATABASE_URL is required")

    requests = build_backfill_training_requests(
        hospital_id=args.hospital_id,
        model_version=args.model_version,
        last_available_date=date.fromisoformat(args.last_available_date),
    )
    base_dir = Path(args.base_dir)

    missing_requests = []
    for request in requests:
        version_dir = build_training_bundle_dir(
            request.hospital_id,
            request.model_version,
            request.training_end_date,
            base_dir=base_dir,
        )
        if not version_dir.exists():
            missing_requests.append((request, version_dir))

    if args.dry_run:
        print(
            json.dumps(
                [
                    {
                        **request.model_dump(mode="json"),
                        "output_dir": str(version_dir),
                    }
                    for request, version_dir in missing_requests
                ],
                indent=2,
            )
        )
        return

    device = resolve_device_name()
    trained = []
    for request, version_dir in missing_requests:
        out_dir, _x_aligned, _y_aligned, _target_drug_ids = train_request(
            request=request,
            dsn=database_url,
            base_dir=base_dir,
            device=device,
        )
        trained.append(
            {
                **request.model_dump(mode="json"),
                "output_dir": str(out_dir),
            }
        )

    print(json.dumps(trained, indent=2))


if __name__ == "__main__":
    main()
