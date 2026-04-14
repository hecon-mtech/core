from __future__ import annotations

import argparse
import json
from datetime import date, timedelta
from time import perf_counter
from urllib import error, request

try:
    from lavar.scheduling import (
        DEFAULT_DATA_START,
        DEFAULT_TRAIN_DAYS,
        first_prediction_start,
        next_monday_on_or_after,
    )
except Exception:
    DEFAULT_DATA_START = date(2018, 1, 1)
    DEFAULT_TRAIN_DAYS = 365 * 2

    def next_monday_on_or_after(value: date) -> date:
        while value.weekday() != 0:
            value += timedelta(days=1)
        return value

    def first_prediction_start(
        data_start_date: date = DEFAULT_DATA_START,
        train_days: int = DEFAULT_TRAIN_DAYS,
    ) -> date:
        return next_monday_on_or_after(data_start_date + timedelta(days=train_days))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate weekly Monday /predict requests or execute them "
            "against the service."
        ),
    )
    parser.add_argument("hospital_id", help="Hospital identifier, e.g. HOSP0001")
    parser.add_argument(
        "model_version",
        help=(
            "Model version label (kept for CLI compatibility; not sent to /predict)."
        ),
    )
    parser.add_argument(
        "last_available_date",
        help=(
            "Last date (inclusive) to generate Monday prediction requests in "
            "YYYY-MM-DD format."
        ),
    )
    parser.add_argument(
        "--prediction-start-date",
        default=None,
        help=(
            "First prediction_start_date in YYYY-MM-DD format. If omitted, uses "
            "the first Monday implied by data-start-date and train-days."
        ),
    )
    parser.add_argument(
        "--data-start-date",
        default=DEFAULT_DATA_START.isoformat(),
        help=(
            "Historical data start date in YYYY-MM-DD format used only when "
            "prediction-start-date is omitted."
        ),
    )
    parser.add_argument(
        "--train-days",
        type=int,
        default=DEFAULT_TRAIN_DAYS,
        help=(
            "Training window length in days used only when prediction-start-date "
            "is omitted."
        ),
    )
    parser.add_argument(
        "--base-url",
        default="http://localhost:3000/predict",
        help="Predict endpoint URL.",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=30.0,
        help="HTTP timeout for each request in seconds.",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Send requests instead of printing curl commands.",
    )
    return parser.parse_args()


def parse_iso_date(value: str) -> date:
    return date.fromisoformat(value)


def start_monday(args: argparse.Namespace) -> date:
    if args.prediction_start_date:
        seed = parse_iso_date(args.prediction_start_date)
    else:
        seed = first_prediction_start(
            data_start_date=parse_iso_date(args.data_start_date),
            train_days=args.train_days,
        )
    return next_monday_on_or_after(seed)


def monday_dates(start_date: date, end_date: date) -> list[date]:
    if start_date > end_date:
        return []
    values: list[date] = []
    current = next_monday_on_or_after(start_date)
    while current <= end_date:
        values.append(current)
        current += timedelta(days=7)
    return values


def build_request_body(
    hospital_id: str, prediction_start_date: date
) -> dict[str, object]:
    return {
        "request": {
            "hospital_id": hospital_id,
            "prediction_start_date": prediction_start_date.isoformat(),
        }
    }


def build_curl_command(base_url: str, body: dict[str, object]) -> str:
    return (
        f"curl -X POST {base_url} \\\n"
        '  -H "Content-Type: application/json" \\\n'
        f"  -d '{json.dumps(body, indent=2)}'"
    )


def compact(value: str, max_len: int = 140) -> str:
    one_line = " ".join(value.split())
    if len(one_line) <= max_len:
        return one_line
    return one_line[: max_len - 1] + "..."


def post_prediction(
    base_url: str,
    body: dict[str, object],
    timeout_seconds: float,
) -> tuple[float, int | None, dict[str, object] | None, str | None]:
    payload_bytes = json.dumps(body).encode("utf-8")
    req = request.Request(
        base_url,
        data=payload_bytes,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    started = perf_counter()
    try:
        with request.urlopen(req, timeout=timeout_seconds) as response:
            status = int(response.status)
            raw_text = response.read().decode("utf-8", errors="replace")
    except error.HTTPError as exc:
        status = int(exc.code)
        raw_text = exc.read().decode("utf-8", errors="replace")
    except TimeoutError:
        elapsed_ms = (perf_counter() - started) * 1000.0
        return elapsed_ms, None, None, "network_error: timed out"
    except error.URLError as exc:
        elapsed_ms = (perf_counter() - started) * 1000.0
        return elapsed_ms, None, None, f"network_error: {exc.reason}"

    elapsed_ms = (perf_counter() - started) * 1000.0
    if not raw_text:
        return elapsed_ms, status, None, "empty_response"

    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError:
        return elapsed_ms, status, None, compact(raw_text)

    if isinstance(parsed, dict):
        return elapsed_ms, status, parsed, None
    return elapsed_ms, status, None, "response_json_not_object"


def main() -> None:
    args = parse_args()
    _ = args.model_version

    end_date = parse_iso_date(args.last_available_date)
    first_monday = start_monday(args)
    dates = monday_dates(first_monday, end_date)

    if not dates:
        print("[]")
        return

    if not args.execute:
        for index, prediction_start in enumerate(dates):
            body = build_request_body(args.hospital_id, prediction_start)
            print(build_curl_command(args.base_url, body))
            if index < len(dates) - 1:
                print()
        return

    total = len(dates)
    success = 0
    failed = 0

    for prediction_start in dates:
        body = build_request_body(args.hospital_id, prediction_start)
        elapsed_ms, status, payload, parse_error = post_prediction(
            args.base_url,
            body,
            args.timeout_seconds,
        )

        completed = None
        retrained = None
        message: str | None = None
        if payload is not None:
            completed = payload.get("completed")
            retrained = payload.get("retrained")
            raw_message = payload.get("message")
            if raw_message is not None:
                message = str(raw_message)
        if parse_error and message is None:
            message = parse_error
        if message is None:
            message = "no_message"

        ok = status is not None and 200 <= status < 300 and completed is True
        if ok:
            success += 1
        else:
            failed += 1

        print(
            (
                f"{prediction_start.isoformat()} | "
                f"{elapsed_ms:.1f}ms | "
                f"status={status if status is not None else 'ERR'} | "
                f"completed={completed if completed is not None else 'n/a'} | "
                f"retrained={retrained if retrained is not None else 'n/a'} | "
                f"message={compact(message)}"
            )
        )

    print(
        f"Done: total={total} success={success} failed={failed} "
        f"start={dates[0].isoformat()} end={dates[-1].isoformat()}"
    )


if __name__ == "__main__":
    main()
