# HOW TO RUN

## 1) Start BentoML service

Install dependencies and run the local server.

```bash
uv sync
export DATABASE_URL="postgresql://postgres:postgres@localhost:5432/hecon"
export MODEL_VERSION="1.0.0"
export DEVICE="cpu"  # optional: cpu/cuda/mps
uv run bentoml serve service:LAVAREnsembleService --reload
```

## 2) Health check

```bash
curl -X POST http://localhost:3000/healthz
```

Expected shape:

```json
{"status":"ok","model_version":"1.0.0","device":"cpu"}
```

## 3) Single prediction request (Monday start)

`prediction_start_date` should be a Monday for weekly cadence.

```bash
curl -X POST http://localhost:3000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "request": {
      "hospital_id": "HOSP0001",
      "prediction_start_date": "2020-01-06"
    }
  }'
```

Example response:

```json
{"predicted_period_start":"2020-01-06","predicted_period_end":"2020-01-19","completed":true,"retrained":false,"message":"Predictions generated and inventory updated."}
```

## 4) Monday backfill execution

Backfill sends one `POST /predict` per Monday up to `last_available_date` (inclusive).

```bash
python generate_training_requests.py HOSP0001 1.0.0 2024-12-01 --execute
```

Notes:

- Without `--execute`, the script prints equivalent `curl` commands only.
- With `--execute`, each loop prints: `prediction_start_date | execution_time | status | completed | retrained | message`.
- Long durations usually happen on loops where `retrained=True`.

### Example backfill log

```text
2020-01-06 | 1312.3ms | status=200 | completed=True | retrained=False | message=Predictions generated and inventory updated.
2020-01-13 | 1009.8ms | status=200 | completed=True | retrained=False | message=Predictions generated and inventory updated.
2020-01-20 | 13774.2ms | status=200 | completed=True | retrained=True | message=Model retrained, predictions generated, and inventory updated.
2020-01-27 | 2466.0ms | status=200 | completed=True | retrained=False | message=Predictions generated and inventory updated.
2020-02-03 | 967.5ms | status=200 | completed=True | retrained=False | message=Predictions generated and inventory updated.
2020-02-10 | 12193.3ms | status=200 | completed=True | retrained=True | message=Model retrained, predictions generated, and inventory updated.
2020-02-17 | 2227.1ms | status=200 | completed=True | retrained=False | message=Predictions generated and inventory updated.
2020-02-24 | 979.4ms | status=200 | completed=True | retrained=False | message=Predictions generated and inventory updated.
2020-03-02 | 979.6ms | status=200 | completed=True | retrained=False | message=Predictions generated and inventory updated.
2020-03-09 | 967.7ms | status=200 | completed=True | retrained=False | message=Predictions generated and inventory updated.
2020-03-16 | 1006.7ms | status=200 | completed=True | retrained=False | message=Predictions generated and inventory updated.
2020-03-23 | 987.1ms | status=200 | completed=True | retrained=False | message=Predictions generated and inventory updated.
2020-03-30 | 973.3ms | status=200 | completed=True | retrained=False | message=Predictions generated and inventory updated.
2020-04-06 | 1003.7ms | status=200 | completed=True | retrained=False | message=Predictions generated and inventory updated.
2020-04-13 | 994.0ms | status=200 | completed=True | retrained=False | message=Predictions generated and inventory updated.
2020-04-20 | 1004.1ms | status=200 | completed=True | retrained=False | message=Predictions generated and inventory updated.
2020-04-27 | 18698.8ms | status=200 | completed=True | retrained=True | message=Model retrained, predictions generated, and inventory updated.
2020-05-04 | 2618.4ms | status=200 | completed=True | retrained=False | message=Predictions generated and inventory updated.
2020-05-11 | 1102.0ms | status=200 | completed=True | retrained=False | message=Predictions generated and inventory updated.
2020-05-18 | 1079.6ms | status=200 | completed=True | retrained=False | message=Predictions generated and inventory updated.
2020-05-25 | 1100.5ms | status=200 | completed=True | retrained=False | message=Predictions generated and inventory updated.
2020-06-01 | 1146.8ms | status=200 | completed=True | retrained=False | message=Predictions generated and inventory updated.
2020-06-08 | 1111.0ms | status=200 | completed=True | retrained=False | message=Predictions generated and inventory updated.
2020-06-15 | 1107.7ms | status=200 | completed=True | retrained=False | message=Predictions generated and inventory updated.
2020-06-22 | 1104.5ms | status=200 | completed=True | retrained=False | message=Predictions generated and inventory updated.
2020-06-29 | 1130.8ms | status=200 | completed=True | retrained=False | message=Predictions generated and inventory updated.
2020-07-06 | 1111.2ms | status=200 | completed=True | retrained=False | message=Predictions generated and inventory updated.
2020-07-13 | 22326.9ms | status=200 | completed=True | retrained=True | message=Model retrained, predictions generated, and inventory updated.
2020-07-20 | 23189.7ms | status=200 | completed=True | retrained=True | message=Model retrained, predictions generated, and inventory updated.
2020-07-27 | 22277.0ms | status=200 | completed=True | retrained=True | message=Model retrained, predictions generated, and inventory updated.
2020-08-03 | 21020.0ms | status=200 | completed=True | retrained=True | message=Model retrained, predictions generated, and inventory updated.
2020-08-10 | 20302.8ms | status=200 | completed=True | retrained=True | message=Model retrained, predictions generated, and inventory updated.
2020-08-17 | 22924.0ms | status=200 | completed=True | retrained=True | message=Model retrained, predictions generated, and inventory updated.
2020-08-24 | 20386.3ms | status=200 | completed=True | retrained=True | message=Model retrained, predictions generated, and inventory updated.
2020-08-31 | 23473.4ms | status=200 | completed=True | retrained=True | message=Model retrained, predictions generated, and inventory updated.
2020-09-07 | 17271.9ms | status=200 | completed=True | retrained=True | message=Model retrained, predictions generated, and inventory updated.
2020-09-14 | 13949.2ms | status=200 | completed=True | retrained=True | message=Model retrained, predictions generated, and inventory updated.
2020-09-21 | 15302.4ms | status=200 | completed=True | retrained=True | message=Model retrained, predictions generated, and inventory updated.
2020-09-28 | 13866.2ms | status=200 | completed=True | retrained=True | message=Model retrained, predictions generated, and inventory updated.
2020-10-05 | 25849.7ms | status=200 | completed=True | retrained=True | message=Model retrained, predictions generated, and inventory updated.
```

## 5) BentoML data delivery flow

```mermaid
flowchart LR
    U[User] -->|POST /predict| S[BentoML service - service.py]
    G[generate_training_requests.py --execute (optional)] -->|weekly Monday calls| S

    S -->|read X history| X[(hospital_model_x)]
    S -->|read y actual history| Y[(inventory: actual)]
    S -->|load latest bundle| M[(model/<hospital>/<version-date>/)]

    S --> D{Need retraining?}
    D -->|yes| T[train_request]
    T -->|fetch train window| X
    T -->|fetch train window| Y
    T -->|save artifacts| M
    T --> I[Run S11+S04 inference]
    D -->|no| I

    I --> W[Delete+insert prediction rows]
    W --> P[(inventory: prediction, upper, lower)]

    S -->|summary JSON\ncompleted/retrained/message| U
```

Outcome:

- Prediction outputs are persisted in the database (`inventory`).
- The user receives a summary response immediately for each request.

## Docker Compose (Deploy)

TBD
