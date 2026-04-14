# API Specification

## Overview

This service is a BentoML HTTP service for hospital-specific LAVAR ensemble forecasting.

The service:

- accepts a `hospital_id` and `prediction_start_date`
- automatically trains a hospital model bundle when required
- writes prediction outputs into the `inventory` table
- returns only execution summary metadata to the caller

Base URL for local development:

```text
http://localhost:3000
```

## Transport

- Protocol: HTTP/1.1
- Content type for requests: `application/json`
- Content type for responses: `application/json`

## Environment

Required environment variables:

- `DATABASE_URL`
- `MODEL_VERSION`

Optional environment variables:

- `DEVICE`

Examples:

```env
DATABASE_URL=postgresql://postgres:postgres@localhost:5432/hecon
MODEL_VERSION=1.0.0
DEVICE=mps
```

## Service Endpoints

### `POST /predict`

Primary forecasting endpoint.

This endpoint may:

- load an existing hospital bundle
- trigger in-process retraining
- run inference
- delete prior prediction rows for the target period
- insert new prediction rows into `inventory`

It does not return the forecast matrix.

### `POST /healthz`

Application health endpoint.

Returns service-level status plus the active `MODEL_VERSION` and resolved device.

### `GET /readyz`

Infrastructure readiness endpoint exposed by BentoML.

### `GET /livez`

Infrastructure liveness endpoint exposed by BentoML.

## Request Payload: `POST /predict`

### Bento Request Envelope

Because the BentoML API is currently defined with a single named argument, the HTTP
payload is wrapped under `request`.

Top-level JSON shape:

```json
{
  "request": {
    "hospital_id": "HOSP0001",
    "prediction_start_date": "2020-01-06"
  }
}
```

### Request Body Fields

#### `request.hospital_id`

- Type: `string`
- Required: yes
- Minimum length: `1`
- Example: `"HOSP0001"`

Meaning:

- target hospital for model resolution, training, inference, and DB writes

Used for:

- reading `X` from `hospital_model_x`
- reading `y` from `inventory` actuals
- resolving model bundles under `model/<hospital_id>/...`
- writing prediction rows back into `inventory`

#### `request.prediction_start_date`

- Type: `string`
- Format: ISO date `YYYY-MM-DD`
- Required: yes
- Example: `"2020-01-06"`

Meaning:

- first date in the forecast period

Runtime meaning:

- history uses rows with `date_str < prediction_start_date`
- the forecast period starts on `prediction_start_date`

Training snap rule:

- if retraining is needed, training snaps to the previous Sunday before this date

## Response Payload: `POST /predict`

The endpoint always returns a summary payload, including failure cases handled by the
service.

### Response Body Fields

#### `predicted_period_start`

- Type: `string`
- Format: ISO date `YYYY-MM-DD`
- Meaning: the requested forecast start date

#### `predicted_period_end`

- Type: `string`
- Format: ISO date `YYYY-MM-DD`
- Meaning: last date in the forecast period

Computation:

- `predicted_period_end = predicted_period_start + horizon - 1`
- current `horizon = 14`

#### `completed`

- Type: `boolean`
- Meaning: whether the full operation completed successfully

`true` means all of the following succeeded:

- any required retraining
- bundle loading
- inference
- prediction row replacement in `inventory`

`false` means one or more of those stages failed.

#### `retrained`

- Type: `boolean`
- Meaning: whether the request caused the service to train a new hospital bundle

`true` when:

- no prior bundle existed, or
- a retraining trigger fired and the new training completed successfully

`false` when:

- an existing bundle was reused, or
- retraining did not complete successfully

#### `message`

- Type: `string`
- Meaning: summary of the result

Typical success messages:

- `"Predictions generated and inventory updated."`
- `"Model retrained, predictions generated, and inventory updated."`

Typical failure messages:

- training failure details
- data alignment errors
- database write errors
- artifact load errors

### Success Example

```json
{
  "predicted_period_start": "2020-01-06",
  "predicted_period_end": "2020-01-19",
  "completed": true,
  "retrained": true,
  "message": "Model retrained, predictions generated, and inventory updated."
}
```

### Failure Example

```json
{
  "predicted_period_start": "2020-01-06",
  "predicted_period_end": "2020-01-19",
  "completed": false,
  "retrained": false,
  "message": "Aligned training data does not cover the full daily window."
}
```

## Response Payload: `POST /healthz`

### Response Body Fields

#### `status`

- Type: `string`
- Expected success value: `"ok"`

#### `model_version`

- Type: `string`
- Meaning: current environment-selected `MODEL_VERSION`

#### `device`

- Type: `string`
- Meaning: resolved PyTorch device used by the service runtime
- Common values:
  - `"cpu"`
  - `"cuda"`
  - `"mps"`

### Example

```json
{
  "status": "ok",
  "model_version": "1.0.0",
  "device": "mps"
}
```

## Forecasting Runtime Semantics

### History Window

For an input `prediction_start_date = D`:

- `X` history uses `date_str < D`
- `y` history uses `date_str < D` and `type_ = 'actual'`

### Forecast Window

- `predicted_period_start = D`
- `predicted_period_end = D + 13 days`

### Context Length

- `dyn_p = 7`

The service uses the latest aligned `7` rows before `prediction_start_date`.

### Consecutive Date Requirement

The final `dyn_p` context must be consecutive calendar days.

If the final context contains date gaps, the request fails.

## Auto-Training Semantics

### When Auto-Training Runs

The service trains automatically when:

1. no hospital bundle exists for the active `MODEL_VERSION`
2. unseen live `drug_id` values appear in the target history
3. the Monday-snapped age guard requires retraining

### Training Window Derivation

Given the request `prediction_start_date`:

- `training_end_date = previous Sunday before prediction_start_date`
- `training_start_date = training_end_date - 729 days`

This produces an exact `730`-day training window.

### Stored Bundle Path

Newly trained bundles are written to:

```text
model/<hospital_id>/<MODEL_VERSION>-<YYYYMMDD>/
```

Where `YYYYMMDD` is the `training_end_date`.

### Bundle Contents

Required files:

- `s04_model.pth`
- `s11_model.pth`
- `x_columns.json`
- `target_drug_ids.json`
- `training_manifest.json`
- `prediction_bands.json`

## Prediction Interval / Band Semantics

The service computes one training-derived band per target drug.

### Per-Target Band Formula

For target column `j`:

```text
band_j = max(
  pred_guardrail_min_upper,
  quantile(y_train[:, j], pred_guardrail_quantile) * pred_guardrail_multiplier
)
```

Default values:

- `pred_guardrail_quantile = 0.995`
- `pred_guardrail_multiplier = 2.0`
- `pred_guardrail_min_upper = 1.0`

### Persisted Band File

Bands are saved in:

```text
prediction_bands.json
```

### Forecast-Centered Bounds

For forecast step `h` and target `j`:

```text
prediction[h, j] = point forecast
prediction_upper[h, j] = prediction[h, j] + band_j
prediction_lower[h, j] = max(0, prediction[h, j] - band_j)
```

The same `band_j` is used for all horizon steps for the same target.

## Database Side Effects

`POST /predict` writes rows into `inventory`.

### Rows Written

For each forecast date and each target `drug_id`, the service writes three rows:

1. `type_ = 'prediction'`
2. `type_ = 'prediction_upper'`
3. `type_ = 'prediction_lower'`

### Columns Written

- `hospital_id`
- `date_str`
- `drug_id`
- `flow`
- `type_`
- `stock = NULL`

### Update Strategy

Because the table does not have a usable unique key for upsert, the service uses
delete + insert in a single transaction.

Delete target:

- same `hospital_id`
- `date_str` in `[predicted_period_start, predicted_period_end]`
- `type_ in ('prediction', 'prediction_upper', 'prediction_lower')`

Then insert fresh rows.

### Rerun Behavior

If the same request is run again:

- prior prediction rows for that hospital and date range are deleted
- new prediction rows are inserted
- `actual` rows are never modified

## Error Semantics

The service is designed to return a summary response rather than raw forecast data.

### Handled Failures

The service may return `completed = false` for errors such as:

- missing environment configuration
- training data gaps
- insufficient aligned history
- model dimension mismatch
- DB write failure
- training failure

### HTTP Status

For service-handled prediction failures, the endpoint is expected to return a JSON
summary body. The payload itself indicates failure using `completed = false`.

Infrastructure failures may still surface as non-200 responses if they occur before
the service can build the response.

## Example Calls

### Health Check

```bash
curl -X POST http://localhost:3000/healthz
```

### Predict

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

## Notes

- `POST /predict` is the production operation endpoint, not a raw inference tensor API.
- Forecast values are persisted to the database, not returned directly to the caller.
- BentoML currently wraps the payload under `request` because of the method signature.
