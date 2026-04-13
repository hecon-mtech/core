# Local

Server

```bash
uv run bentoml serve service:LAVAREnsembleService --reload 
```

Request

```bash
# Request
curl -X POST http://localhost:3000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "request": {
      "hospital_id": "HOSP0001",
      "prediction_start_date": "2020-01-06"
    }
  }'

# Return
{"predicted_period_start":"2020-01-06","predicted_period_end":"2020-01-19","completed":true,"retrained":false,"message":"Predictions generated and inventory updated."}
```


# Docker Compose (Deploy)

(TBD)
