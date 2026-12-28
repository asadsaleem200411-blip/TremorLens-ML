# Backend

The TremorLens ML API is a FastAPI service. Use the commands below from the repository root in Windows PowerShell.

## Prerequisites

Install the Python dependencies and make sure the trained model artifact exists at `artifacts/random_forest_best_compressed.joblib`. The API loads this Experiment A Random Forest pipeline when it starts and will stop with an error if the file is missing.

```powershell
python -m pip install -r requirements.txt
```

## Start the API

```powershell
python -m uvicorn backend.main:app --reload
```

The local API base URL is `http://127.0.0.1:8000`. Keep this terminal open while using the API.

## Check health and readiness

Open these URLs in a browser or call them from PowerShell:

- Health: `http://127.0.0.1:8000/api/v1/health`
- Readiness: `http://127.0.0.1:8000/api/v1/ready`
- Interactive API docs: `http://127.0.0.1:8000/docs`

The health endpoint reports whether the model loaded. The readiness endpoint returns `status: ready` when predictions can be served; it returns HTTP 503 if the model is not ready. The API also exposes the equivalent unversioned routes `/health` and `/ready`.

## Request a prediction

Send latitude, longitude, magnitude, and magnitude type as JSON. For example:

```powershell
$body = @{
    latitude = 37.7749
    longitude = -122.4194
    magnitude = 4.5
    mag_type = "mw"
} | ConvertTo-Json

Invoke-RestMethod `
    -Uri "http://127.0.0.1:8000/api/v1/predict" `
    -Method Post `
    -ContentType "application/json" `
    -Body $body
```

A successful response includes `predicted_depth_km`, model/version information, a request ID, and a note about interpretation. The number is an estimate of catalogue-reported earthquake depth in kilometres, not verified physical depth. The API currently returns a point estimate without a calibrated uncertainty interval.

## Endpoint summary

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/v1/health` | Service and model-loading status |
| GET | `/api/v1/ready` | Whether the API can serve predictions |
| GET | `/api/v1/cache/stats` | Prediction-cache statistics |
| POST | `/api/v1/predict` | Estimate catalogue-reported depth |

The equivalent unversioned routes are also available.
