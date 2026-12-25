# Backend

The TremorLens ML backend is implemented with FastAPI.

## Start the API

From the project root:

```powershell
python -m uvicorn backend.main:app --reload
```

Local API address: `http://127.0.0.1:8000`

Interactive API documentation: `http://127.0.0.1:8000/docs`

## Endpoints

### GET /health

Returns service health and model-loading status.

### POST /predict

Accepts:
- `latitude`
- `longitude`
- `magnitude`
- `mag_type`

The API calculates unit-sphere geographic features and passes the input to the Experiment A Random Forest Pipeline.

The response includes a predicted catalogue-reported depth in kilometres.

## Model interpretation

The prediction is an estimate of catalogue-reported depth. It is not verified physical depth and does not replace an official catalogue determination.

The current endpoint returns a point prediction only; it does not provide a calibrated uncertainty interval.
