# TremorLens ML

**A Spatially Aware Machine Learning System for Earthquake Depth Reliability and Estimation**

TremorLens ML investigates earthquake depth reporting patterns and develops a machine-learning system to estimate catalogue-reported earthquake depth using geographic and event information.

## Project structure

- Project 2 has its own repository and application, separate from Project 1.
- Project 1's Neon PostgreSQL database was used as a read-only source.
- USGS is the primary modelling catalogue.
- EMSC is used for independent catalogue comparison, not as ground truth.
- The application uses scikit-learn, FastAPI, React and Vite.

## Research interpretation

The prediction target is **catalogue-reported earthquake depth**, not independently verified true physical depth.

Repeated or rounded depths, including 0, 5, 10, 30, 33 and 35 km, are investigation candidates, not automatically incorrect.

A model prediction is an estimate and must not replace an official seismic determination.

## Dataset

| Dataset | Records |
|---|---:|
| USGS | 187,980 |
| EMSC | 123,633 |
| Combined before matching | 311,613 |

The modelling dataset contains 187,980 USGS records and 33 columns.

- Development: 121,048 records (2000–2017).
- Final test: 66,932 records (2018–2026).

The development set was used for preprocessing, model development, comparison and tuning. The final test set was excluded from model fitting, model selection, hyperparameter tuning and uncertainty calibration. It was accessed separately for final evaluation.

## Machine-learning approach

The project uses a scikit-learn Pipeline containing numerical imputation and scaling, categorical imputation and one-hot encoding, and a machine-learning estimator.

Candidate estimators:
- K-Nearest Neighbours.
- Random Forest Regressor.
- Gradient Boosting Regressor.

Feature experiments A, AB, ABC and ABCD were investigated. RandomizedSearchCV and TimeSeriesSplit were used on development data.

The selected API model is the Experiment A Random Forest, selected using development-only temporal cross-validation.

Experiment A features:
- Unit-sphere geographic features: `geo_x`, `geo_y`, `geo_z`.
- `magnitude`.
- `mag_type`.

Best Experiment A Random Forest parameters:
- `n_estimators = 100`
- `max_depth = 20`
- `min_samples_leaf = 4`
- `min_samples_split = 5`
- `max_features = 0.7`

## Development results

Experiment A temporal cross-validation MAE:

| Model | CV MAE (km) |
|---|---:|
| Random Forest | 22.617 |
| Gradient Boosting | 29.797 |
| KNN | 30.200 |

Spatial out-of-fold validation:

| Model | MAE (km) |
|---|---:|
| Experiment A Random Forest | 40.018 |
| Geographic KNN baseline | 35.361 |

The Random Forest's stronger temporal CV result does not mean it performs best in every geographic setting. Deep-event analysis also identified underprediction concerns, particularly where nearby deep-event training support is limited.

## Final temporal test evaluation

The frozen Experiment A Random Forest was evaluated on all 66,932 final-test records without fitting or tuning on that set.

| Model | MAE (km) | RMSE (km) | Within 20 km |
|---|---:|---:|---:|
| Random Forest | 21.539 | 42.452 | 68.465% |
| Geographic KNN | 21.095 | 43.061 | 68.931% |

Random Forest had lower RMSE. Geographic KNN had lower MAE and a slightly higher within-20-km percentage. The selected Random Forest therefore does not win every final-test metric.

For events deeper than 300 km:
- Random Forest MAE: 50.662 km.
- Geographic KNN MAE: 46.791 km.
- Random Forest mean error: -35.379 km, indicating average underprediction.

Final evaluation outputs and audit information are in `reports/final_evaluation/`. Development validation, spatial validation and final temporal evaluation are separate stages.

## Verify the Project 2 scikit-learn workflow

Run these commands from the repository root. The development and final-test CSV files are excluded from Git, so place the prepared local split files under `data/processed/temporal_split/` first. Keep the split manifest with them. The final evaluation also requires the saved Random Forest pipeline at `experiments/experiment_A/models/random_forest_best.joblib`.

Install the project dependencies if needed:

```powershell
python -m pip install -r requirements.txt
```

Run the cross-validated hyperparameter search on the development split:

```powershell
python scripts/tune_experiment_A.py
```

This script uses `RandomizedSearchCV` with five `TimeSeriesSplit` folds and saves search results and a joblib model under `experiments/experiment_A/`. Its current `MODELS_TO_RUN` setting selects Gradient Boosting. To regenerate the Random Forest pipeline used by the final evaluation, set `MODELS_TO_RUN` to `["random_forest"]` before running the script.

Run the held-out final-test evaluation:

```powershell
python scripts/evaluate_final_test.py
```

The evaluation script reloads `random_forest_best.joblib` with joblib, verifies its feature names, scores the held-out final-test split, and writes metrics, predictions, and an evaluation manifest to `reports/final_evaluation/`. The final-test split is used for evaluation only; it is not used to fit or tune the model.

The corresponding implementation is in [`ml/model_pipeline.py`](ml/model_pipeline.py), [`scripts/tune_experiment_A.py`](scripts/tune_experiment_A.py), and [`scripts/evaluate_final_test.py`](scripts/evaluate_final_test.py).

## Backend

The FastAPI backend is implemented in `backend/main.py`.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/v1/health` | API and model health |
| GET | `/api/v1/ready` | Readiness check |
| GET | `/api/v1/cache/stats` | Cache statistics |
| GET | `/api/v1/earthquakes/map` | Read-only earthquake data |
| POST | `/api/v1/predict` | Earthquake depth prediction |

API documentation: `http://127.0.0.1:8000/docs`

## Frontend

The frontend is a React application in `frontend-app/`, built with Vite.

It includes a responsive dashboard, light/dark theme support, API services for predictions and backend status, and prediction caching.

The default API base URL is `http://127.0.0.1:8000/api/v1`.

To configure another backend, create `frontend-app/.env` and set `VITE_API_URL=http://127.0.0.1:8000/api/v1`. Replace this value with the actual backend URL when necessary. Never put secrets in frontend environment variables.

### Lint, build, and troubleshoot the frontend

From the repository root, install frontend dependencies and run the checks:

```powershell
cd frontend-app
npm install
npm run lint
npm run build
```

If the frontend cannot reach the backend, make sure the API is running at `http://127.0.0.1:8000` and that `http://127.0.0.1:8000/api/v1/ready` reports `ready`. Check that `frontend-app/.env` sets `VITE_API_URL` to the backend base URL ending in `/api/v1`. Restart `npm run dev` after changing `.env`, since Vite reads environment variables when it starts.


## Setup

Use Windows PowerShell from the project root.

### 1. Python environment
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 2. Start the backend
```powershell
python -m uvicorn backend.main:app --reload
```

### 3. Start the frontend
Open a second PowerShell terminal:
```powershell
cd frontend-app
npm install
npm run dev
```

Open the local URL printed by Vite, normally `http://localhost:5173`.

### 4. Check and build the frontend
From `frontend-app`:
```powershell
npm run lint
npm run build
```

The production build is generated in `frontend-app/dist/`.

## Database export

For a new local database export, configure `DATABASE_URL` in the root `.env` file using `.env.example` as a template. The export process reads the source database. Never commit or share `.env`.

## Limitations and responsible interpretation

- The target is catalogue-reported depth, not verified physical depth.
- EMSC is an independent comparison catalogue, not ground truth.
- Spatial performance is weaker than temporal cross-validation performance for the selected Random Forest.
- Deep earthquake events show underprediction concerns.
- The current API uses Experiment A features only.
- The current API returns a point estimate, not a calibrated uncertainty interval.
- A local working application does not by itself establish a publicly deployed website.
- Final-test results are held-out evaluation results, not development or model-selection results.

See `PROJECT_LOG.md` for the detailed research record and implementation status.
