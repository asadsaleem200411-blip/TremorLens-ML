# TremorLens ML — Project Log

Last updated: 21 December 2026

## 1. Project identity

Title: **TremorLens ML: A Spatially Aware Machine Learning System for Earthquake Depth Reliability and Estimation.**

Project 2 is maintained independently from Project 1, with its own machine-learning code, backend and frontend.

The supervised target is catalogue-reported earthquake depth. It is not independently verified physical depth.

## 2. Source data

| Source | Records |
|---|---:|
| USGS | 187,980 |
| EMSC | 123,633 |
| Combined before matching | 311,613 |

USGS is the primary modelling source. EMSC is used for independent catalogue comparison and is not treated as ground truth.

The source database is accessed read-only. The export script is `scripts/export_data.py`.

## 3. Data preparation

Main modelling dataset:
- `data/processed/model_dataset/model_dataset.csv`
- 187,980 rows and 33 columns.
- Target: `depth_km`.
- Event years: 2000–2026.

Preparation includes:
- UTC event-time conversion and event-year extraction.
- Unit-sphere geographic features `geo_x`, `geo_y`, `geo_z`.
- `rms_model`, with source RMS value -1 treated as missing.
- Retention of missing predictor values for Pipeline imputation.
- Exclusion of `depthError` from the initial predictors to avoid using target uncertainty as an input.

No rows were removed during the described preparation process.

## 4. Temporal split

Version: `temporal_split_v1`

| Split | Rows | Years |
|---|---:|---|
| Development | 121,048 | 2000–2017 |
| Final test | 66,932 | 2018–2026 |

The final test set is reserved for final evaluation after model and methodology selection are frozen.

Do not claim that final-test evaluation is complete until its results and access audit have been verified.

## 5. Candidate-depth investigation

Candidate depths examined include 0, 5, 10, 30, 33 and 35 km.

Candidate-depth records represent approximately 46.807% of the USGS dataset.

Important observations:
- Exact 10 km is the dominant candidate depth.
- Candidate-depth patterns are not proof of erroneous assignments.
- Missingness differs across candidate-depth groups.
- The cause of the historical 33 km reporting-pattern change remains unknown.

These findings are exploratory associations, not causal conclusions.

## 6. USGS–EMSC comparison

Corrected matching audit:
- USGS records: 187,980.
- EMSC records: 123,633.
- Candidate pairs: 71,677.
- Mutual matches: 71,393.
- Non-mutual candidate pairs: 284.

The catalogues can disagree on reported depth. Such disagreement does not establish which catalogue is correct.

An earlier first-pass comparison reported 71,293 pairs. That earlier result must not be confused with the corrected matching audit.

## 7. Machine-learning pipeline

Implementation: `ml/model_pipeline.py`

The preprocessing and estimator are combined in a scikit-learn Pipeline.

Preprocessing:
- Numerical median imputation.
- Numerical standard scaling.
- Categorical most-frequent imputation.
- One-hot encoding with unknown categories handled.

Candidate models:
- KNN.
- Random Forest.
- Gradient Boosting.

Feature experiments:
- A: geography and magnitude.
- AB: A plus network-quality features.
- ABC: AB plus source-quality features.
- ABCD: ABC plus reporting-context features.

Model search used RandomizedSearchCV and TimeSeriesSplit on development data.

## 8. Temporal cross-validation results

| Experiment A model | CV MAE (km) |
|---|---:|
| Random Forest | 22.617014 |
| Gradient Boosting | 29.797305 |
| KNN | 30.199733 |

Experiment A Random Forest was selected for the current API.

Best recorded parameters:
- n_estimators = 100
- max_depth = 20
- min_samples_leaf = 4
- min_samples_split = 5
- max_features = 0.7

The saved model is:
`experiments/experiment_A/models/random_forest_best.joblib`

Its recorded SHA-256:
`97177ad86e3d027599b8d2406b03463586dd0f493836e13b2559b70de4423745`

## 9. Spatial validation

Development-only 5-degree geographic GroupKFold validation used 1,071 occupied cells.

Experiment A Random Forest:
- Spatial OOF MAE: 40.0178 km.
- Spatial OOF MedAE: 18.4662 km.
- Predictions within 20 km: 52.3057%.

Geographic KNN baseline:
- Spatial MAE: 35.3610 km.

The geographic KNN baseline outperformed the selected Random Forest in aggregate spatial OOF MAE. This is an important generalisation limitation.

Deep-event analysis:
- Events deeper than 300 km: 5,639.
- Actual median depth: 534.74 km.
- Random Forest predicted median: 315.22 km.

The model underpredicts deep events, particularly where nearby deep training examples are sparse.

## 10. Uncertainty analysis

Uncertainty experiments include geographic KNN intervals and spatial split-conformal calibration.

One spatial split used:
- Training: 64,719 records across 643 cells.
- Calibration: 34,100 records across 215 cells.
- Assessment: 22,229 records across 215 cells.

Adaptive conformal cutpoints:
- 80%: 93.692 km.
- 90%: 159.078 km.
- 95%: 230.360 km.

Observed adaptive assessment coverage:
- 80% nominal: 79.71%.
- 90% nominal: 89.67%.

These results are empirical for the evaluated split. They do not establish guaranteed coverage under all geographic or temporal distribution shifts.

The current API does not yet return these uncertainty intervals.

## 11. Backend and frontend implementation

Backend:
- File: `backend/main.py`
- Framework: FastAPI.
- Model loaded from the Experiment A Random Forest joblib artifact.
- `GET /health` reports service and model status.
- `POST /predict` accepts latitude, longitude, magnitude and magnitude type.
- Geographic unit-sphere features are calculated before prediction.

Frontend:
- Current application: `frontend-app/`.
- Framework: React with Vite.
- Communicates with the FastAPI backend through `frontend-app/src/services/api.js`.
- Displays the dashboard and catalogue-reported depth estimates.
- The older `frontend/index.html` is retained as a legacy standalone prototype, not the current application.

Local integration test:
- Input latitude: 34.0.
- Input longitude: 72.0.
- Magnitude: 5.5.
- Magnitude type: mb.
- Returned prediction: 29.833 km.

The local frontend-to-API prediction workflow has been tested successfully.

## 12. Current implementation status

Completed:
- Source data export and dataset preparation.
- Data-quality and candidate-depth investigations.
- USGS–EMSC matching and comparison.
- Temporal development/final-test split creation.
- scikit-learn preprocessing and modelling pipeline.
- Candidate model comparisons and RandomizedSearchCV experiments.
- Spatial validation and baseline comparison.
- Initial uncertainty analysis.
- FastAPI backend.
- HTML/CSS/JavaScript frontend.
- Successful local frontend-to-model integration test.

Still requiring verification or completion:
- Final consistency review of all report metrics and manifests.
- Documentation and repository setup.
- Deployment and public website verification.
- Final report and viva preparation.

Completed final held-out evaluation:
- Evaluated the frozen Experiment A Random Forest on all 66,932 final-test records (2018 to 2026).
- Verified the final-test manifest, split hashes, selected-model hash and saved prediction metrics.
- Random Forest final-test MAE: 21.539 km; RMSE: 42.452 km.
- Geographic KNN final-test MAE: 21.095 km; RMSE: 43.061 km.
- The final test set was accessed for evaluation only, not for model fitting, hyperparameter tuning or uncertainty calibration.
- Model selection remains based on development-only TimeSeriesSplit cross-validation.

## 13. Important limitations

1. Catalogue-reported depth is not verified physical depth.
2. EMSC is not ground truth.
3. Temporal cross-validation and spatial validation measure different generalisation settings.
4. The Random Forest is weaker than the geographic KNN baseline in the reported spatial OOF comparison.
5. Deep events are substantially underpredicted.
6. Conformal coverage is empirical and depends on the evaluated data split.
7. The current API uses Experiment A features and returns a point estimate only.
8. A local application test does not prove public deployment.

## 14. Reproducibility and security

- Keep `.env` private.
- Do not commit database credentials.
- Do not modify Project 1's database.
- Keep raw data and large model files out of Git unless a deliberate distribution strategy is established.
- Preserve dataset manifests, experiment summaries and validation outputs.
- Do not use the final test set for model tuning or model selection.
