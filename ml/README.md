# Machine Learning Module

The machine-learning implementation is maintained in `model_pipeline.py`.

It defines:
- Feature groups A, B, C and D.
- Feature combinations A, AB, ABC and ABCD.
- Numerical and categorical preprocessing.
- A scikit-learn preprocessing and estimator Pipeline.
- KNN, Random Forest and Gradient Boosting model construction.

Numerical preprocessing uses median imputation and standard scaling. Categorical preprocessing uses most-frequent imputation and one-hot encoding.

The selected API model is the Experiment A Random Forest Pipeline. It uses geographic unit-sphere features, magnitude and magnitude type.

The supervised target is catalogue-reported earthquake depth, not independently verified physical depth.

Model fitting and model selection must use development data only. The reserved final temporal test set must not be used for tuning.
