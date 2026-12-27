from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor


# =========================================================
# FEATURE DEFINITIONS
# =========================================================

FEATURE_GROUPS = {
    "A": {
        "numeric": [
            "geo_x",
            "geo_y",
            "geo_z",
            "magnitude",
        ],
        "categorical": [
            "mag_type",
        ],
    },

    "B": {
        "numeric": [
            "nst",
            "gap",
            "dmin",
            "rms_model",
        ],
        "categorical": [],
    },

    "C": {
        "numeric": [
            "horizontalError",
            "magError",
            "magNst",
        ],
        "categorical": [
            "locationSource",
            "magSource",
        ],
    },

    "D": {
        "numeric": [
            "event_year",
        ],
        "categorical": [
            "net",
        ],
    },
}


EXPERIMENTS = {
    "A": ["A"],
    "AB": ["A", "B"],
    "ABC": ["A", "B", "C"],
    "ABCD": ["A", "B", "C", "D"],
}


# =========================================================
# FEATURE SELECTION
# =========================================================

def get_features(experiment):
    """Return numeric and categorical columns for an experiment."""

    if experiment not in EXPERIMENTS:
        raise ValueError(
            f"Unknown experiment: {experiment}"
        )

    groups = [
        FEATURE_GROUPS[group]
        for group in EXPERIMENTS[experiment]
    ]
    numeric = [feature for group in groups for feature in group["numeric"]]
    categorical = [
        feature for group in groups for feature in group["categorical"]
    ]
    return numeric, categorical


# =========================================================
# PREPROCESSING
# =========================================================

def build_preprocessor(numeric_features, categorical_features):

    transformers = []

    if numeric_features:

        numeric_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
        ])

        transformers.append((
            "numeric",
            numeric_pipeline,
            numeric_features,
        ))

    if categorical_features:

        categorical_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=True,
                ),
            ),
        ])

        transformers.append((
            "categorical",
            categorical_pipeline,
            categorical_features,
        ))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )


# =========================================================
# MODEL FACTORY
# =========================================================

def build_model(model_name):

    if model_name == "knn":

        return KNeighborsRegressor(
            n_neighbors=5,
            weights="distance",
            metric="minkowski",
            n_jobs=1,
        )

    if model_name == "random_forest":

        return RandomForestRegressor(
            n_estimators=100,
            max_depth=None,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=1,
        )

    if model_name == "gradient_boosting":

        return GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=3,
            loss="huber",
            random_state=42,
        )

    raise ValueError(
        f"Unknown model: {model_name}"
    )


# =========================================================
# COMPLETE PIPELINE
# =========================================================

def build_pipeline(model_name, experiment):

    numeric_features, categorical_features = (
        get_features(experiment)
    )

    preprocessor = build_preprocessor(
        numeric_features,
        categorical_features,
    )

    model = build_model(model_name)

    return Pipeline([
        (
            "preprocessor",
            preprocessor,
        ),
        (
            "model",
            model,
        ),
    ])
