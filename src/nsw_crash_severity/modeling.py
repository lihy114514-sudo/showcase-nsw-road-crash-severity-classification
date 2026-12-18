from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.naive_bayes import CategoricalNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .config import CATEGORICAL_FEATURES, CLASS_ORDER, FEATURES, NUMERIC_FEATURES, RANDOM_SEED, TARGET


@dataclass(frozen=True)
class ModelSpec:
    name: str
    parameters: list[dict[str, object]]


def macro_f1_zero(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> float:
    return float(f1_score(y_true, y_pred, labels=CLASS_ORDER, average="macro", zero_division=0))


def categorical_preprocessor() -> ColumnTransformer:
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
            ("shift_non_negative", FunctionTransformer(lambda values: values + 1)),
        ]
    )
    numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
            ("shift_non_negative", FunctionTransformer(lambda values: values + 1)),
        ]
    )
    return ColumnTransformer(
        [("categorical", categorical, CATEGORICAL_FEATURES), ("numeric", numeric, NUMERIC_FEATURES)],
        remainder="drop",
    )


def one_hot_preprocessor(scale_numeric: bool = False) -> ColumnTransformer:
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))
    return ColumnTransformer(
        [
            (
                "categorical",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("one_hot", OneHotEncoder(handle_unknown="ignore", min_frequency=0.01)),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
            ("numeric", Pipeline(numeric_steps), NUMERIC_FEATURES),
        ],
        remainder="drop",
    )


def model_specs() -> list[ModelSpec]:
    return [
        ModelSpec("Categorical Naive Bayes", [{"alpha": value} for value in [0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10, 20, 50]]),
        ModelSpec(
            "Decision Tree",
            [
                {"max_depth": depth, "min_samples_leaf": leaf}
                for depth, leaf in [(4, 10), (5, 10), (6, 20), (8, 20), (10, 30), (12, 50), (None, 50), (None, 100), (8, 100), (6, 200)]
            ],
        ),
        ModelSpec(
            "Random Forest",
            [
                {"n_estimators": trees, "max_depth": depth, "min_samples_leaf": leaf}
                for trees, depth, leaf in [(200, 12, 5), (300, 16, 5), (300, None, 10), (400, 16, 10), (400, None, 20), (500, 20, 20), (500, None, 30), (300, 10, 20), (200, 20, 10), (400, 12, 30)]
            ],
        ),
        ModelSpec(
            "Elastic-Net Logistic Regression",
            [
                {"C": c, "l1_ratio": ratio}
                for c, ratio in product([0.01, 0.05, 0.1, 0.5, 1], [0.1, 0.5])
            ],
        ),
    ]


def build_pipeline(model_name: str, parameters: dict[str, object]) -> Pipeline:
    if model_name == "Categorical Naive Bayes":
        model = CategoricalNB(**parameters)
        preprocessor = categorical_preprocessor()
    elif model_name == "Decision Tree":
        model = DecisionTreeClassifier(random_state=RANDOM_SEED, class_weight="balanced", **parameters)
        preprocessor = one_hot_preprocessor()
    elif model_name == "Random Forest":
        model = RandomForestClassifier(
            random_state=RANDOM_SEED, class_weight="balanced_subsample", n_jobs=-1, **parameters
        )
        preprocessor = one_hot_preprocessor()
    elif model_name == "Elastic-Net Logistic Regression":
        model = LogisticRegression(
            random_state=RANDOM_SEED,
            class_weight="balanced",
            solver="saga",
            penalty="elasticnet",
            max_iter=1_500,
            n_jobs=-1,
            **parameters,
        )
        preprocessor = one_hot_preprocessor(scale_numeric=True)
    else:
        raise KeyError(f"Unknown model: {model_name}")
    return Pipeline([("preprocess", preprocessor), ("model", model)])


def evaluate(model: Pipeline, frame: pd.DataFrame) -> tuple[dict[str, float], pd.DataFrame, np.ndarray]:
    y_true = frame[TARGET]
    prediction = model.predict(frame[FEATURES])
    metrics = {
        "macro_f1_zero": macro_f1_zero(y_true, prediction),
        "weighted_f1": float(f1_score(y_true, prediction, labels=CLASS_ORDER, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, prediction)),
        "accuracy": float(accuracy_score(y_true, prediction)),
    }
    report = pd.DataFrame(classification_report(y_true, prediction, labels=CLASS_ORDER, output_dict=True, zero_division=0)).T
    matrix = confusion_matrix(y_true, prediction, labels=CLASS_ORDER)
    return metrics, report, matrix


def tune_with_expanding_folds(frame: pd.DataFrame, folds: list[tuple[pd.Index, pd.Index]]) -> tuple[pd.DataFrame, dict[str, dict[str, object]]]:
    records: list[dict[str, object]] = []
    selected: dict[str, dict[str, object]] = {}
    for spec in model_specs():
        for config_id, parameters in enumerate(spec.parameters, start=1):
            fold_scores: list[float] = []
            for train_index, validation_index in folds:
                train = frame.loc[train_index]
                validation = frame.loc[validation_index]
                model = build_pipeline(spec.name, parameters)
                model.fit(train[FEATURES], train[TARGET])
                fold_scores.append(macro_f1_zero(validation[TARGET], model.predict(validation[FEATURES])))
            records.append(
                {
                    "model": spec.name,
                    "config_id": config_id,
                    "parameters": str(parameters),
                    "cv_macro_f1_zero_mean": float(np.mean(fold_scores)),
                    "cv_macro_f1_zero_std": float(np.std(fold_scores)),
                }
            )
    results = pd.DataFrame(records).sort_values(["model", "cv_macro_f1_zero_mean"], ascending=[True, False])
    for spec in model_specs():
        best = results.loc[results["model"].eq(spec.name)].iloc[0]
        selected[spec.name] = spec.parameters[int(best["config_id"]) - 1]
    return results.reset_index(drop=True), selected


def validation_comparison(train: pd.DataFrame, validation: pd.DataFrame, selected: dict[str, dict[str, object]]) -> tuple[pd.DataFrame, dict[str, Pipeline]]:
    records: list[dict[str, object]] = []
    fitted: dict[str, Pipeline] = {}
    for model_name, parameters in selected.items():
        model = build_pipeline(model_name, parameters)
        model.fit(train[FEATURES], train[TARGET])
        metrics, _, _ = evaluate(model, validation)
        records.append({"model": model_name, **metrics, "parameters": str(parameters)})
        fitted[model_name] = model
    return pd.DataFrame(records).sort_values("macro_f1_zero", ascending=False).reset_index(drop=True), fitted


def training_permutation_importance(model: Pipeline, frame: pd.DataFrame) -> pd.DataFrame:
    sample = frame.sample(n=min(10_000, len(frame)), random_state=RANDOM_SEED)
    importance = permutation_importance(
        model, sample[FEATURES], sample[TARGET], scoring="f1_macro", n_repeats=5, random_state=RANDOM_SEED, n_jobs=-1
    )
    return pd.DataFrame(
        {
            "feature": FEATURES,
            "importance_mean": importance.importances_mean,
            "importance_std": importance.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)
