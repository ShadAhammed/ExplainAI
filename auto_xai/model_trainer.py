"""Train classifiers, evaluate metrics, and partition predictions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
)
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier


@dataclass
class TrainingResult:
    """Outcomes from a single train/evaluate cycle."""

    accuracy: float
    f1: float
    confusion: np.ndarray
    y_pred: np.ndarray
    correct_predictions: pd.DataFrame
    wrong_predictions: pd.DataFrame
    hyperparameters: dict[str, Any]


class ModelTrainer:
    """Factory and trainer for XGBoost, MLP, and Random Forest classifiers."""

    ALGORITHMS: tuple[str, ...] = (
        "XGBoost",
        "Artificial Neural Network (MLP)",
        "Random Forest",
    )

    def __init__(
        self,
        algorithm: str,
        hyperparameters: dict[str, Any] | None = None,
    ) -> None:
        if algorithm not in self.ALGORITHMS:
            raise ValueError(f"Unsupported algorithm: {algorithm}")
        self._algorithm = algorithm
        self._hyperparameters = hyperparameters or self.default_hyperparameters(algorithm)

    @staticmethod
    def default_hyperparameters(algorithm: str) -> dict[str, Any]:
        """Return sensible defaults per algorithm."""
        defaults: dict[str, dict[str, Any]] = {
            "XGBoost": {
                "n_estimators": 100,
                "max_depth": 6,
                "learning_rate": 0.1,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "random_state": 42,
                "eval_metric": "logloss",
            },
            "Artificial Neural Network (MLP)": {
                "hidden_layer_sizes": (64, 32),
                "activation": "relu",
                "alpha": 0.0001,
                "learning_rate_init": 0.001,
                "max_iter": 300,
                "random_state": 42,
            },
            "Random Forest": {
                "n_estimators": 100,
                "max_depth": None,
                "min_samples_split": 2,
                "min_samples_leaf": 1,
                "random_state": 42,
            },
        }
        return dict(defaults[algorithm])

    @property
    def algorithm(self) -> str:
        return self._algorithm

    @property
    def hyperparameters(self) -> dict[str, Any]:
        return dict(self._hyperparameters)

    def build_model(self) -> Any:
        """Instantiate an unfitted sklearn-compatible estimator."""
        params = self._sanitize_params(self._hyperparameters)
        if self._algorithm == "XGBoost":
            return XGBClassifier(**params)
        if self._algorithm == "Artificial Neural Network (MLP)":
            return MLPClassifier(**params)
        return RandomForestClassifier(**params)

    def train_and_evaluate(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> tuple[Any, TrainingResult]:
        """Fit model and return estimator plus evaluation artifacts."""
        model = self.build_model()
        model.fit(X_train, y_train)
        y_pred = np.asarray(model.predict(X_test)).ravel()
        y_true = np.asarray(y_test).ravel()

        accuracy = float(accuracy_score(y_true, y_pred))
        average = "binary" if len(np.unique(y_true)) == 2 else "weighted"
        f1 = float(f1_score(y_true, y_pred, average=average, zero_division=0))
        conf = confusion_matrix(y_true, y_pred)

        test_df = X_test.copy()
        test_df["y_true"] = y_true
        test_df["y_pred"] = y_pred
        test_df["correct"] = y_true == y_pred

        correct_df = test_df[test_df["correct"]].drop(columns=["correct"]).reset_index(drop=True)
        wrong_df = test_df[~test_df["correct"]].drop(columns=["correct"]).reset_index(drop=True)

        result = TrainingResult(
            accuracy=accuracy,
            f1=f1,
            confusion=conf,
            y_pred=y_pred,
            correct_predictions=correct_df,
            wrong_predictions=wrong_df,
            hyperparameters=dict(self._hyperparameters),
        )
        return model, result

    def update_hyperparameters(self, new_params: dict[str, Any]) -> None:
        """Merge LLM-suggested parameters into the current configuration."""
        allowed = set(self.default_hyperparameters(self._algorithm).keys())
        for key, value in new_params.items():
            if key in allowed:
                self._hyperparameters[key] = value

    @staticmethod
    def _sanitize_params(params: dict[str, Any]) -> dict[str, Any]:
        """Coerce JSON-friendly types into sklearn/xgboost-compatible values."""
        cleaned: dict[str, Any] = {}
        for key, value in params.items():
            if key == "hidden_layer_sizes" and isinstance(value, list):
                cleaned[key] = tuple(int(x) for x in value)
            elif key == "max_depth" and value in ("null", "None", None):
                cleaned[key] = None
            elif isinstance(value, str) and value.lower() == "null":
                continue
            else:
                cleaned[key] = value
        return cleaned

    @staticmethod
    def compare_accuracy(before: float, after: float) -> str:
        """Human-readable delta label."""
        delta = after - before
        if delta > 1e-6:
            return f"Improved (+{delta:.4f})"
        if delta < -1e-6:
            return f"Degraded ({delta:.4f})"
        return "Unchanged"
