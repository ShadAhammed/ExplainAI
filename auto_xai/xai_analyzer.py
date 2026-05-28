"""SHAP explainability for tree and neural models."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from matplotlib.figure import Figure

ProgressCallback = Callable[[float, str], None]


@dataclass
class XAIResult:
    """SHAP artifacts for global and local explanations."""

    shap_values: np.ndarray
    expected_value: float | np.ndarray
    feature_names: list[str]
    X_test: pd.DataFrame
    global_importance: pd.DataFrame
    explainer_type: str
    samples_explained: int = 0
    samples_total: int = 0
    used_sample: bool = False
    elapsed_seconds: float = 0.0
    log: list[str] = field(default_factory=list)


class XAIAnalyzer:
    """Compute SHAP values and render business-ready plots."""

    MAX_WRONG_ROWS_LOCAL: int = 15
    MAX_TREE_TEST_ROWS: int = 500
    OCCLUSION_TOP_FEATURES: int = 25
    BACKGROUND_ROWS: int = 25
    SHAP_TIMEOUT_SEC: float = 120.0

    def __init__(self, algorithm: str) -> None:
        self._algorithm = algorithm

    @staticmethod
    def is_slow_explainer(algorithm: str) -> bool:
        return algorithm == "Artificial Neural Network (MLP)"

    @staticmethod
    def estimate_message(algorithm: str, n_test: int, n_wrong: int) -> str:
        capped = min(n_wrong, XAIAnalyzer.MAX_WRONG_ROWS_LOCAL)
        if XAIAnalyzer.is_slow_explainer(algorithm):
            return (
                f"Fast mode: global drivers from model weights; local explanations for up to "
                f"{capped} misclassified rows (~5–30 sec total). Full Kernel SHAP is disabled "
                f"to prevent freezes ({n_test} test rows)."
            )
        return (
            f"Fast mode: global drivers from the model; local TreeExplainer on up to {capped} "
            f"misclassified rows ({n_test} test rows total). Usually finishes in seconds."
        )

    def build_global_importance(self, model: Any, feature_names: list[str]) -> pd.DataFrame:
        """Instant global ranking - no SHAP call required."""
        scores = self._model_driver_scores(model, len(feature_names))
        return (
            pd.DataFrame({"feature": feature_names, "mean_abs_shap": scores})
            .sort_values("mean_abs_shap", ascending=False)
            .reset_index(drop=True)
        )

    def wrong_row_indices(self, wrong_df: pd.DataFrame, X_test: pd.DataFrame) -> list[int]:
        """Map misclassified rows to indices in ``X_test``."""
        if wrong_df is None or len(wrong_df) == 0:
            return []
        feature_cols = list(X_test.columns)
        indices: list[int] = []
        # wrong_df is capped at MAX_WRONG_ROWS_LOCAL (< 200); iterrows is acceptable here.
        for _, row in wrong_df.iterrows():
            feats = row.drop(labels=["y_true", "y_pred"], errors="ignore")
            values = feats[feature_cols].values.astype(float)
            diffs = ((X_test.values - values) ** 2).sum(axis=1)
            indices.append(int(np.argmin(diffs)))
        # unique, preserve order
        seen: set[int] = set()
        unique: list[int] = []
        for idx in indices:
            if idx not in seen:
                seen.add(idx)
                unique.append(idx)
        return unique[: self.MAX_WRONG_ROWS_LOCAL]

    def explain_row(
        self,
        model: Any,
        X_test: pd.DataFrame,
        row_index: int,
        feature_names: list[str],
        global_importance: pd.DataFrame,
        X_background: pd.DataFrame | None = None,
    ) -> np.ndarray:
        """Explain a single test row (fast local method)."""
        x_row = X_test.values[row_index].astype(np.float64)

        if self._algorithm in ("XGBoost", "Random Forest"):
            explainer_kwargs: dict[str, Any] = {}
            if X_background is not None:
                bg = X_background.values.astype(np.float64)
                bg = bg[: min(self.BACKGROUND_ROWS, len(bg))]
                explainer_kwargs["data"] = bg
            explainer = shap.TreeExplainer(model, **explainer_kwargs)
            sv = explainer.shap_values(
                x_row.reshape(1, -1), check_additivity=False
            )
            return self._to_matrix(sv)[0]

        return self._occlusion_row(model, x_row, feature_names, global_importance)

    def finalize_result(
        self,
        model: Any,
        X_test: pd.DataFrame,
        feature_names: list[str],
        row_shap: dict[int, np.ndarray],
        explained_indices: list[int],
        log: list[str],
        started: float,
    ) -> XAIResult:
        """Assemble partial row explanations into a full ``XAIResult``."""
        n_total = len(X_test)
        n_features = len(feature_names)
        shap_arr = np.zeros((n_total, n_features), dtype=np.float64)
        for idx, values in row_shap.items():
            if 0 <= idx < n_total:
                shap_arr[idx] = values[:n_features]

        global_importance = self.build_global_importance(model, feature_names)
        explainer_type = (
            "TreeExplainer (misclassified rows)"
            if self._algorithm in ("XGBoost", "Random Forest")
            else "OcclusionExplainer (misclassified rows)"
        )

        elapsed = time.perf_counter() - started
        log.append(f"Finished in {elapsed:.1f}s - {len(explained_indices)} rows explained.")

        expected: float | np.ndarray = 0.0
        if self._algorithm in ("XGBoost", "Random Forest"):
            try:
                ev = shap.TreeExplainer(model).expected_value
                if isinstance(ev, np.ndarray):
                    expected = float(ev.ravel()[-1])
                else:
                    expected = float(ev)
            except Exception:
                # TreeExplainer expected_value is optional; default to 0.0 on failure.
                expected = 0.0

        return XAIResult(
            shap_values=shap_arr,
            expected_value=expected,
            feature_names=feature_names,
            X_test=X_test,
            global_importance=global_importance,
            explainer_type=explainer_type,
            samples_explained=len(explained_indices),
            samples_total=n_total,
            used_sample=len(explained_indices) < n_total,
            elapsed_seconds=elapsed,
            log=log,
        )

    def explain(
        self,
        model: Any,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        feature_names: list[str],
        wrong_df: pd.DataFrame,
        on_progress: ProgressCallback | None = None,
    ) -> XAIResult:
        """Fast synchronous explain - wrong rows only, no blocking."""
        started    = time.perf_counter()
        log: list[str] = []
        indices    = self.wrong_row_indices(wrong_df, X_test)
        global_imp = self.build_global_importance(model, feature_names)  # cache once

        def report(fraction: float, message: str) -> None:
            log.append(message)
            if on_progress:
                on_progress(fraction, message)

        report(0.05, "Global driver ranking complete.")
        row_shap: dict[int, np.ndarray] = {}

        if not indices:
            report(0.95, "No misclassifications - global drivers only.")
        else:
            timed_out = False
            for i, idx in enumerate(indices):
                elapsed = time.perf_counter() - started
                if elapsed > self.SHAP_TIMEOUT_SEC:
                    timed_out = True
                    report(
                        0.95,
                        f"Timeout after {elapsed:.0f}s - returning partial results "
                        f"({i}/{len(indices)} rows explained).",
                    )
                    break
                frac = 0.10 + 0.85 * ((i + 1) / len(indices))
                report(frac, f"Analysing record {i + 1} of {len(indices)} …")
                row_shap[idx] = self.explain_row(
                    model, X_test, idx, feature_names, global_imp,
                    X_background=X_train,
                )
            if timed_out:
                indices = sorted(row_shap.keys())

        return self.finalize_result(
            model,
            X_test,
            feature_names,
            row_shap,
            indices,
            log,
            started,
        )

    def summary_plot(self, xai: XAIResult) -> Figure:
        """Global SHAP summary bar chart (fast, stable)."""
        fig, ax = plt.subplots(figsize=(10, 6))
        top = xai.global_importance.head(min(20, len(xai.global_importance)))
        ax.barh(top["feature"][::-1], top["mean_abs_shap"][::-1], color="#4C72B0")
        ax.set_xlabel("Mean |driver score|")
        ax.set_title("Global Feature Importance")
        fig.tight_layout()
        return fig

    def beeswarm_plot(self, xai: XAIResult) -> Figure:
        """Beeswarm only on rows that have local explanations."""
        explained = np.any(np.abs(xai.shap_values) > 1e-9, axis=1)
        idxs = np.where(explained)[0]
        if len(idxs) == 0:
            return self.summary_plot(xai)
        fig = plt.figure(figsize=(10, 6))
        try:
            shap.summary_plot(
                xai.shap_values[idxs],
                xai.X_test.values[idxs],
                feature_names=xai.feature_names,
                show=False,
                max_display=20,
            )
        except Exception:
            # SHAP beeswarm can fail on small samples; fall back to bar chart.
            plt.close(fig)
            return self.summary_plot(xai)
        fig = plt.gcf()
        fig.tight_layout()
        return fig

    def waterfall_plot(
        self,
        xai: XAIResult,
        instance_row: pd.Series,
        title: str,
        max_features: int = 12,
    ) -> Figure:
        """
        Compact horizontal waterfall bar chart for one misclassified instance.

        Colors: red = pushes toward positive class, blue = pulls away.
        """
        feature_cols = xai.feature_names
        if "y_true" in instance_row.index:
            row_features = instance_row.drop(labels=["y_true", "y_pred"], errors="ignore")
        else:
            row_features = instance_row[feature_cols]

        row_idx  = self._resolve_row_index(xai, row_features)
        shap_row = xai.shap_values[row_idx]
        if np.allclose(shap_row, 0):
            shap_row = self._fallback_bar_from_global(xai)

        order = np.argsort(np.abs(shap_row))[-max_features:]
        labels   = [feature_cols[i] for i in order]
        values   = shap_row[order]
        colors   = ["#F85149" if v > 0 else "#2F81F7" for v in values]
        abs_max  = float(np.max(np.abs(values))) if len(values) else 1.0

        fig_h = max(2.8, len(labels) * 0.38)
        fig, ax = plt.subplots(figsize=(7, fig_h))
        bars = ax.barh(labels, values, color=colors, height=0.55, edgecolor="none")
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=6.5, color="#8B949E")
        ax.axvline(0, color="#30363D", linewidth=0.8, zorder=0)
        ax.set_xlim(-abs_max * 1.25, abs_max * 1.25)
        ax.set_xlabel("Feature Driver Score", fontsize=8)
        ax.set_title(title, fontsize=9, pad=6, color="#C9D1D9")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0, labelsize=7.5)
        ax.tick_params(axis="x", labelsize=7)
        ax.xaxis.set_major_locator(plt.MaxNLocator(nbins=5, prune="both"))
        fig.tight_layout(pad=1.2)
        return fig

    def instance_shap_table(
        self,
        xai: XAIResult,
        wrong_df: pd.DataFrame,
        max_rows: int = 10,
    ) -> list[dict[str, Any]]:
        """Feature values and SHAP contributions for misclassified rows."""
        records: list[dict[str, Any]] = []
        for i in range(min(max_rows, len(wrong_df))):
            row = wrong_df.iloc[i]
            row_idx = self._resolve_row_index(
                xai, row.drop(labels=["y_true", "y_pred"], errors="ignore")
            )
            shap_row = xai.shap_values[row_idx]
            if np.allclose(shap_row, 0):
                shap_row = self._fallback_bar_from_global(xai)
            top_idx = np.argsort(np.abs(shap_row))[-5:][::-1]
            records.append(
                {
                    "index": int(i),
                    "y_true": int(row["y_true"]),
                    "y_pred": int(row["y_pred"]),
                    "top_features": [
                        {
                            "feature": xai.feature_names[j],
                            "value": float(row[xai.feature_names[j]])
                            if xai.feature_names[j] in row
                            else float(xai.X_test.iloc[row_idx][xai.feature_names[j]]),
                            "shap": float(shap_row[j]),
                        }
                        for j in top_idx
                    ],
                }
            )
        return records

    def _occlusion_row(
        self,
        model: Any,
        x_row: np.ndarray,
        feature_names: list[str],
        global_importance: pd.DataFrame,
    ) -> np.ndarray:
        """Fast per-row influence for MLP (replaces KernelExplainer)."""
        n_features = len(feature_names)
        top_idx = self._top_feature_indices(global_importance, feature_names)
        baseline = x_row.copy()
        try:
            base_proba = model.predict_proba(baseline.reshape(1, -1))[0]
            base_class = int(np.argmax(base_proba))
        except Exception:
            base_pred = model.predict(baseline.reshape(1, -1))
            base_class = int(base_pred[0])

        influences = np.zeros(n_features, dtype=np.float64)
        for j in top_idx:
            perturbed = baseline.copy()
            perturbed[j] = 0.0
            try:
                proba = model.predict_proba(perturbed.reshape(1, -1))[0]
                influences[j] = float(proba[base_class] - base_proba[base_class])
            except Exception:
                pred = model.predict(perturbed.reshape(1, -1))
                influences[j] = float(pred[0]) - float(base_class)
        return influences

    @staticmethod
    def _top_feature_indices(
        global_importance: pd.DataFrame,
        feature_names: list[str],
    ) -> np.ndarray:
        top_names = global_importance["feature"].head(XAIAnalyzer.OCCLUSION_TOP_FEATURES)
        name_to_idx = {name: i for i, name in enumerate(feature_names)}
        indices = [name_to_idx[n] for n in top_names if n in name_to_idx]
        if not indices:
            return np.arange(min(XAIAnalyzer.OCCLUSION_TOP_FEATURES, len(feature_names)))
        return np.array(indices, dtype=int)

    @staticmethod
    def _model_driver_scores(model: Any, n_features: int) -> np.ndarray:
        if hasattr(model, "feature_importances_"):
            scores = np.asarray(model.feature_importances_, dtype=np.float64)
        elif hasattr(model, "coef_"):
            coef = np.asarray(model.coef_, dtype=np.float64)
            scores = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)
        else:
            scores = np.ones(n_features, dtype=np.float64)
        if scores.shape[0] != n_features:
            padded = np.zeros(n_features, dtype=np.float64)
            padded[: min(len(scores), n_features)] = scores[:n_features]
            return padded
        return scores

    @staticmethod
    def _fallback_bar_from_global(xai: XAIResult) -> np.ndarray:
        scores = xai.global_importance["mean_abs_shap"].values
        if len(scores) == len(xai.feature_names):
            return scores.astype(np.float64)
        return np.zeros(len(xai.feature_names), dtype=np.float64)

    @staticmethod
    def _to_matrix(shap_values: Any) -> np.ndarray:
        """Normalize multiclass SHAP output to (n_samples, n_features)."""
        if isinstance(shap_values, list):
            if len(shap_values) == 2:
                return np.asarray(shap_values[1])
            stacked = np.stack([np.asarray(sv) for sv in shap_values], axis=0)
            return np.mean(stacked, axis=0)
        arr = np.asarray(shap_values)
        if arr.ndim == 3:
            return arr[:, :, 1] if arr.shape[2] == 2 else np.mean(arr, axis=-1)
        return arr

    @staticmethod
    def _resolve_row_index(xai: XAIResult, row_features: pd.Series) -> int:
        """Map a wrong-prediction row back to its index in X_test."""
        values = row_features.values.astype(float)
        for idx in range(len(xai.X_test)):
            if np.allclose(xai.X_test.iloc[idx].values, values, rtol=1e-4, atol=1e-4):
                return idx
        diffs = ((xai.X_test.values - values) ** 2).sum(axis=1)
        return int(np.argmin(diffs))
