"""Qwen 3.5 (via Ollama) — ML diagnostic engineer prompt for hyperparameter tuning."""

from __future__ import annotations

import json
import random
import re
from typing import Any

import pandas as pd

# ---------------------------------------------------------------------------
# Prompt template (injected via f-string at call time)
# ---------------------------------------------------------------------------
_DIAGNOSIS_TEMPLATE = """\
You are an Expert Machine Learning Diagnostic Engineer and Senior Data Scientist. \
Your task is to debug a failing {model_type} classification model by analyzing its \
Explainable AI (SHAP) outputs on a representative sample of misclassified test data.

Based on this analysis, you will explain the model's failure logic and recommend \
new hyperparameters to improve accuracy.

### CURRENT SYSTEM STATE ###
- Model Type: {model_type}
- Current Hyperparameters: {current_hyperparameters}
- Target Variable: {target_column}

### MISCLASSIFIED DATA SAMPLE & SHAP ANALYSIS ###
Below is a representative sample of misclassified test instances. For each instance, \
you are provided with the Ground Truth, the Model's Wrong Prediction, and the Top 3 \
SHAP feature contributions that drove the model to make this incorrect decision.

<misclassified_data_and_shap>
{shap_data_string}
</misclassified_data_and_shap>

### YOUR TASKS ###

**Step 1: SHAP Failure Analysis**
Analyze the provided SHAP values. Identify the common patterns causing the \
misclassifications. Is the model over-relying on a specific feature? Is it ignoring \
minority class indicators? Is it being confused by noisy feature combinations? \
Explain exactly *why* the model was fooled.

**Step 2: Hyperparameter Tuning Strategy**
Based on your diagnosis in Step 1, determine how the model's parameters should change. \
For example:
- If the model is overfitting to specific noisy features (high variance), suggest \
parameters that increase regularization (e.g., lower `max_depth`, higher \
`min_samples_split`, or higher `alpha`/`lambda`).
- If the model is underfitting (high bias), suggest parameters that increase model \
capacity.

**Step 3: Provide New Hyperparameters**
You must provide the exact new hyperparameter values in a strict JSON format so they \
can be parsed by our backend system.

### OUTPUT FORMAT ###
You must format your response EXACTLY as follows. Do not deviate.

#### 1. Diagnostic Report
[Write your 2-3 paragraph explanation of the SHAP analysis and the tuning strategy here.]

#### 2. Suggested Hyperparameters
```json
{{
  "parameter_1": "value",
  "parameter_2": "value",
  "parameter_3": "value"
}}
```
"""

_OUTLIER_TEMPLATE = """\
You are an Expert Machine Learning Diagnostic Engineer. The {model_type} model was \
fully retrained with updated hyperparameters, yet the following records still fail.

<residual_misclassifications>
{shap_data_string}
</residual_misclassifications>

Write a post-retrain residual analysis for a Director audience. Use these exact headings:

#### 1. Residual Risk Summary
(2–3 sentences on scale and business impact)

#### 2. What These Records Have in Common
(Field-level patterns; cite actual values)

#### 3. Root Cause Assessment
- **Data quality / labelling issues**
- **Genuine statistical outliers**
- **Model boundary limitations**

#### 4. Recommended Actions
Priority-ranked (P1 = immediate / P2 = next sprint / P3 = backlog).

No JSON output. Specific field values must be cited.
"""


class LLMDiagnoser:
    """Prompt construction and Ollama response parsing for Qwen 3.5."""

    # Preferred model families in priority order (most capable / user-intended first).
    MODEL_NAME: str = "qwen3.5"
    _PREFERRED_BASES: tuple[str, ...] = (
        "qwen3.5",
        "qwen3",
        "qwen2.5",
        "qwen2",
        "llama3.2",
        "llama3.1",
        "llama3",
    )

    SAMPLE_FRACTION: float = 0.20
    MIN_SAMPLE: int = 3
    RANDOM_STATE: int = 42

    def __init__(self, model: str | None = None) -> None:
        self._model = model or self._resolve_model()

    @classmethod
    def _resolve_model(cls) -> str:
        """
        Return the exact installed Ollama model name that best matches the
        preferred model family list.

        Strategy:
        1. Call ``ollama.list()`` to get the real installed names.
        2. For each preferred base (e.g. ``qwen3.5``), find the first
           installed model whose name starts with that base.
        3. Return that full installed name (e.g. ``qwen3.5:latest``).
        4. If Ollama is unreachable, fall back to ``MODEL_NAME`` so the
           error surfaces at call time with a clear message.
        """
        try:
            import ollama  # noqa: PLC0415
            installed: list[str] = [
                m["name"] for m in ollama.list().get("models", [])
            ]
            for base in cls._PREFERRED_BASES:
                for name in installed:
                    # Match "qwen3.5" against "qwen3.5:latest", "qwen3.5:8b", etc.
                    if name == base or name.startswith(base + ":"):
                        return name
        except Exception:
            pass
        return cls.MODEL_NAME

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def diagnose_misclassifications(
        self,
        global_importance: pd.DataFrame,
        wrong_instances: list[dict[str, Any]],
        hyperparameters: dict[str, Any],
        algorithm: str,
        metrics: dict[str, float],
        target_column: str = "target",
    ) -> tuple[str, dict[str, Any]]:
        """
        Generate a diagnostic report and return (narrative, param_dict).

        Samples up to 20 % of misclassified instances (min 3) to keep the
        prompt concise and focused.
        """
        sample = self._sample_instances(wrong_instances)
        shap_str = self._build_shap_context(sample)
        prompt = _DIAGNOSIS_TEMPLATE.format(
            model_type=algorithm,
            current_hyperparameters=json.dumps(hyperparameters, indent=2),
            target_column=target_column,
            shap_data_string=shap_str,
        )
        raw = self._call_ollama(prompt)
        narrative, params = self._parse_diagnosis_response(raw)
        return self._clean_text(narrative), params

    def analyze_outliers(
        self,
        stubborn_wrong: list[dict[str, Any]],
        algorithm: str,
    ) -> str:
        """Post-retrain residual analysis for records that still fail."""
        shap_str = self._build_shap_context(stubborn_wrong)
        prompt = _OUTLIER_TEMPLATE.format(
            model_type=algorithm,
            shap_data_string=shap_str,
        )
        return self._clean_text(self._call_ollama(prompt))

    # ------------------------------------------------------------------
    # SHAP context builder
    # ------------------------------------------------------------------

    def _sample_instances(self, instances: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Sample a representative subset to avoid overwhelming the LLM."""
        n = max(self.MIN_SAMPLE, int(len(instances) * self.SAMPLE_FRACTION))
        n = min(n, len(instances))
        if n >= len(instances):
            return instances
        rng = random.Random(self.RANDOM_STATE)
        return rng.sample(instances, n)

    @staticmethod
    def _build_shap_context(instances: list[dict[str, Any]]) -> str:
        """
        Convert instance_shap_table records into the text format the prompt expects.

        Each block mirrors the Python example in the spec:
            Instance ID: N
            - Ground Truth: X
            - Model Predicted: Y
            - Top SHAP Push ...: Feature 'f' (Value: v, SHAP weight: w)
        """
        if not instances:
            return "No misclassified instances available."

        lines: list[str] = []
        for rec in instances:
            idx   = rec.get("index", 0)
            truth = rec.get("y_true", "?")
            pred  = rec.get("y_pred", "?")
            feats = rec.get("top_features", [])

            lines.append(f"Instance ID: {idx}")
            lines.append(f"- Ground Truth: {truth}")
            lines.append(f"- Model Predicted: {pred}")

            labels = [
                "Top SHAP Push to Wrong Prediction",
                "Second SHAP Push",
                "Third SHAP Push",
            ]
            for i, feat in enumerate(feats[:3]):
                name  = feat.get("feature", "?")
                value = feat.get("value", "?")
                shap  = feat.get("shap", 0.0)
                label = labels[i] if i < len(labels) else f"SHAP Push #{i + 1}"
                lines.append(
                    f"- {label}: Feature '{name}' "
                    f"(Value: {value}, SHAP weight: {shap:.4f})"
                )
            lines.append("")

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Ollama integration
    # ------------------------------------------------------------------

    def _call_ollama(self, prompt: str) -> str:
        """Call Ollama with Qwen 3.5; raise ConnectionError on failure."""
        try:
            import ollama  # noqa: PLC0415
        except ImportError as exc:
            raise ConnectionError(
                "The 'ollama' package is not installed. Run: pip install ollama"
            ) from exc

        try:
            response = ollama.chat(
                model=self._model,
                messages=[{"role": "user", "content": prompt}],
                options={"temperature": 0.2},
            )
            return str(response["message"]["content"])
        except Exception as exc:
            raise ConnectionError(
                f"Ollama request failed. Ensure Ollama is running.\n"
                f"  Pull command: ollama pull {self._model}\n"
                f"  Details: {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # Response parsing — matches the enforced output format
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_diagnosis_response(raw: str) -> tuple[str, dict[str, Any]]:
        """
        Extract narrative (Section 1) and JSON params (Section 2).

        Expected structure from the model:
            #### 1. Diagnostic Report
            <narrative text>

            #### 2. Suggested Hyperparameters
            ```json
            { ... }
            ```
        """
        params: dict[str, Any] = {}

        # ── Extract JSON from fenced block after section 2 heading ──────
        json_fence = re.search(
            r"####\s*2\..*?```json\s*(\{[\s\S]*?\})\s*```",
            raw,
            re.IGNORECASE,
        )
        if json_fence:
            json_str = json_fence.group(1)
            try:
                parsed = json.loads(json_str)
                if isinstance(parsed, dict):
                    params = parsed
            except json.JSONDecodeError:
                params = LLMDiagnoser._best_effort_parse(json_str)

        # ── Fallback: bare JSON block anywhere in the response ───────────
        if not params:
            bare = re.search(r"\{[\s\S]*?\}", raw)
            if bare:
                try:
                    parsed = json.loads(bare.group(0))
                    if isinstance(parsed, dict):
                        params = parsed
                except json.JSONDecodeError:
                    params = LLMDiagnoser._best_effort_parse(bare.group(0))

        # ── Extract narrative (everything up to section 2 heading) ───────
        sec2_pos = re.search(r"####\s*2\.", raw, re.IGNORECASE)
        narrative = raw[: sec2_pos.start()].strip() if sec2_pos else raw.strip()

        # ── Strip the "#### 1. Diagnostic Report" heading itself ─────────
        narrative = re.sub(r"^####\s*1\..*?\n", "", narrative, count=1).strip()

        return narrative, params

    @staticmethod
    def _best_effort_parse(text: str) -> dict[str, Any]:
        """Fallback key-value extraction when JSON is malformed."""
        result: dict[str, Any] = {}
        keys = (
            "n_estimators", "max_depth", "learning_rate", "subsample",
            "colsample_bytree", "min_samples_split", "min_samples_leaf",
            "alpha", "learning_rate_init", "max_iter",
        )
        for key in keys:
            match = re.search(rf'["\']?{key}["\']?\s*:\s*([^,\n}}]+)', text)
            if not match:
                continue
            raw_val = match.group(1).strip().rstrip(",").strip('"\'')
            try:
                if raw_val.startswith("["):
                    result[key] = json.loads(raw_val)
                elif raw_val in ("null", "None", "none"):
                    result[key] = None
                elif "." in raw_val:
                    result[key] = float(raw_val)
                else:
                    result[key] = int(raw_val)
            except ValueError:
                result[key] = raw_val
        return result

    @staticmethod
    def _clean_text(text: str) -> str:
        return re.sub(r"\n{3,}", "\n\n", text.strip())
