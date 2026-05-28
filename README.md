# ExplainAI

**A self-hosted diagnostic suite that tells you not just what your model predicted - but exactly why it was wrong, and what to do about it.**

Most ML tools stop at accuracy metrics. ExplainAI goes further: it traces each misclassification back to the specific features that caused it, presents the findings in plain language, and proposes concrete parameter adjustments to fix the underlying problem — all without sending your data to a third party.

---

## What It Does

### 1. Intelligent Data Preparation
Upload any tabular dataset (CSV or Excel). The system automatically detects and excludes identifier columns (UUIDs, case IDs, row keys) so they never pollute your features. You select the output label; everything else becomes a candidate feature. An 80/20 stratified split is applied immediately — no manual steps.

### 2. Multi-Algorithm Training
Train one of three classifiers — XGBoost, Random Forest, or a Multi-Layer Perceptron — with a single click. Hyperparameters are fully adjustable through a structured interface before or between runs. Accuracy, F1-score, and a confusion matrix are reported instantly after training.

### 3. Feature Driver Analysis (XAI)
The explainability engine calculates driver scores for every feature, ranking them by their influence on the model's decisions. For each misclassified record, a local waterfall chart shows exactly which features pushed the model toward the wrong answer and by how much. Tree-based models use TreeExplainer; neural networks use an occlusion method — both are fast enough for interactive use.

### 4. AI-Assisted Deep Analysis
A local large language model reads the SHAP failure patterns and produces a structured diagnostic report written at Director level: what the model got wrong, why it got it wrong (data noise, boundary confusion, class imbalance), and a ranked set of hyperparameter changes to address the root cause. The suggested parameters can be applied and the model retrained in one click. If misclassifications persist after retraining, a residual outlier analysis is generated automatically.

---

## Who This Is For

- Data scientists who want explainability built into the training loop, not bolted on afterwards.
- ML engineers debugging production models and needing traceable, auditable explanations.
- Technical leads reviewing model behaviour before deployment approval.
- Any team that cannot send sensitive data to a cloud API and needs all inference to run locally.

---

## Key Design Decisions

| Decision | Rationale |
|---|---|
| Fully local inference | No data leaves the machine. No API keys. No usage limits. |
| Misclassifications only for local XAI | Computing explanations for every test record is unnecessary and slow. Only failures matter for diagnostics. |
| Structured LLM output | The diagnostic report follows a strict format so the JSON hyperparameter block can be parsed and applied programmatically — no copy-pasting. |
| Identifier column auto-exclusion | UUID and case-ID columns with near-unique values are silently removed before feature engineering. They would otherwise dominate the model and corrupt SHAP scores. |
| Single-run pipeline | Training, explanation, and diagnosis execute in sequence with one button. Intermediate results are cached so switching tabs does not retrigger computation. |

---

## Prerequisites

1. **Python 3.10 or later**
2. **Ollama** — local LLM runtime: [https://ollama.com/download](https://ollama.com/download)
3. The Qwen 3.5 model pulled locally:
   ```
   ollama pull qwen3.5
   ```

---

## Installation

```bash
git clone https://github.com/ShadAhammed/ExplainAI.git
cd ExplainAI
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

---

## Running the Dashboard

Ensure Ollama is running (`ollama serve`), then:

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## Workflow

| Step | Tab | What Happens |
|---|---|---|
| 1 | **Data & Setup** | Upload dataset, assign target and index columns, review auto-detected features |
| 2 | **Training & Eval** | Adjust hyperparameters if needed, click Run Full Pipeline |
| 3 | **XAI** | Review global feature rankings and per-record waterfall explanations |
| 4 | **Deep Analysis** | Read AI diagnostic report, apply suggested parameters, retrain with one click |

---

## Project Structure

```
ExplainAI/
├── app.py                   # Dashboard UI and pipeline orchestration
├── auto_xai/
│   ├── data_loader.py       # Data ingestion, ID detection, preprocessing, splitting
│   ├── model_trainer.py     # XGBoost / MLP / Random Forest training and evaluation
│   ├── xai_analyzer.py      # SHAP driver scores and waterfall plots
│   ├── llm_diagnoser.py     # LLM prompt construction, response parsing
│   └── session.py           # Centralised session-state key registry
├── data/
│   └── sample_classification.csv
├── requirements.txt
└── .streamlit/
    └── config.toml          # Dark theme configuration
```

---

## Data Format

- CSV (`.csv`) or Excel (`.xlsx`, `.xls`)
- One column as the classification target (binary or multiclass; string labels are encoded automatically)
- Numeric and/or categorical feature columns
- Identifier columns (UUIDs, case IDs) are detected and removed automatically; you can also specify them manually

---

## License

MIT
