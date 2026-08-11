# ExplainAI

A local Streamlit dashboard for training tabular classifiers, explaining misclassifications with SHAP-based driver scores, and using a local LLM to propose hyperparameter changes that you can apply and retrain with.

No training data or SHAP context is sent to an external API. Inference for the diagnostic step runs through Ollama on your machine.

## Overview

When a classification model fails on the holdout set, accuracy and a confusion matrix rarely tell you *why*. ExplainAI closes that gap by wiring four stages into one interactive pipeline:

1. Prepare tabular data (CSV or Excel), drop identifier columns, and create an 80/20 stratified split.
2. Train XGBoost, Random Forest, or an MLP, then separate correct and incorrect predictions.
3. Rank features globally and explain individual misclassified rows with TreeExplainer (trees) or an occlusion method (MLP).
4. Pass failure patterns to a local LLM, parse a diagnostic narrative plus JSON hyperparameters, retrain, and optionally analyze residual errors.

The UI is organized into four tabs: **Data & Setup**, **Training & Eval**, **XAI**, and **Deep Analysis**. A single **Run Full Pipeline** control runs train → explain → diagnose in sequence. Intermediate results stay in Streamlit session state so switching tabs does not recompute everything.

## Why I built this

I kept running into the same workflow: train a model, look at metrics, open a notebook for SHAP, then paste snippets into a chat model and hope the tuning advice was usable. That loop is slow, and it is easy to leak data when the LLM lives in the cloud.

ExplainAI packages that loop into one local application. The explainability path is deliberately scoped to misclassified rows (capped locally) so interactive use stays responsive. KernelExplainer is not used for the MLP path for that reason. The LLM step returns structured JSON so suggested parameters can be applied without copy-paste.

## Key capabilities

- **Column role control.** You choose the target and optional index/ID columns. High-cardinality ID-like columns can be auto-detected and excluded before one-hot encoding.
- **Editable hyperparameters.** Defaults ship per algorithm. You can edit them in the UI before training or after an LLM suggestion.
- **Fast local explanations.** Global ranking uses model importances or coefficients. Local explanations run only on wrong predictions, with a 120s timeout that returns partial results if needed.
- **Structured LLM diagnostics.** Prompts include current hyperparameters, target name, and top SHAP drivers per sampled misclassification. The response is split into a report and a JSON parameter block.
- **Retrain with confirmation.** Applying LLM suggestions replaces the current model only after an explicit confirmation checkbox. Baseline vs updated accuracy is shown side by side.
- **Residual analysis.** If misclassifications remain after retrain, a second LLM pass summarizes shared patterns and likely causes.

## Architecture

```mermaid
flowchart LR
    Upload[CSV / Excel] --> Loader[DataLoader]
    Loader --> Split[80/20 split]
    Split --> Trainer[ModelTrainer]
    Trainer --> Metrics[Metrics and wrong rows]
    Metrics --> XAI[XAIAnalyzer]
    XAI --> LLM[LLMDiagnoser]
    LLM --> Retrain[Optional retrain]
    Retrain --> Residual[Residual analysis]
```

| Module | Responsibility |
|---|---|
| `app.py` | Streamlit UI, pipeline orchestration, plots, session wiring |
| `auto_xai/data_loader.py` | File ingest, ID detection, imputation, encoding, scaling, split |
| `auto_xai/model_trainer.py` | XGBoost / MLP / Random Forest train and evaluate |
| `auto_xai/xai_analyzer.py` | Global drivers, TreeExplainer / occlusion, waterfall charts |
| `auto_xai/llm_diagnoser.py` | Ollama prompts, model name resolution, JSON parsing |
| `auto_xai/session.py` | Typed session keys and reset helpers |

## Tech stack

- Python 3.10+
- Streamlit for the UI
- pandas, NumPy, scikit-learn, XGBoost
- SHAP for tree explanations
- matplotlib for charts
- Ollama Python client for local LLM calls (default preference: Qwen 3.5, with fallbacks to other installed models)

## Getting started

### Prerequisites

1. Python 3.10 or later
2. [Ollama](https://ollama.com/download) installed and running
3. A local model. Preferred:

```bash
ollama pull qwen3.5
```

If Qwen 3.5 is not installed, the app selects from other installed models in a fixed preference order.

### Install and run

```bash
git clone https://github.com/ShadAhammed/ExplainAI.git
cd ExplainAI
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

Open the URL printed in the terminal (usually `http://localhost:8501`).

A small sample file is included at `data/sample_classification.csv` for a quick smoke test.

## Typical workflow

1. Upload a dataset and set the **output label** and **index columns**.
2. Choose an algorithm and optionally edit hyperparameters.
3. Click **Run Full Pipeline** (or train only, then run XAI / Deep Analysis separately).
4. Review metrics, wrong rows, and feature driver charts.
5. Read the Deep Analysis report. Confirm and apply suggested parameters if you want a retrain.

## Data expectations

- Formats: `.csv`, `.xlsx`, `.xls`
- One classification target (binary or multiclass; string labels are encoded)
- Numeric and categorical features are supported
- Identifier columns should be marked as index columns or allowed to be auto-dropped. Otherwise UUID-like fields can explode into useless one-hot features.

## Project layout

```
ExplainAI/
├── app.py
├── auto_xai/
│   ├── data_loader.py
│   ├── model_trainer.py
│   ├── xai_analyzer.py
│   ├── llm_diagnoser.py
│   └── session.py
├── data/
│   └── sample_classification.csv
├── .streamlit/
│   └── config.toml
└── requirements.txt
```

## What this demonstrates

- End-to-end ML tooling in a modular OOP layout with typed session state
- Practical XAI choices that stay interactive (misclassified-row focus, no KernelExplainer in the UI path)
- Prompt design and response parsing so LLM output can drive a retrain loop
- Local-only diagnostics when data cannot leave the workstation

## Limitations

- Classification only. No regression or ranking path.
- Deep Analysis quality depends on Ollama availability and the installed model.
- LLM hyperparameter suggestions are advisory. They can improve or degrade accuracy. Always compare baseline vs retrain metrics.
- Local explanations cover a capped set of misclassified rows, not the full test set.
- There is no automated test suite in this repository yet.

## License

MIT

Built by [Abu Shad Ahammed](https://github.com/ShadAhammed)
