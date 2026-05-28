# Auto-XAI Diagnostic & Tuning Dashboard

Streamlit application that trains classification models, explains predictions with SHAP, and uses a local **Llama 3.2** model (via **Ollama**) to diagnose failures, suggest hyperparameters, retrain, and analyze stubborn outliers.

## Architecture

```
AIExplanator/
├── app.py                      # Streamlit UI (4 tabs)
├── auto_xai/
│   ├── data_loader.py          # DataLoader — CSV ingest, 80/20 split
│   ├── model_trainer.py        # ModelTrainer — XGB / MLP / RF
│   ├── xai_analyzer.py         # XAIAnalyzer — SHAP global & local plots
│   ├── llm_diagnoser.py        # LLMDiagnoser — Ollama prompts & JSON parse
│   └── session.py              # Session state keys & lifecycle
└── requirements.txt
```

## Prerequisites

1. **Python 3.10+**
2. **Ollama** installed and running: [https://ollama.com](https://ollama.com)
3. Pull the model:

```bash
ollama pull llama3.2
```

## Install & Run

```bash
cd E:\AIExplanator
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Workflow

| Tab | Action |
|-----|--------|
| **1. Data & Setup** | Upload CSV or Excel (.xlsx/.xls), select target & algorithm, create 80/20 split |
| **2. Training & Eval** | Train model, view accuracy/F1/confusion matrix, correct vs wrong rows |
| **3. XAI Analysis** | SHAP summary + waterfall plots for up to 3 wrong predictions |
| **4. LLM Auto-Tuning** | Llama diagnoses failures, outputs JSON hyperparameters, retrain & compare |

## Data Requirements

- CSV or Excel (``.csv``, ``.xlsx``, ``.xls``) with numeric and/or categorical features
- One column designated as the **classification target**
- Binary or multiclass labels (strings are label-encoded)

## Notes

- `st.session_state` caches splits, models, and SHAP results so tab switches do not retrain automatically.
- MLP uses `KernelExplainer` (slower); tree models use `TreeExplainer`.
- Ollama calls are wrapped in `try/except`; the UI shows a clear message if the server is down.

## Existing TuneAI Project

The `TuneAI/` subdirectory is a separate multi-model comparison suite (Excel-based, seven classifiers). This dashboard is independent and lives at the repository root.
