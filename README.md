# ExplainAI

A local-first ML diagnostic dashboard that trains classifiers, explains predictions with SHAP driver scores, and uses a local LLM to diagnose misclassifications and suggest hyperparameter improvements - all without sending data to any external service.

---

## Capabilities

| Stage | What it does |
|---|---|
| **Data & Setup** | Ingests CSV or Excel, auto-detects and excludes identifier columns, assigns an 80/20 stratified split on target selection |
| **Training** | Trains XGBoost, Random Forest, or MLP with configurable hyperparameters; reports accuracy, F1, and confusion matrix |
| **XAI** | Computes global feature driver rankings and per-record waterfall explanations for misclassified rows |
| **Deep Analysis** | Local LLM reads SHAP failure patterns, produces a structured diagnostic report, returns JSON hyperparameter suggestions, applies and retrains in one click |

---

## How the pipeline works

One button - **Run Full Pipeline** - runs all four stages in sequence. Progress is reported at each stage. Results are cached across tab switches; nothing reruns unless you change hyperparameters or upload new data.

If records remain misclassified after retraining with the suggested parameters, a residual outlier analysis is generated automatically.

---

## Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com/download) installed and running
- Qwen model pulled locally:

```
ollama pull qwen3.5
```

---

## Installation

```bash
git clone https://github.com/ShadAhammed/ExplainAI.git
cd ExplainAI
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501).

---

## Data format

- CSV (`.csv`) or Excel (`.xlsx`, `.xls`)
- One column as the classification target - binary or multiclass; string labels are encoded automatically
- Identifier columns (UUIDs, case IDs) are excluded automatically; overridable via the Index Columns selector on the Data tab

---

## Project structure

```
ExplainAI/
├── app.py                   # UI layout and pipeline orchestration
├── auto_xai/
│   ├── data_loader.py       # Ingestion, ID-column detection, preprocessing, split
│   ├── model_trainer.py     # XGBoost / MLP / Random Forest training and evaluation
│   ├── xai_analyzer.py      # SHAP driver scores and waterfall charts
│   ├── llm_diagnoser.py     # LLM prompt construction and response parsing
│   └── session.py           # Session state key registry
├── data/
│   └── sample_classification.csv
└── requirements.txt
```

---

## License

MIT - Built by Abu Shad Ahammed
