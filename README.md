# ExplainAI

Most ML dashboards show you an accuracy number and call it a day. This one doesn't.

ExplainAI is built around a simple frustration: you train a model, it misclassifies records, and you have no idea why. Was it a bad feature? Noisy data? The wrong tree depth? Usually you just guess, tweak something, retrain, and hope. This tool tries to break that loop by actually showing you which features drove each wrong prediction — and then asking an AI to read those patterns and suggest what to fix.

Everything runs locally. No cloud, no API keys, no data leaving your machine.

---

## What you get

**Automated data prep** — Upload a CSV or Excel file and pick your target column. The tool figures out which columns are identifiers (UUIDs, case IDs, that sort of thing) and drops them before training. You can override it if needed. An 80/20 split happens automatically; there's no button for it because there shouldn't be one.

**Three classifiers** — XGBoost, Random Forest, and a basic MLP. Pick one, adjust the hyperparameters if you want (there's a proper input form, not a JSON text box), and run. You get accuracy, F1, a confusion matrix, and a breakdown of which records were right and which were wrong.

**Feature explanations that actually make sense** — For each misclassified record, you get a horizontal bar chart showing which features pushed the model in the wrong direction and by how much. Tree models use TreeExplainer. The neural net uses an occlusion method. Both are fast enough to not make you wait. Global feature rankings are shown as well so you can see which inputs the model leans on most overall.

**An AI that reads the failures and tells you what to change** — This is the part that took the most work to get right. A local LLM looks at the SHAP patterns from the misclassified records and writes a diagnostic report: what went wrong, why the model was confused, and a specific set of hyperparameter values to try. Those values come back as JSON so they can be applied directly. One click to apply, one click to retrain, and the numbers are compared side by side. If records are still wrong after retraining, a second pass of outlier analysis kicks in automatically.

---

## A few things worth knowing before you start

The LLM diagnostic is only as good as the failure patterns it receives. If your model has zero misclassifications on the test set, there's nothing to analyze — which is a good problem to have. If it has very few (say, 1 or 2), the report will be brief.

Identifier columns with UUIDs get detected automatically based on name patterns and cardinality, but the detection isn't perfect. If something slips through and ends up in your feature list, you can remove it from the Index Columns selector on the Data tab and re-run.

The pipeline runs sequentially: train, then explain, then diagnose. Each stage shows a progress bar. You don't need to switch tabs to trigger the next step — the "Run Full Pipeline" button does all three.

---

## Setup

You need Python 3.10+, Ollama installed locally, and the Qwen model pulled:

```
ollama pull qwen3.5
```

Then:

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

## Project layout

```
ExplainAI/
├── app.py                   # UI and pipeline wiring
├── auto_xai/
│   ├── data_loader.py       # Ingestion, ID detection, preprocessing, split
│   ├── model_trainer.py     # XGBoost / MLP / Random Forest
│   ├── xai_analyzer.py      # Driver scores and waterfall charts
│   ├── llm_diagnoser.py     # LLM prompt building and response parsing
│   └── session.py           # Session state key definitions
├── data/
│   └── sample_classification.csv
└── requirements.txt
```

---

## Data requirements

CSV or Excel. One column as the target. Everything else is treated as a feature unless you flag it as an index column. Binary or multiclass — string labels get encoded automatically.

---

## License

MIT
