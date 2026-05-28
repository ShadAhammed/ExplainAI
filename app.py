"""
Auto-XAI Diagnostic & Tuning Dashboard - Enterprise Edition.

Run:
    streamlit run app.py
"""

from __future__ import annotations

import os
import sys
import time
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import ConfusionMatrixDisplay

# ── Dark-theme matplotlib defaults ────────────────────────────────────────
matplotlib.rcParams.update({
    "figure.facecolor":  "#161B22",
    "axes.facecolor":    "#0D1117",
    "axes.edgecolor":    "#30363D",
    "axes.labelcolor":   "#8B949E",
    "axes.labelsize":    9,
    "axes.titlesize":    10,
    "axes.titlecolor":   "#C9D1D9",
    "axes.grid":         True,
    "grid.color":        "#21262D",
    "grid.linewidth":    0.5,
    "xtick.color":       "#8B949E",
    "xtick.labelsize":   8,
    "ytick.color":       "#8B949E",
    "ytick.labelsize":   8,
    "text.color":        "#E6EDF3",
    "legend.fontsize":   8,
    "legend.framealpha": 0.4,
    "figure.dpi":        120,
    "savefig.dpi":       120,
    "font.family":       "sans-serif",
    "font.size":         9,
})

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from auto_xai.data_loader import DataLoader
from auto_xai.llm_diagnoser import LLMDiagnoser
from auto_xai.model_trainer import ModelTrainer
from auto_xai.session import (
    STAGE_DONE,
    STAGE_IDLE,
    STAGE_LLM,
    STAGE_SHAP,
    STAGE_TRAIN,
    SessionKeys,
    clear_shap_job,
    init_session_state,
    reset_training_artifacts,
)
# re-export so type checker doesn't complain about forward reference
_DROPPED_ID_COLS = SessionKeys.DROPPED_ID_COLS
from auto_xai.xai_analyzer import XAIAnalyzer

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Auto-XAI  |  ML Diagnostic Suite",
    page_icon="⬡",
    layout="wide",
    initial_sidebar_state="expanded",
)
init_session_state()

# ── CSS ────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
html,body,[data-testid="stAppViewContainer"]{background:#0D1117!important;color:#E6EDF3!important}
[data-testid="stApp"]{background:#0D1117!important}
[data-testid="stHeader"]{background:rgba(13,17,23,.92)!important;border-bottom:1px solid #21262D;backdrop-filter:blur(6px)}
.main .block-container{padding:1.4rem 2rem 2rem;max-width:1440px}
[data-testid="stSidebar"]{background:#161B22!important;border-right:1px solid #30363D}
[data-testid="stSidebar"] *{color:#C9D1D9!important}
[data-testid="stSidebar"] h1{font-size:1.1rem!important;font-weight:700!important;color:#E6EDF3!important}
.stTabs [data-baseweb="tab-list"]{background:#161B22!important;border-bottom:1px solid #30363D!important;gap:0!important;padding:0!important}
.stTabs [data-baseweb="tab"]{background:transparent!important;border:none!important;border-bottom:2px solid transparent!important;border-radius:0!important;color:#8B949E!important;font-size:.875rem!important;font-weight:500!important;padding:.6rem 1.3rem!important;transition:color .15s,border-color .15s}
.stTabs [data-baseweb="tab"]:hover{color:#C9D1D9!important}
.stTabs [aria-selected="true"]{color:#E6EDF3!important;border-bottom:2px solid #2F81F7!important}
h1{font-size:1.45rem!important;font-weight:700!important;color:#E6EDF3!important}
h2{font-size:1.1rem!important;font-weight:600!important;color:#C9D1D9!important}
h3{font-size:.95rem!important;font-weight:600!important;color:#8B949E!important}
.page-title{font-size:1.4rem;font-weight:700;color:#E6EDF3;letter-spacing:-.01em;display:flex;align-items:center;gap:.5rem;margin-bottom:.15rem}
.page-sub{font-size:.8rem;color:#8B949E;margin-bottom:1.1rem}
[data-testid="stMetric"]{background:#161B22!important;border:1px solid #30363D!important;border-radius:8px!important;padding:.8rem 1rem!important}
[data-testid="stMetricLabel"]{color:#8B949E!important;font-size:.75rem!important}
[data-testid="stMetricValue"]{color:#E6EDF3!important;font-size:1.3rem!important;font-weight:600!important}
[data-testid="stMetricDelta"]{font-size:.75rem!important}
[data-testid="stVerticalBlockBorderWrapper"]{background:#161B22!important;border:1px solid #30363D!important;border-radius:8px!important}
.stButton>button[kind="primary"]{background:#238636!important;border:1px solid #2EA043!important;color:#fff!important;font-weight:600!important;border-radius:6px!important}
.stButton>button[kind="primary"]:hover{background:#2EA043!important}
.stButton>button[kind="secondary"]{background:#21262D!important;border:1px solid #30363D!important;color:#C9D1D9!important;border-radius:6px!important}
.stSelectbox [data-baseweb="select"]>div,.stTextInput>div>div>input,.stNumberInput>div>div>input{background:#21262D!important;border:1px solid #30363D!important;border-radius:6px!important;color:#E6EDF3!important}
.stFileUploader{background:#161B22!important;border:1px dashed #30363D!important;border-radius:8px!important;padding:.8rem!important}
[data-testid="stDataFrame"]{background:#161B22!important;border:1px solid #30363D!important;border-radius:8px!important}
.streamlit-expanderHeader{background:#161B22!important;border:1px solid #30363D!important;border-radius:6px!important;color:#8B949E!important;font-size:.82rem!important}
.streamlit-expanderContent{background:#0D1117!important;border:1px solid #21262D!important;border-top:none!important;border-radius:0 0 6px 6px!important}
.report-card{background:#161B22;border:1px solid #30363D;border-left:4px solid #2F81F7;border-radius:8px;padding:1.4rem 1.6rem;margin:.6rem 0 1.1rem;color:#C9D1D9;font-size:.9rem;line-height:1.7}
.report-card h2,.report-card h4{font-size:.9rem!important;font-weight:700!important;color:#79C0FF!important;border-bottom:1px solid #21262D;padding-bottom:.35rem;margin:1rem 0 .45rem!important;text-transform:uppercase;letter-spacing:.06em}
.report-card h2:first-child,.report-card h4:first-child{margin-top:0!important}
.report-card strong{color:#E6EDF3}
.report-card ul,.report-card ol{padding-left:1.3rem}
.report-card li{margin-bottom:.2rem}
.report-label{font-size:.7rem;font-weight:600;letter-spacing:.09em;text-transform:uppercase;color:#2F81F7;margin-bottom:.35rem}
.pill{display:inline-block;border-radius:2em;padding:.15em .65em;font-size:.72rem;font-weight:600;letter-spacing:.03em}
hr{border-color:#21262D!important}
::-webkit-scrollbar{width:5px;height:5px}
::-webkit-scrollbar-track{background:#161B22}
::-webkit-scrollbar-thumb{background:#30363D;border-radius:3px}
.pipeline-step{display:flex;align-items:center;gap:.5rem;padding:.35rem 0;font-size:.82rem;color:#8B949E}
.pipeline-step.active{color:#2F81F7;font-weight:600}
.pipeline-step.done{color:#3FB950}
.pipeline-step.error{color:#F85149}
</style>
""", unsafe_allow_html=True)


# ── Helpers ────────────────────────────────────────────────────────────────

def _sk(key: SessionKeys) -> Any:
    return st.session_state.get(key)


def _data_ready() -> bool:
    return bool(_sk(SessionKeys.DATA_READY))


def _trained() -> bool:
    return bool(_sk(SessionKeys.TRAINED))


def _pill(text: str, color: str = "#2F81F7") -> str:
    return (
        f'<span class="pill" style="background:{color}22;color:{color};'
        f'border:1px solid {color}55">{text}</span>'
    )


def _render_llm_report(markdown_text: str, label: str = "Analytics Report") -> None:
    import html as _hl
    st.markdown(f'<p class="report-label">{_hl.escape(label)}</p>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown(markdown_text or "_No narrative returned._")


# ── SHAP helpers ───────────────────────────────────────────────────────────

def _run_shap(progress_slot: Any | None = None) -> None:
    """Synchronous fast SHAP - misclassified rows only."""
    clear_shap_job()
    result    = _sk(SessionKeys.TRAINING_RESULT)
    algorithm = _sk(SessionKeys.ALGORITHM)
    analyzer  = XAIAnalyzer(algorithm)

    st.session_state[SessionKeys.SHAP_RUNNING]  = True
    st.session_state[SessionKeys.SHAP_COMPUTED] = False
    st.session_state[SessionKeys.SHAP_STATUS]   = "Initialising ..."
    st.session_state[SessionKeys.SHAP_LOG]      = []

    bar = progress_slot.progress(0.0, text="Initialising SHAP ...") if progress_slot else st.progress(0.0, text="Initialising SHAP ...")
    started = time.perf_counter()

    def on_progress(frac: float, msg: str) -> None:
        st.session_state[SessionKeys.SHAP_STATUS] = msg
        st.session_state[SessionKeys.SHAP_LOG] = [
            *st.session_state.get(SessionKeys.SHAP_LOG, []), msg
        ]
        bar.progress(frac, text=msg)

    try:
        xai = analyzer.explain(
            _sk(SessionKeys.MODEL),
            _sk(SessionKeys.X_TRAIN),
            _sk(SessionKeys.X_TEST),
            _sk(SessionKeys.FEATURE_NAMES),
            result.wrong_predictions,
            on_progress=on_progress,
        )
        elapsed = time.perf_counter() - started
        st.session_state[SessionKeys.XAI_RESULT]       = xai
        st.session_state[SessionKeys.SHAP_COMPUTED]    = True
        st.session_state[SessionKeys.SHAP_ELAPSED_SEC] = elapsed
        st.session_state[SessionKeys.SHAP_STATUS] = (
            f"{xai.explainer_type}  ·  {xai.samples_explained} row(s) explained"
        )
        st.session_state[SessionKeys.SHAP_LOG] = xai.log
        bar.progress(1.0, text="Complete")
    except Exception:
        st.session_state[SessionKeys.SHAP_STATUS] = "SHAP analysis failed."
        st.session_state[SessionKeys.SHAP_LOG] = [
            *st.session_state.get(SessionKeys.SHAP_LOG, []),
            "SHAP analysis failed.",
        ]
        st.error("SHAP analysis failed. Review the computation log or retry with fewer misclassified rows.")
    finally:
        st.session_state[SessionKeys.SHAP_RUNNING] = False
        clear_shap_job()


def _run_train() -> None:
    """Train model from current session params."""
    algo    = _sk(SessionKeys.ALGORITHM)
    trainer = ModelTrainer(algo, hyperparameters=_sk(SessionKeys.MODEL_PARAMS))
    model, result = trainer.train_and_evaluate(
        _sk(SessionKeys.X_TRAIN), _sk(SessionKeys.Y_TRAIN),
        _sk(SessionKeys.X_TEST),  _sk(SessionKeys.Y_TEST),
    )
    st.session_state[SessionKeys.MODEL]             = model
    st.session_state[SessionKeys.TRAINING_RESULT]   = result
    st.session_state[SessionKeys.MODEL_PARAMS]      = result.hyperparameters
    st.session_state[SessionKeys.BASELINE_ACCURACY] = result.accuracy
    st.session_state[SessionKeys.TRAINED]           = True
    st.session_state[SessionKeys.SHAP_COMPUTED]     = False
    st.session_state[SessionKeys.XAI_RESULT]        = None
    st.session_state[SessionKeys.LLM_DIAGNOSED]     = False


def _run_llm(progress_bar: Any) -> None:
    """Run LLM diagnosis from current SHAP + training results."""
    xai      = _sk(SessionKeys.XAI_RESULT)
    result   = _sk(SessionKeys.TRAINING_RESULT)
    analyzer = XAIAnalyzer(_sk(SessionKeys.ALGORITHM))
    wrong_shap = analyzer.instance_shap_table(xai, result.wrong_predictions)
    diagnoser  = LLMDiagnoser()
    progress_bar.progress(0.3, text="Querying Qwen 3.5 ...")
    explanation, suggested = diagnoser.diagnose_misclassifications(
        global_importance=xai.global_importance,
        wrong_instances=wrong_shap,
        hyperparameters=_sk(SessionKeys.MODEL_PARAMS),
        algorithm=_sk(SessionKeys.ALGORITHM),
        metrics={
            "accuracy": result.accuracy,
            "f1":       result.f1,
        },
        target_column=_sk(SessionKeys.TARGET_COL) or "target",
    )
    st.session_state[SessionKeys.LLM_DIAGNOSIS]        = explanation
    st.session_state[SessionKeys.LLM_SUGGESTED_PARAMS] = suggested
    st.session_state[SessionKeys.LLM_DIAGNOSED]        = True
    progress_bar.progress(1.0, text="Report ready")


def _execute_retrain_with_suggestions(suggested_params: dict[str, Any]) -> None:
    """Apply LLM-suggested hyperparameters, retrain, and run residual analysis if needed."""
    trainer = ModelTrainer(
        _sk(SessionKeys.ALGORITHM),
        hyperparameters=_sk(SessionKeys.MODEL_PARAMS),
    )
    if suggested_params:
        trainer.update_hyperparameters(suggested_params)

    bar = st.progress(0.0, text="Retraining ...")
    with st.spinner("Retraining …"):
        model, new_result = trainer.train_and_evaluate(
            _sk(SessionKeys.X_TRAIN), _sk(SessionKeys.Y_TRAIN),
            _sk(SessionKeys.X_TEST),  _sk(SessionKeys.Y_TEST),
        )
    bar.progress(0.5, text="Evaluating ...")

    baseline   = _sk(SessionKeys.BASELINE_ACCURACY) or _sk(SessionKeys.TRAINING_RESULT).accuracy
    comparison = ModelTrainer.compare_accuracy(baseline, new_result.accuracy)

    st.session_state.update({
        SessionKeys.MODEL:           model,
        SessionKeys.TRAINING_RESULT: new_result,
        SessionKeys.MODEL_PARAMS:    trainer.hyperparameters,
        SessionKeys.RETRAIN_RESULT:  new_result,
        SessionKeys.SHAP_COMPUTED:   False,
        SessionKeys.XAI_RESULT:      None,
    })
    bar.progress(1.0, text="Done")

    st.markdown("#### Retrain Performance Comparison")
    c1, c2, c3 = st.columns(3)
    c1.metric("Baseline accuracy", f"{baseline:.4f}")
    c2.metric("Updated accuracy",  f"{new_result.accuracy:.4f}",
              delta=f"{new_result.accuracy - baseline:+.4f}")
    c3.metric("Outcome", comparison)

    if len(new_result.wrong_predictions) > 0:
        st.warning(
            f"{len(new_result.wrong_predictions)} record(s) still misclassified - "
            "running outlier analysis …", icon="🔍",
        )
        try:
            az2     = XAIAnalyzer(_sk(SessionKeys.ALGORITHM))
            xai_new = az2.explain(
                model,
                _sk(SessionKeys.X_TRAIN),
                _sk(SessionKeys.X_TEST),
                _sk(SessionKeys.FEATURE_NAMES),
                new_result.wrong_predictions,
            )
            stubborn  = az2.instance_shap_table(xai_new, new_result.wrong_predictions)
            diagnoser = LLMDiagnoser()
            with st.spinner("Generating outlier analysis …"):
                narrative = diagnoser.analyze_outliers(
                    stubborn, _sk(SessionKeys.ALGORITHM)
                )
            st.session_state[SessionKeys.OUTLIER_ANALYSIS] = narrative
        except ConnectionError as exc:
            st.error(str(exc))
        except Exception:
            st.error("Post-retrain outlier analysis failed. The retrained model is still available.")
    else:
        st.success("Retrained model achieves perfect classification on the test set.", icon="✅")
        st.session_state[SessionKeys.OUTLIER_ANALYSIS] = ""


def _do_auto_split(
    df: pd.DataFrame,
    target_col: str,
    algorithm: str,
    index_cols: list[str] | None = None,
) -> bool:
    """Split data and store in session; return True on success."""
    try:
        loader = DataLoader(df, target_col, index_columns=index_cols)
        split  = loader.split()
        st.session_state[SessionKeys.X_TRAIN]         = split.X_train
        st.session_state[SessionKeys.X_TEST]          = split.X_test
        st.session_state[SessionKeys.Y_TRAIN]         = split.y_train
        st.session_state[SessionKeys.Y_TEST]          = split.y_test
        st.session_state[SessionKeys.FEATURE_NAMES]   = split.feature_names
        st.session_state[SessionKeys.DATA_READY]      = True
        st.session_state[SessionKeys.MODEL_PARAMS]    = ModelTrainer.default_hyperparameters(algorithm)
        st.session_state[SessionKeys.DROPPED_ID_COLS] = split.dropped_id_columns
        return True
    except Exception as exc:
        st.error(f"Data preparation failed: {exc}")
        return False


# ── Hyperparameter widget ──────────────────────────────────────────────────

def _render_hyperparam_editor(algorithm: str) -> dict[str, Any]:
    """
    Render editable number/text inputs for each hyperparameter.
    Returns the edited dict; does NOT write to session state directly.
    """
    current: dict[str, Any] = dict(
        _sk(SessionKeys.MODEL_PARAMS)
        or ModelTrainer.default_hyperparameters(algorithm)
    )
    updated: dict[str, Any] = {}

    _INT_PARAMS   = {"n_estimators", "max_depth", "min_samples_split", "min_samples_leaf", "max_iter", "random_state"}
    _FLOAT_PARAMS = {"learning_rate", "subsample", "colsample_bytree", "alpha", "learning_rate_init"}

    cols = st.columns(3)
    col_idx = 0
    for key, val in current.items():
        if key in ("random_state", "eval_metric"):
            updated[key] = val
            continue
        with cols[col_idx % 3]:
            if key == "hidden_layer_sizes":
                raw = st.text_input(
                    "hidden_layer_sizes (comma-separated)",
                    value=",".join(str(x) for x in val) if isinstance(val, (tuple, list)) else str(val),
                    key=f"hp_{key}",
                )
                try:
                    updated[key] = tuple(int(x.strip()) for x in raw.split(",") if x.strip())
                except ValueError:
                    updated[key] = val
            elif key == "max_depth":
                depth_val = val if val is not None else 0
                new_val = st.number_input(
                    "max_depth (0 = unlimited)",
                    min_value=0, max_value=50,
                    value=int(depth_val),
                    step=1,
                    key=f"hp_{key}",
                )
                updated[key] = None if new_val == 0 else int(new_val)
            elif key == "activation":
                updated[key] = st.selectbox(
                    "activation",
                    options=["relu", "tanh", "logistic"],
                    index=["relu", "tanh", "logistic"].index(val) if val in ["relu", "tanh", "logistic"] else 0,
                    key=f"hp_{key}",
                )
            elif key in _INT_PARAMS:
                updated[key] = st.number_input(
                    key,
                    min_value=1, max_value=10000,
                    value=int(val) if val is not None else 1,
                    step=1,
                    key=f"hp_{key}",
                )
            elif key in _FLOAT_PARAMS:
                updated[key] = st.number_input(
                    key,
                    min_value=0.0001, max_value=10.0,
                    value=float(val),
                    step=0.01,
                    format="%.4f",
                    key=f"hp_{key}",
                )
            else:
                updated[key] = val
        col_idx += 1
    return updated


# ── SHAP plots ─────────────────────────────────────────────────────────────

def _plot_global_importance(xai: Any) -> None:
    """Compact, high-resolution horizontal bar chart - top 12 features max."""
    top = xai.global_importance.head(min(12, len(xai.global_importance)))
    n = len(top)
    if n == 0:
        st.info("No feature importance data available.")
        return

    row_h   = 0.32          # height per bar row in inches
    fig_h   = max(2.4, n * row_h + 0.8)
    fig_w   = 6.0           # fixed width keeps bars narrow and readable

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=130)
    fig.patch.set_facecolor("#161B22")
    ax.set_facecolor("#0D1117")

    feats  = top["feature"].tolist()[::-1]
    scores = top["mean_abs_shap"].tolist()[::-1]

    # Gradient: brightest bar = highest importance
    max_s  = max(scores) or 1.0
    bar_colors = [
        f"#{max(0, int(47  * (s / max_s))):02x}"
        f"{max(0, int(129 * (s / max_s))):02x}"
        f"{max(0, int(247 * (s / max_s))):02x}"
        for s in scores
    ]

    bars = ax.barh(feats, scores, color=bar_colors, height=0.58, edgecolor="none")
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=6.5, color="#8B949E",
                 fontfamily="monospace")

    ax.set_xlabel("Mean Driver Score", fontsize=7.5, color="#8B949E", labelpad=4)
    ax.set_title("Global Feature Driver Ranking", fontsize=9,
                 color="#C9D1D9", pad=6, fontweight="semibold")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#30363D")
    ax.tick_params(axis="y", length=0, labelsize=7.5, pad=4)
    ax.tick_params(axis="x", labelsize=7, colors="#8B949E")
    ax.xaxis.set_major_locator(plt.MaxNLocator(nbins=5, prune="both"))
    ax.set_xlim(right=max_s * 1.15)
    fig.tight_layout(pad=0.8)

    # render at a fixed pixel width so it never looks blown-up
    st.pyplot(fig, use_container_width=False)
    plt.close(fig)


def _plot_waterfall(xai: Any, row: pd.Series, title: str) -> None:
    analyzer = XAIAnalyzer(_sk(SessionKeys.ALGORITHM))
    fig = analyzer.waterfall_plot(xai, row, title)
    # Re-style the figure that comes back
    fig.set_facecolor("#161B22")
    for ax in fig.axes:
        ax.set_facecolor("#0D1117")
        ax.tick_params(labelsize=7.5)
        ax.xaxis.label.set_size(8)
        ax.title.set_size(9)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(pad=1.2)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⬡  Auto-XAI Suite")
    st.caption("Diagnostics · Explainability · AI Tuning")
    st.divider()

    stage = _sk(SessionKeys.PIPELINE_STAGE) or STAGE_IDLE

    def _step(icon: str, label: str, active: bool, done: bool) -> None:
        cls = "done" if done else ("active" if active else "")
        st.markdown(
            f'<div class="pipeline-step {cls}">{icon} {label}</div>',
            unsafe_allow_html=True,
        )

    _step("①", "Data & Configuration",
          active=not _data_ready(),
          done=_data_ready())
    _step("②", "Model Training",
          active=stage == STAGE_TRAIN,
          done=_trained())
    _step("③", "SHAP Analysis",
          active=stage == STAGE_SHAP,
          done=bool(_sk(SessionKeys.SHAP_COMPUTED)))
    _step("④", "Deep Analysis",
          active=stage == STAGE_LLM,
          done=bool(_sk(SessionKeys.LLM_DIAGNOSED)))
    st.divider()

    if _trained():
        tr   = _sk(SessionKeys.TRAINING_RESULT)
        algo = _sk(SessionKeys.ALGORITHM) or "-"
        st.markdown(f"**Model:** {algo}")
        c1, c2 = st.columns(2)
        c1.metric("Accuracy", f"{tr.accuracy:.3f}")
        c2.metric("F1",       f"{tr.f1:.3f}")
        st.metric("Misclassified", len(tr.wrong_predictions))


# ── Page header ────────────────────────────────────────────────────────────
st.markdown(
    '<div class="page-title">⬡ &nbsp;Auto-XAI Diagnostic &amp; Tuning Suite</div>'
    '<div class="page-sub">Machine Learning · Explainability · AI-Assisted Optimisation</div>',
    unsafe_allow_html=True,
)

tab_data, tab_train, tab_xai, tab_llm = st.tabs([
    "  Data & Setup  ",
    "  Training & Eval  ",
    "  XAI  ",
    "  Deep Analysis  ",
])


# ══════════════════════════════════════════════════════════════════════════
# TAB 1 - Data & Setup
# ══════════════════════════════════════════════════════════════════════════
with tab_data:
    st.markdown("### Dataset & Configuration")

    col_up, col_stat = st.columns([2, 1])
    with col_up:
        uploaded = st.file_uploader(
            "Upload dataset (CSV or Excel)",
            type=["csv", "xlsx", "xls"],
        )

    df_raw: pd.DataFrame | None = _sk(SessionKeys.DF_RAW)

    if uploaded is not None:
        try:
            df_new = DataLoader.from_uploaded_file(uploaded.getvalue(), uploaded.name)
            # Only reset when a different file is uploaded
            if df_raw is None or not df_new.equals(df_raw):
                st.session_state[SessionKeys.DF_RAW] = df_new
                df_raw = df_new
                reset_training_artifacts()
                st.session_state[SessionKeys.DATA_READY] = False
        except Exception as exc:
            st.error(f"Could not read file: {exc}")

    if df_raw is not None:
        with col_stat:
            st.markdown("**Overview**")
            st.metric("Rows",    f"{df_raw.shape[0]:,}")
            st.metric("Columns", df_raw.shape[1])

        st.dataframe(df_raw.head(8), use_container_width=True)

        # ── Column role assignment ─────────────────────────────────────────
        st.markdown("#### Column Roles")
        cfg1, cfg2, cfg3 = st.columns(3)

        with cfg1:
            target_col = st.selectbox(
                "Output label (target)",
                options=list(df_raw.columns),
                index=len(df_raw.columns) - 1,
                key="sel_target",
                help="The column the model will learn to predict.",
            )

        with cfg2:
            # Auto-suggest ID columns (exclude target) as defaults
            auto_ids = DataLoader.detect_id_columns(df_raw, target_col)
            prev_index_cols = _sk(SessionKeys.INDEX_COLS) or auto_ids
            # Constrain to columns that still exist and are not the target
            valid_choices = [c for c in df_raw.columns if c != target_col]
            safe_defaults = [c for c in prev_index_cols if c in valid_choices]
            index_cols = st.multiselect(
                "Index / identifier columns",
                options=valid_choices,
                default=safe_defaults,
                key="sel_index",
                help=(
                    "Columns that are row identifiers (case ID, UUID, etc.). "
                    "They will be excluded from model training. "
                    "Columns not listed here and not the target are treated as features."
                ),
            )

        with cfg3:
            algorithm = st.selectbox(
                "ML algorithm",
                options=list(ModelTrainer.ALGORITHMS),
                index=2,
                key="sel_algo",
            )

        # Derived feature preview
        feature_preview = [
            c for c in df_raw.columns
            if c != target_col and c not in index_cols
        ]
        st.caption(
            f"Features ({len(feature_preview)}): "
            + (", ".join(f"`{f}`" for f in feature_preview[:10])
               + (" …" if len(feature_preview) > 10 else ""))
        )

        # ── Detect config changes → reset + re-split ───────────────────────
        prev_target     = _sk(SessionKeys.TARGET_COL)
        prev_algo       = _sk(SessionKeys.ALGORITHM)
        prev_index_saved = _sk(SessionKeys.INDEX_COLS) or []
        config_changed  = (
            prev_target != target_col
            or prev_algo != algorithm
            or sorted(prev_index_saved) != sorted(index_cols)
        )

        if config_changed:
            st.session_state[SessionKeys.TARGET_COL] = target_col
            st.session_state[SessionKeys.ALGORITHM]  = algorithm
            st.session_state[SessionKeys.INDEX_COLS] = index_cols
            reset_training_artifacts()
            st.session_state[SessionKeys.DATA_READY] = False

        # Auto-split whenever data or config is fresh
        if not _data_ready():
            st.session_state[SessionKeys.TARGET_COL] = target_col
            st.session_state[SessionKeys.ALGORITHM]  = algorithm
            st.session_state[SessionKeys.INDEX_COLS] = index_cols
            _do_auto_split(df_raw, target_col, algorithm, index_cols=index_cols)

        if _data_ready():
            X_tr = _sk(SessionKeys.X_TRAIN)
            X_te = _sk(SessionKeys.X_TEST)
            feat = _sk(SessionKeys.FEATURE_NAMES) or []
            dropped = _sk(SessionKeys.DROPPED_ID_COLS) or []
            c1, c2, c3 = st.columns(3)
            c1.metric("Train rows",  f"{len(X_tr):,}")
            c2.metric("Test rows",   f"{len(X_te):,}")
            c3.metric("Features",    len(feat))
            if dropped:
                st.warning(
                    f"Auto-removed {len(dropped)} identifier column(s) before training: "
                    f"`{'`, `'.join(dropped)}`",
                    icon="🗑️",
                )
            st.success("80/20 split ready - configure hyperparameters below, then go to **Training & Eval**.")

        # ── Hyperparameter editor ──────────────────────────────────────────
        algo_now = _sk(SessionKeys.ALGORITHM) or algorithm
        with st.expander("⚙  Hyperparameter Configuration", expanded=False):
            st.caption(
                "Edit parameters below. Changes take effect when you click "
                "**Run Full Pipeline** or **Train Model** on the next tab."
            )
            edited = _render_hyperparam_editor(algo_now)
            if st.button("Apply Parameters", key="apply_hp"):
                st.session_state[SessionKeys.MODEL_PARAMS] = edited
                # Hyperparameter change → need to retrain
                st.session_state[SessionKeys.TRAINED]       = False
                st.session_state[SessionKeys.SHAP_COMPUTED] = False
                st.session_state[SessionKeys.LLM_DIAGNOSED] = False
                st.session_state[SessionKeys.PIPELINE_STAGE] = STAGE_TRAIN
                st.success("Parameters saved. Run the pipeline to retrain.")

    else:
        st.info("Upload a CSV or Excel file (.xlsx / .xls) to get started.", icon="📂")


# ══════════════════════════════════════════════════════════════════════════
# TAB 2 - Training & Eval
# ══════════════════════════════════════════════════════════════════════════
with tab_train:
    st.markdown("### Model Training & Performance")

    if not _data_ready():
        st.warning("Upload a dataset in **Data & Setup** first.", icon="⚠️")
    else:
        algo = _sk(SessionKeys.ALGORITHM)
        st.markdown(f"**Algorithm:** {algo}")

        with st.expander("Current hyperparameters", expanded=False):
            st.json(_sk(SessionKeys.MODEL_PARAMS) or {})

        # ── Single "Run Full Pipeline" button ─────────────────────────────
        col_run, col_just_train = st.columns([2, 1])
        with col_run:
            run_all = st.button(
                "▶  Run Full Pipeline  (Train → SHAP → Deep Analysis)",
                type="primary",
                key="run_all_btn",
                help="Runs all three stages automatically.",
            )
        with col_just_train:
            just_train = st.button(
                "Train only",
                key="train_only_btn",
                help="Train and evaluate without SHAP / LLM.",
            )

        # ── Execute requested stage ────────────────────────────────────────
        if run_all or just_train:
            stage_bar = st.progress(0.0, text="Starting pipeline ...")

            # Stage 1: Train
            st.session_state[SessionKeys.PIPELINE_STAGE] = STAGE_TRAIN
            stage_bar.progress(0.05, text="Training model ...")
            with st.spinner("Training …"):
                _run_train()
            stage_bar.progress(0.33, text="Training complete.")

            if run_all:
                # Stage 2: SHAP
                st.session_state[SessionKeys.PIPELINE_STAGE] = STAGE_SHAP
                _run_shap(stage_bar)
                stage_bar.progress(0.66, text="SHAP complete.")

                # Stage 3: LLM
                st.session_state[SessionKeys.PIPELINE_STAGE] = STAGE_LLM
                stage_bar.progress(0.70, text="Running Deep Analysis …")
                try:
                    _run_llm(stage_bar)
                except ConnectionError as exc:
                    st.error(str(exc))
                    st.info("Ensure Ollama is running: `ollama pull qwen3.5`")

                st.session_state[SessionKeys.PIPELINE_STAGE] = STAGE_DONE
                stage_bar.progress(1.0, text="Pipeline complete.")
                st.success("All stages complete. Review results in the tabs above.")
            else:
                st.session_state[SessionKeys.PIPELINE_STAGE] = STAGE_IDLE
                stage_bar.progress(1.0, text="Training complete.")
                st.success("Training complete.")

        # ── Results display ────────────────────────────────────────────────
        if _trained():
            result = _sk(SessionKeys.TRAINING_RESULT)
            m1, m2, m3 = st.columns(3)
            m1.metric("Accuracy",      f"{result.accuracy:.4f}")
            m2.metric("F1-Score",      f"{result.f1:.4f}")
            m3.metric("Misclassified", len(result.wrong_predictions))

            st.markdown("#### Confusion Matrix")
            fig_cm, ax = plt.subplots(figsize=(3.8, 3.2))
            ConfusionMatrixDisplay(result.confusion).plot(ax=ax, cmap="Blues", colorbar=False)
            ax.set_title("Test Set", fontsize=9)
            ax.tick_params(labelsize=7.5)
            for label in ax.get_xticklabels() + ax.get_yticklabels():
                label.set_fontsize(7.5)
            fig_cm.tight_layout(pad=1.0)
            st.pyplot(fig_cm, use_container_width=False)
            plt.close(fig_cm)

            st.markdown("#### Prediction Breakdown")
            col_ok, col_bad = st.columns(2)
            with col_ok:
                st.markdown(
                    "**Correct predictions** &nbsp;" + _pill(str(len(result.correct_predictions)), "#3FB950"),
                    unsafe_allow_html=True,
                )
                st.dataframe(result.correct_predictions.head(50), use_container_width=True)
            with col_bad:
                st.markdown(
                    "**Misclassifications** &nbsp;" + _pill(str(len(result.wrong_predictions)), "#F85149"),
                    unsafe_allow_html=True,
                )
                st.dataframe(result.wrong_predictions.head(50), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════
# TAB 3 - XAI
# ══════════════════════════════════════════════════════════════════════════
with tab_xai:
    st.markdown("### XAI")

    if not _trained():
        st.warning("Run training in **Training & Eval** first.", icon="⚠️")
    else:
        result    = _sk(SessionKeys.TRAINING_RESULT)
        algorithm = _sk(SessionKeys.ALGORITHM)
        n_test    = len(_sk(SessionKeys.X_TEST))
        n_wrong   = len(result.wrong_predictions)

        st.caption(XAIAnalyzer.estimate_message(algorithm, n_test, n_wrong))

        if not _sk(SessionKeys.SHAP_COMPUTED):
            if st.button("Run Feature Analysis", type="primary", key="shap_standalone"):
                _run_shap()

        if _sk(SessionKeys.SHAP_COMPUTED):
            xai = _sk(SessionKeys.XAI_RESULT)
            elapsed = _sk(SessionKeys.SHAP_ELAPSED_SEC)
            st.success(
                f"Analysis ready · {_sk(SessionKeys.SHAP_STATUS)}"
                + (f" · {elapsed:.1f}s" if elapsed else ""),
                icon="✅",
            )

            with st.expander("Computation log", expanded=False):
                st.code("\n".join(_sk(SessionKeys.SHAP_LOG) or []), language=None)

            st.markdown("#### Global Feature Drivers")
            _plot_global_importance(xai)

            with st.expander("Full driver score table", expanded=False):
                st.dataframe(xai.global_importance, use_container_width=True, hide_index=True)

            if n_wrong == 0:
                st.success("No misclassifications - local waterfall analysis not required.", icon="✅")
            else:
                st.markdown("#### Local Analysis - Misclassified Records")
                for i in range(min(3, n_wrong)):
                    row   = result.wrong_predictions.iloc[i]
                    title = f"Record {i+1}  ·  actual={int(row['y_true'])}  ·  predicted={int(row['y_pred'])}"
                    with st.expander(title, expanded=(i == 0)):
                        _plot_waterfall(xai, row, title)


# ══════════════════════════════════════════════════════════════════════════
# TAB 4 - Deep Analysis
# ══════════════════════════════════════════════════════════════════════════
with tab_llm:
    st.markdown("### Deep Analysis")

    if not _trained():
        st.warning("Run training first.", icon="⚠️")
    elif not _sk(SessionKeys.SHAP_COMPUTED):
        st.warning("Run Feature Analysis in the XAI tab first.", icon="⚠️")
    else:
        st.caption("Powered by **Qwen 3.5** via Ollama - structured as a senior ML engineering review.")

        if not _sk(SessionKeys.LLM_DIAGNOSED):
            if st.button("Generate Deep Analysis", type="primary"):
                bar = st.progress(0.0, text="Preparing ...")
                try:
                    _run_llm(bar)
                except ConnectionError as exc:
                    st.error(str(exc))
                    st.info("Ensure Ollama is running: `ollama pull qwen3.5`")

        if _sk(SessionKeys.LLM_DIAGNOSED):
            _render_llm_report(
                _sk(SessionKeys.LLM_DIAGNOSIS),
                label="Deep Analysis Report",
            )

            with st.expander("Proposed model parameters (JSON)", expanded=False):
                st.json(_sk(SessionKeys.LLM_SUGGESTED_PARAMS) or {})

            suggested_params = _sk(SessionKeys.LLM_SUGGESTED_PARAMS) or {}

            st.checkbox(
                "Confirm: apply suggested hyperparameters and replace the current model",
                key="confirm_retrain",
            )
            if st.button(
                "Apply Recommendations & Retrain",
                type="primary",
                disabled=not st.session_state.get("confirm_retrain", False),
            ):
                _execute_retrain_with_suggestions(suggested_params)

        if _sk(SessionKeys.OUTLIER_ANALYSIS):
            _render_llm_report(
                _sk(SessionKeys.OUTLIER_ANALYSIS),
                label="Residual Misclassification Analysis - Post-Retrain Review",
            )
