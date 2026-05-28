"""Centralized Streamlit session-state keys and initialization."""

from __future__ import annotations

from enum import Enum
from typing import Any

import streamlit as st


class SessionKeys(str, Enum):
    """Canonical keys for ``st.session_state``."""

    DF_RAW = "df_raw"
    TARGET_COL = "target_col"
    ALGORITHM = "algorithm"
    FEATURE_NAMES = "feature_names"
    X_TRAIN = "X_train"
    X_TEST = "X_test"
    Y_TRAIN = "y_train"
    Y_TEST = "y_test"
    DATA_READY = "data_ready"
    MODEL = "model"
    MODEL_PARAMS = "model_params"
    PIPELINE = "pipeline"
    TRAINING_RESULT = "training_result"
    XAI_RESULT = "xai_result"
    LLM_DIAGNOSIS = "llm_diagnosis"
    LLM_SUGGESTED_PARAMS = "llm_suggested_params"
    BASELINE_ACCURACY = "baseline_accuracy"
    RETRAIN_RESULT = "retrain_result"
    OUTLIER_ANALYSIS = "outlier_analysis"
    TRAINED = "trained"
    SHAP_COMPUTED = "shap_computed"
    SHAP_RUNNING = "shap_running"
    SHAP_STATUS = "shap_status"
    SHAP_LOG = "shap_log"
    SHAP_ELAPSED_SEC = "shap_elapsed_sec"
    SHAP_JOB_ACTIVE = "shap_job_active"
    SHAP_JOB_INDICES = "shap_job_indices"
    SHAP_JOB_CURSOR = "shap_job_cursor"
    SHAP_JOB_ROW_SHAP = "shap_job_row_shap"
    SHAP_JOB_LOG = "shap_job_log"
    SHAP_JOB_STARTED_AT = "shap_job_started_at"
    LLM_DIAGNOSED = "llm_diagnosed"
    # pipeline auto-run trigger
    PIPELINE_STAGE = "pipeline_stage"
    DROPPED_ID_COLS = "dropped_id_cols"
    # user-selected index / identifier columns (excluded from features)
    INDEX_COLS = "index_cols"


# Pipeline stage constants
STAGE_IDLE     = "idle"
STAGE_TRAIN    = "train"
STAGE_SHAP     = "shap"
STAGE_LLM      = "llm"
STAGE_DONE     = "done"


def init_session_state() -> None:
    """Initialize defaults once per browser session."""
    defaults: dict[str, Any] = {
        SessionKeys.DF_RAW: None,
        SessionKeys.TARGET_COL: None,
        SessionKeys.ALGORITHM: "Random Forest",
        SessionKeys.FEATURE_NAMES: [],
        SessionKeys.X_TRAIN: None,
        SessionKeys.X_TEST: None,
        SessionKeys.Y_TRAIN: None,
        SessionKeys.Y_TEST: None,
        SessionKeys.DATA_READY: False,
        SessionKeys.MODEL: None,
        SessionKeys.MODEL_PARAMS: {},
        SessionKeys.PIPELINE: None,
        SessionKeys.TRAINING_RESULT: None,
        SessionKeys.XAI_RESULT: None,
        SessionKeys.LLM_DIAGNOSIS: "",
        SessionKeys.LLM_SUGGESTED_PARAMS: {},
        SessionKeys.BASELINE_ACCURACY: None,
        SessionKeys.RETRAIN_RESULT: None,
        SessionKeys.OUTLIER_ANALYSIS: "",
        SessionKeys.TRAINED: False,
        SessionKeys.SHAP_COMPUTED: False,
        SessionKeys.SHAP_RUNNING: False,
        SessionKeys.SHAP_STATUS: "Awaiting computation",
        SessionKeys.SHAP_LOG: [],
        SessionKeys.SHAP_ELAPSED_SEC: None,
        SessionKeys.SHAP_JOB_ACTIVE: False,
        SessionKeys.SHAP_JOB_INDICES: [],
        SessionKeys.SHAP_JOB_CURSOR: 0,
        SessionKeys.SHAP_JOB_ROW_SHAP: {},
        SessionKeys.SHAP_JOB_LOG: [],
        SessionKeys.SHAP_JOB_STARTED_AT: None,
        SessionKeys.LLM_DIAGNOSED: False,
        SessionKeys.PIPELINE_STAGE: STAGE_IDLE,
        SessionKeys.DROPPED_ID_COLS: [],
        SessionKeys.INDEX_COLS: [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_training_artifacts() -> None:
    """Clear model-dependent state when data or algorithm changes."""
    st.session_state[SessionKeys.MODEL] = None
    st.session_state[SessionKeys.PIPELINE] = None
    st.session_state[SessionKeys.TRAINING_RESULT] = None
    st.session_state[SessionKeys.XAI_RESULT] = None
    st.session_state[SessionKeys.LLM_DIAGNOSIS] = ""
    st.session_state[SessionKeys.LLM_SUGGESTED_PARAMS] = {}
    st.session_state[SessionKeys.BASELINE_ACCURACY] = None
    st.session_state[SessionKeys.RETRAIN_RESULT] = None
    st.session_state[SessionKeys.OUTLIER_ANALYSIS] = ""
    st.session_state[SessionKeys.TRAINED] = False
    st.session_state[SessionKeys.SHAP_COMPUTED] = False
    st.session_state[SessionKeys.SHAP_RUNNING] = False
    st.session_state[SessionKeys.SHAP_STATUS] = "Awaiting computation"
    st.session_state[SessionKeys.SHAP_LOG] = []
    st.session_state[SessionKeys.SHAP_ELAPSED_SEC] = None
    st.session_state[SessionKeys.SHAP_JOB_ACTIVE] = False
    st.session_state[SessionKeys.SHAP_JOB_INDICES] = []
    st.session_state[SessionKeys.SHAP_JOB_CURSOR] = 0
    st.session_state[SessionKeys.SHAP_JOB_ROW_SHAP] = {}
    st.session_state[SessionKeys.SHAP_JOB_LOG] = []
    st.session_state[SessionKeys.SHAP_JOB_STARTED_AT] = None
    st.session_state[SessionKeys.LLM_DIAGNOSED] = False
    st.session_state[SessionKeys.PIPELINE_STAGE] = STAGE_IDLE
    st.session_state[SessionKeys.DROPPED_ID_COLS] = []
    st.session_state[SessionKeys.INDEX_COLS] = []


def clear_shap_job() -> None:
    """Stop an in-flight incremental SHAP job."""
    st.session_state[SessionKeys.SHAP_JOB_ACTIVE] = False
    st.session_state[SessionKeys.SHAP_RUNNING] = False
    st.session_state[SessionKeys.SHAP_JOB_INDICES] = []
    st.session_state[SessionKeys.SHAP_JOB_CURSOR] = 0
    st.session_state[SessionKeys.SHAP_JOB_ROW_SHAP] = {}
    st.session_state[SessionKeys.SHAP_JOB_LOG] = []
    st.session_state[SessionKeys.SHAP_JOB_STARTED_AT] = None
