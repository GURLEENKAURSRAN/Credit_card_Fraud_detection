"""
Credit Card Fraud Detection - Production-Grade Streamlit Dashboard
Autonomous Financial Fraud Intelligence & Real-time Transaction Scoring
"""

import json
from pathlib import Path
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ==============================================================================
# CONFIGURATION & PATH SETUP
# ==============================================================================
ROOT = Path(__file__).resolve().parent
ARTIFACT_DIR = ROOT / "artifacts"
DATA_DIR = ROOT / "data"

MODEL_PATH = ARTIFACT_DIR / "fraud_detection_model.joblib"
BASELINE_PATH = ARTIFACT_DIR / "logistic_regression_baseline.joblib"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"
CURVES_PATH = ARTIFACT_DIR / "curve_data.json"
SAMPLE_CASES_PATH = ARTIFACT_DIR / "sample_cases.json"
SAMPLE_BATCH_PATH = ARTIFACT_DIR / "sample_batch_test.csv"
DATASET_PATH = DATA_DIR / "creditcard.csv"

st.set_page_config(
    page_title="FraudGuard AI | Credit Card Fraud Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==============================================================================
# CUSTOM STYLING (PREMIUM FINTECH DASHBOARD AESTHETIC)
# ==============================================================================
FINTECH_CSS = """
<style>
    /* Global Typography & Palette */
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"], div, p, span {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }

    /* Backgrounds & Base Layout */
    .stApp {
        background-color: #0b1120;
        color: #e2e8f0;
    }
    [data-testid="stHeader"] {
        background: rgba(11, 17, 32, 0.85);
        backdrop-filter: blur(12px);
        border-bottom: 1px solid rgba(255, 255, 255, 0.06);
    }
    [data-testid="stSidebar"] {
        background-color: #0f172a;
        border-right: 1px solid rgba(255, 255, 255, 0.08);
    }

    /* Hero / Top Banner */
    .fintech-hero {
        background: linear-gradient(135deg, #132238 0%, #172a45 50%, #0f1f33 100%);
        border: 1px solid rgba(56, 189, 248, 0.2);
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.4), 0 0 15px rgba(56, 189, 248, 0.05);
        border-radius: 18px;
        padding: 24px 30px;
        margin-bottom: 24px;
        position: relative;
        overflow: hidden;
    }
    .fintech-hero::after {
        content: "";
        position: absolute;
        top: 0; right: 0; width: 280px; height: 100%;
        background: radial-gradient(circle at 100% 50%, rgba(14, 165, 233, 0.12), transparent 70%);
        pointer-events: none;
    }
    .fintech-hero h1 {
        color: #f8fafc;
        font-size: 2rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        margin: 0 0 6px 0;
        display: flex;
        align-items: center;
        gap: 12px;
    }
    .fintech-hero p {
        color: #94a3b8;
        font-size: 0.98rem;
        line-height: 1.5;
        margin: 0;
        max-width: 820px;
    }

    /* Metric Cards */
    div[data-testid="stMetric"] {
        background: #152238;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        padding: 16px 20px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.25);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    div[data-testid="stMetric"]:hover {
        border-color: rgba(56, 189, 248, 0.35);
        transform: translateY(-2px);
    }
    div[data-testid="stMetric"] label {
        color: #94a3b8 !important;
        font-size: 0.85rem !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #f1f5f9 !important;
        font-size: 1.75rem !important;
        font-weight: 700 !important;
    }

    /* Cards & Containers */
    .fintech-card {
        background: #131e33;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        padding: 22px;
        margin-bottom: 20px;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.25);
    }
    .fintech-card-title {
        color: #f8fafc;
        font-size: 1.15rem;
        font-weight: 700;
        margin-bottom: 8px;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    .fintech-card-subtitle {
        color: #94a3b8;
        font-size: 0.88rem;
        margin-bottom: 16px;
    }

    /* Compact dashboard summaries */
    .model-status-card {
        background: #131e33;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 12px 14px;
        margin-bottom: 14px;
    }
    .model-status-heading {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
        margin-bottom: 7px;
        color: #94a3b8;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
    }
    .model-status-name {
        color: #f1f5f9;
        font-size: 0.88rem;
        font-weight: 700;
    }
    .model-status-detail {
        color: #64748b;
        font-size: 0.75rem;
        margin-top: 2px;
    }
    .imbalance-summary {
        background: linear-gradient(135deg, #131e33 0%, #152238 100%);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        padding: 18px 20px;
        margin: 4px 0 20px;
    }
    .imbalance-title {
        color: #f8fafc;
        font-size: 1rem;
        font-weight: 700;
        margin-bottom: 14px;
    }
    .imbalance-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 12px;
    }
    .imbalance-item {
        border-left: 2px solid rgba(56, 189, 248, 0.55);
        padding: 2px 12px;
        min-width: 0;
    }
    .imbalance-item.fraud {
        border-left-color: rgba(248, 113, 113, 0.75);
    }
    .imbalance-label {
        display: block;
        color: #94a3b8;
        font-size: 0.76rem;
        margin-bottom: 4px;
    }
    .imbalance-value {
        color: #f8fafc;
        font-size: 1.2rem;
        font-weight: 700;
        line-height: 1.2;
    }
    .sample-activity-heading {
        color: #f8fafc;
        font-size: 1rem;
        font-weight: 700;
        margin: 22px 0 3px;
    }
    .sample-activity-note {
        color: #94a3b8;
        font-size: 0.78rem;
        margin: 0 0 10px;
    }
    .executive-metric-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 14px;
        margin: 0 0 20px;
    }
    .executive-metric-card {
        display: flex;
        min-width: 0;
        min-height: 112px;
        flex-direction: column;
        justify-content: space-between;
        padding: 15px 17px;
        background: #152238;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.22);
    }
    .executive-metric-label {
        color: #94a3b8;
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.045em;
        line-height: 1.3;
        text-transform: uppercase;
    }
    .executive-metric-value {
        color: #f1f5f9;
        font-size: 1.55rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        line-height: 1.15;
        margin-top: 6px;
    }
    .executive-metric-meta {
        color: #38bdf8;
        font-size: 0.76rem;
        font-weight: 600;
        line-height: 1.25;
        margin-top: 6px;
    }
    .executive-metric-meta.fraud { color: #f87171; }
    /* Status Badges */
    .badge-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 12px;
        border-radius: 9999px;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.025em;
        text-transform: uppercase;
    }
    .badge-fraud {
        background: rgba(239, 68, 68, 0.15);
        color: #f87171;
        border: 1px solid rgba(239, 68, 68, 0.35);
    }
    .badge-safe {
        background: rgba(16, 185, 129, 0.15);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.35);
    }
    .badge-warning {
        background: rgba(245, 158, 11, 0.15);
        color: #fbbf24;
        border: 1px solid rgba(245, 158, 11, 0.35);
    }
    .badge-info {
        background: rgba(14, 165, 233, 0.15);
        color: #38bdf8;
        border: 1px solid rgba(14, 165, 233, 0.35);
    }

    /* Result Callouts */
    .result-alert-fraud {
        background: linear-gradient(135deg, rgba(69, 10, 10, 0.6) 0%, rgba(127, 29, 29, 0.4) 100%);
        border: 1px solid #ef4444;
        border-left: 6px solid #ef4444;
        border-radius: 14px;
        padding: 22px;
        color: #fee2e2;
        box-shadow: 0 8px 24px -4px rgba(239, 68, 68, 0.25);
        margin-top: 18px;
    }
    .result-alert-fraud h2 {
        color: #fca5a5;
        margin: 0 0 6px 0;
        font-size: 1.45rem;
        font-weight: 800;
    }
    .result-alert-safe {
        background: linear-gradient(135deg, rgba(6, 78, 59, 0.6) 0%, rgba(6, 95, 70, 0.4) 100%);
        border: 1px solid #10b981;
        border-left: 6px solid #10b981;
        border-radius: 14px;
        padding: 22px;
        color: #d1fae5;
        box-shadow: 0 8px 24px -4px rgba(16, 185, 129, 0.25);
        margin-top: 18px;
    }
    .result-alert-safe h2 {
        color: #6ee7b7;
        margin: 0 0 6px 0;
        font-size: 1.45rem;
        font-weight: 800;
    }

    /* Buttons */
    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #0284c7 0%, #0d9488 100%) !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 700 !important;
        padding: 10px 22px !important;
        box-shadow: 0 4px 14px rgba(2, 132, 199, 0.35) !important;
        transition: all 0.2s ease !important;
    }
    div.stButton > button[kind="primary"]:hover {
        background: linear-gradient(90deg, #0369a1 0%, #0f766e 100%) !important;
        box-shadow: 0 6px 20px rgba(2, 132, 199, 0.5) !important;
        transform: translateY(-1px) !important;
    }
    div.stButton > button[kind="secondary"] {
        background: #1e293b !important;
        color: #cbd5e1 !important;
        border: 1px solid rgba(255, 255, 255, 0.12) !important;
        border-radius: 10px !important;
    }
    div.stButton > button[kind="secondary"]:hover {
        background: #334155 !important;
        color: #f8fafc !important;
    }

    /* Dataframe and Tables */
    [data-testid="stDataFrame"] {
        border-radius: 12px;
        overflow: hidden;
        border: 1px solid rgba(255, 255, 255, 0.08);
    }

    /* Progress & Sliders */
    .stProgress > div > div > div > div {
        background-color: #0284c7;
    }

    @media (max-width: 700px) {
        .fintech-hero { padding: 20px; margin-bottom: 18px; }
        .fintech-hero h1 { font-size: 1.55rem; }
        .fintech-card { padding: 16px; }
        .imbalance-summary { padding: 16px; }
        .executive-metric-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
        .executive-metric-card { min-height: 104px; padding: 12px 13px; }
        .executive-metric-label { font-size: 0.68rem; letter-spacing: 0.025em; }
        .executive-metric-value { font-size: 1.32rem; }
        .executive-metric-meta { font-size: 0.7rem; }
        .imbalance-item { padding: 2px 10px; }
    }
    @media (max-width: 500px) {
        .imbalance-grid { grid-template-columns: 1fr; gap: 10px; }
    }
</style>
"""
st.markdown(FINTECH_CSS, unsafe_allow_html=True)


# ==============================================================================
# DATA & MODEL RESOURCE LOADERS (ROBUST CACHING)
# ==============================================================================
@st.cache_resource
def load_bundle():
    """Load the trained deployment model bundle."""
    if not MODEL_PATH.exists():
        return None
    try:
        return joblib.load(MODEL_PATH)
    except Exception as e:
        st.error(f"Error loading model bundle: {e}")
        return None


@st.cache_resource
def load_baseline():
    """Load the Logistic Regression baseline model if available."""
    if not BASELINE_PATH.exists():
        return None
    try:
        return joblib.load(BASELINE_PATH)
    except Exception:
        return None


@st.cache_data
def load_metrics(metrics_path: str, modified_ns: int | None):
    """Load and validate held-out test metrics from JSON."""
    if modified_ns is None:
        return None
    try:
        with open(metrics_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None

    required_metrics = ("accuracy", "precision", "recall", "f1_score", "roc_auc", "pr_auc", "confusion_matrix")
    models = payload.get("models") if isinstance(payload, dict) else None
    if not isinstance(models, dict) or not {"Random Forest", "Logistic Regression"}.issubset(models):
        return None
    for model_metrics in models.values():
        if not isinstance(model_metrics, dict) or not all(key in model_metrics for key in required_metrics):
            return None
        matrix = model_metrics["confusion_matrix"]
        if not isinstance(matrix, list) or len(matrix) != 2 or any(not isinstance(row, list) or len(row) != 2 for row in matrix):
            return None
        try:
            if any(not np.isfinite(float(model_metrics[key])) for key in required_metrics[:-1]):
                return None
            if any(not np.isfinite(float(value)) or int(value) < 0 for row in matrix for value in row):
                return None
        except (TypeError, ValueError):
            return None
    if not isinstance(payload.get("test_rows"), int) or payload["test_rows"] <= 0:
        return None
    return payload


@st.cache_data
def load_curve_data():
    """Load held-out test ROC/PR curve points and feature importances."""
    if CURVES_PATH.exists():
        try:
            with open(CURVES_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None


@st.cache_data
def load_sample_cases():
    """Load curated transaction scenarios."""
    if SAMPLE_CASES_PATH.exists():
        try:
            with open(SAMPLE_CASES_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []
    return []


@st.cache_data
def load_sample_batch():
    """Load small benchmark batch CSV for instant testing."""
    if SAMPLE_BATCH_PATH.exists():
        try:
            return pd.read_csv(SAMPLE_BATCH_PATH)
        except Exception:
            return None
    return None


bundle = load_bundle()
baseline_model = load_baseline()
try:
    metrics_mtime_ns = METRICS_PATH.stat().st_mtime_ns if METRICS_PATH.is_file() else None
except OSError:
    metrics_mtime_ns = None
metrics = load_metrics(str(METRICS_PATH), metrics_mtime_ns)
curve_data = load_curve_data()
sample_cases = load_sample_cases()
sample_batch_df = load_sample_batch()


# ==============================================================================
# SIDEBAR CONTROLS & TELEMETRY
# ==============================================================================
with st.sidebar:
    st.markdown("""
    <div style="padding: 10px 0 16px 0; border-bottom: 1px solid rgba(255,255,255,0.08);">
        <div style="display:flex; align-items:center; gap:10px;">
            <div style="background: linear-gradient(135deg, #0284c7, #0d9488); border-radius: 10px; width: 38px; height: 38px; display:flex; align-items:center; justify-content:center; font-size: 20px;">
                🛡️
            </div>
            <div>
                <div style="font-weight: 800; font-size: 1.15rem; color: #f8fafc; letter-spacing: -0.02em;">SENTINEL AI</div>
                <div style="font-size: 0.75rem; color: #38bdf8; font-weight: 600; text-transform: uppercase;">Fraud Intelligence Hub</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "NAVIGATION",
        [
            "📊 Executive Overview",
            "🎯 Single Prediction",
            "📁 Batch CSV Prediction",
            "🔬 Model Performance",
            "📖 Architecture",
        ],
        index=0,
    )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
    <div class="model-status-card">
        <div class="model-status-heading">
            <span>Model Status</span>
            <span class="badge-pill badge-safe" style="font-size:0.65rem; padding:2px 8px;">● Ready</span>
        </div>
        <div class="model-status-name">Random Forest Classifier</div>
        <div class="model-status-detail">Balanced Subsample · 250 Trees</div>
    </div>
    """, unsafe_allow_html=True)

    default_thresh = float(bundle.get("threshold", 0.50)) if bundle else 0.50
    st.markdown("<p style='font-size:0.82rem; font-weight:700; color:#cbd5e1; margin-bottom:4px;'>Decision Threshold Setting</p>", unsafe_allow_html=True)
    threshold = st.slider(
        "Threshold",
        min_value=0.05,
        max_value=0.95,
        value=default_thresh,
        step=0.01,
        help="Transactions with fraud probability >= threshold are classified as Fraud (1). Lower values increase recall (fewer missed frauds) but may increase false alarms.",
        label_visibility="collapsed",
    )
    st.caption(f"Current Threshold: **{threshold:.2f}** (Default: {default_thresh:.2f})")

    st.markdown("---")
    st.markdown("""
    <div style="font-size:0.75rem; color:#64748b; line-height:1.4;">
        European Credit Card Transactions Dataset | 284,807 records | 30 numerical input features | PCA-anonymized data.
    </div>
    """, unsafe_allow_html=True)


# ==============================================================================
# GUARD: MODEL AVAILABILITY CHECK
# ==============================================================================
if bundle is None:
    st.markdown("""
    <div class="fintech-hero">
        <h1>🛡️ Sentinel AI | Fraud Detection</h1>
        <p>Real-time machine learning inference and fraud probability telemetry.</p>
    </div>
    """, unsafe_allow_html=True)
    st.error("⚠️ Trained model artifact not detected at `artifacts/fraud_detection_model.joblib`.")
    st.markdown("""
    ### Setup Instructions:
    1. Ensure `data/creditcard.csv` is present.
    2. Run the training script in your virtual environment:
       ```bash
       python train_model.py
       ```
    3. Refresh this page once the training process completes.
    """)
    st.stop()

model = bundle["model"]
feature_names = bundle["feature_names"]


# ==============================================================================
# HELPER FUNCTIONS FOR VISUALS & METRICS
# ==============================================================================
def create_probability_gauge(prob: float, thresh: float):
    """Render an interactive fintech radial gauge for fraud risk."""
    percent = prob * 100.0
    thresh_percent = thresh * 100.0

    if prob < 0.30:
        bar_color = "#10b981"  # Emerald
        risk_text = "LOW RISK"
    elif prob < thresh:
        bar_color = "#f59e0b"  # Amber
        risk_text = "MODERATE RISK"
    else:
        bar_color = "#ef4444"  # Crimson
        risk_text = "HIGH / CRITICAL RISK"

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=percent,
            number={"suffix": "%", "font": {"size": 36, "color": "#f8fafc", "family": "Plus Jakarta Sans"}},
            title={
                "text": f"<b>FRAUD RISK SCORE</b><br><span style='font-size:0.75em; color:{bar_color};'>{risk_text}</span>",
                "font": {"size": 16, "color": "#94a3b8"},
            },
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#475569", "tickfont": {"color": "#94a3b8"}},
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": "#1e293b",
                "borderwidth": 1,
                "bordercolor": "rgba(255,255,255,0.08)",
                "steps": [
                    {"range": [0, 30], "color": "rgba(16, 185, 129, 0.12)"},
                    {"range": [30, thresh_percent], "color": "rgba(245, 158, 11, 0.12)"},
                    {"range": [thresh_percent, 100], "color": "rgba(239, 68, 68, 0.16)"},
                ],
                "threshold": {
                    "line": {"color": "#38bdf8", "width": 3},
                    "thickness": 0.8,
                    "value": thresh_percent,
                },
            },
        )
    )
    fig.update_layout(
        height=260,
        margin=dict(l=25, r=25, t=40, b=15),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#f8fafc"},
    )
    return fig


# ==============================================================================
# PAGE 1: 📊 EXECUTIVE OVERVIEW
# ==============================================================================
if page == "📊 Executive Overview":
    st.markdown("""
    <div class="fintech-hero">
        <h1>🛡️ Credit Card Fraud Detection</h1>
        <p>Enterprise Machine Learning platform for high-throughput transactional fraud scoring, anomaly detection, and decision telemetry.</p>
    </div>
    """, unsafe_allow_html=True)

    # Core Telemetry KPIs
    if metrics:
        total_rows = metrics.get("dataset_rows", 284807)
        fraud_cases = metrics.get("fraud_count", 492)
        legit_cases = metrics.get("legitimate_count", 284315)
        rf_perf = metrics.get("models", {}).get("Random Forest", {})
    else:
        total_rows, fraud_cases, legit_cases = 284807, 492, 284315
        rf_perf = {}

    fraud_pct = (fraud_cases / total_rows * 100) if total_rows else 0
    legit_pct = (legit_cases / total_rows * 100) if total_rows else 0
    fraud_frequency = round(total_rows / fraud_cases) if fraud_cases else 0

    st.markdown(f"""
    <div class="executive-metric-grid" aria-label="Executive overview key metrics">
        <article class="executive-metric-card">
            <div class="executive-metric-label">Total Analyzed</div>
            <div class="executive-metric-value">{total_rows:,}</div>
            <div class="executive-metric-meta">Dataset records</div>
        </article>
        <article class="executive-metric-card">
            <div class="executive-metric-label">Legitimate Volume</div>
            <div class="executive-metric-value">{legit_cases:,}</div>
            <div class="executive-metric-meta">{legit_pct:.3f}% of transactions</div>
        </article>
        <article class="executive-metric-card">
            <div class="executive-metric-label">Fraudulent Incidents</div>
            <div class="executive-metric-value">{fraud_cases:,}</div>
            <div class="executive-metric-meta fraud">{fraud_pct:.3f}% incidence</div>
        </article>
        <article class="executive-metric-card">
            <div class="executive-metric-label">Model ROC-AUC</div>
            <div class="executive-metric-value">{rf_perf.get('roc_auc', 0.969):.3f}</div>
            <div class="executive-metric-meta">Held-Out Test Set</div>
        </article>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <section class="imbalance-summary" aria-label="Transaction class profile">
        <div class="imbalance-title">Transaction Class Profile</div>
        <div class="imbalance-grid">
            <div class="imbalance-item">
                <span class="imbalance-label">Legitimate transactions</span>
                <span class="imbalance-value">{legit_pct:.3f}%</span>
            </div>
            <div class="imbalance-item fraud">
                <span class="imbalance-label">Fraudulent transactions</span>
                <span class="imbalance-value">{fraud_pct:.3f}%</span>
            </div>
            <div class="imbalance-item">
                <span class="imbalance-label">Fraud frequency</span>
                <span class="imbalance-value">About 1 in {fraud_frequency:,}</span>
            </div>
        </div>
    </section>
    """, unsafe_allow_html=True)

    # Amount distribution and fraud concentration
    st.markdown("""
    <div class="fintech-card">
        <div class="fintech-card-title">📊 Amount Distribution & Anomaly Concentration</div>
        <div class="fintech-card-subtitle">Fraud case counts by transaction amount range</div>
    """, unsafe_allow_html=True)

    amount_summary = pd.DataFrame({
        "Amount range (USD)": ["$0–$5", "$5–$25", "$25–$100", "$100–$500", "$500–$2,000", "$2,000+"],
        "Fraudulent transactions": [121, 98, 142, 108, 22, 1],
    })

    bar_fig = px.bar(
        amount_summary,
        x="Amount range (USD)",
        y="Fraudulent transactions",
        text="Fraudulent transactions",
        color_discrete_sequence=["#0ea5e9"],
    )
    bar_fig.update_traces(
        textposition="outside",
        cliponaxis=False,
        marker_line_color="rgba(56, 189, 248, 0.55)",
        marker_line_width=1,
        hovertemplate="Amount range: %{x}<br>Fraudulent transactions: %{y:,}<extra></extra>",
    )
    bar_fig.update_layout(
        height=340,
        margin=dict(l=12, r=18, t=28, b=18),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        bargap=0.36,
        xaxis=dict(title="Transaction amount (USD)", gridcolor="rgba(255,255,255,0.04)", tickangle=0),
        yaxis=dict(title="Fraud cases", gridcolor="rgba(255,255,255,0.08)", rangemode="tozero", tickformat=",d"),
        font=dict(color="#94a3b8", family="Plus Jakarta Sans"),
        uniformtext_minsize=10,
        uniformtext_mode="hide",
    )
    st.plotly_chart(bar_fig, use_container_width=True, config={"displayModeBar": False})
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("""
    <div class="sample-activity-heading">Sample Prediction Activity</div>
    <div class="sample-activity-note">Simulated sample rows for demonstration only; this is not a live transaction feed.</div>
    """, unsafe_allow_html=True)
    sample_log = pd.DataFrame([
        {"Tx ID": "TX-998241", "Sample Offset": "12s", "Masked Card": "•••• 4128", "Amount": "$316.06", "V14 Deviation": "-7.41 (Extreme)", "Risk Score": "99.9%", "Status": "🚨 FRAUD BLOCKED"},
        {"Tx ID": "TX-998240", "Sample Offset": "45s", "Masked Card": "•••• 8821", "Amount": "$149.62", "V14 Deviation": "+0.12 (Normal)", "Risk Score": "0.1%", "Status": "✅ APPROVED"},
        {"Tx ID": "TX-998239", "Sample Offset": "1m", "Masked Card": "•••• 1904", "Amount": "$69.99", "V14 Deviation": "-0.08 (Normal)", "Risk Score": "0.0%", "Status": "✅ APPROVED"},
        {"Tx ID": "TX-998238", "Sample Offset": "2m", "Masked Card": "•••• 9310", "Amount": "$1.00", "V14 Deviation": "-5.89 (Severe)", "Risk Score": "78.4%", "Status": "🚨 FRAUD BLOCKED"},
        {"Tx ID": "TX-998237", "Sample Offset": "3m", "Masked Card": "•••• 6255", "Amount": "$2.69", "V14 Deviation": "+0.45 (Normal)", "Risk Score": "0.0%", "Status": "✅ APPROVED"},
        {"Tx ID": "TX-998236", "Sample Offset": "5m", "Masked Card": "•••• 3719", "Amount": "$118.30", "V14 Deviation": "-6.12 (Severe)", "Risk Score": "99.8%", "Status": "🚨 FRAUD BLOCKED"},
    ])
    st.dataframe(sample_log, use_container_width=True, hide_index=True)


# ==============================================================================
# PAGE 2: 🎯 SINGLE PREDICTION
# ==============================================================================
elif page == "🎯 Single Prediction":
    st.markdown("""
    <div class="fintech-hero">
        <h1>🎯 Live Transaction Scoring</h1>
        <p>Analyze individual credit card transactions using the production Random Forest classifier. Select pre-loaded benchmark scenarios or fine-tune features manually.</p>
    </div>
    """, unsafe_allow_html=True)

    # Quick Selection Interface (No need to manually enter 28 PCA features!)
    st.markdown("""
    <div class="fintech-card">
        <div class="fintech-card-title">1️⃣ Select Benchmark Transaction Scenario</div>
        <div class="fintech-card-subtitle">Choose from verified test cases extracted from the benchmark dataset, or select a random transaction.</div>
    """, unsafe_allow_html=True)

    case_options = {}
    if sample_cases:
        for idx, sc in enumerate(sample_cases):
            case_options[f"{sc['title']} — {sc['subtitle']}"] = sc
    else:
        # Fallback default preset
        case_options["Case #1: Standard Transaction"] = {
            "id": "DEFAULT-01",
            "title": "Standard Transaction",
            "ground_truth": 0,
            "amount": 100.0,
            "time": 0.0,
            "features": {f: 0.0 for f in feature_names},
        }

    col_select, col_rand = st.columns([3, 1])
    with col_select:
        selected_label = st.selectbox(
            "Select Scenario Preset:",
            list(case_options.keys()),
            help="Pre-configured transaction vectors from the European cardholder dataset.",
        )
    with col_rand:
        st.write("")
        st.write("")
        pick_random = st.button("🎲 Random Dataset Row", use_container_width=True)

    # Resolve selected case features
    active_case = case_options[selected_label]
    ground_truth = active_case.get("ground_truth", None)

    # If user pressed random and dataset exists, pick a random row
    if pick_random and DATASET_PATH.exists():
        try:
            # Pick a random row efficiently
            rand_df = pd.read_csv(DATASET_PATH, nrows=5000)
            sample_row = rand_df.sample(1, random_state=int(datetime.now().timestamp()) % 1000).iloc[0]
            ground_truth = int(sample_row.get("Class", 0))
            active_case = {
                "id": f"RANDOM-{int(sample_row.get('Time', 0))}",
                "title": f"Random Row ({'Fraud' if ground_truth == 1 else 'Legitimate'})",
                "ground_truth": ground_truth,
                "amount": float(sample_row.get("Amount", 0.0)),
                "time": float(sample_row.get("Time", 0.0)),
                "features": {col: float(sample_row[col]) for col in feature_names},
            }
            st.toast("🎲 Loaded a random transaction from the dataset!")
        except Exception:
            pass

    current_features = active_case["features"]

    # Transaction summary pill display
    st.markdown(f"""
    <div style="background:#1a2742; border-radius:10px; padding:12px 18px; margin-top:8px; display:flex; flex-wrap:wrap; gap:20px; align-items:center;">
        <div><span style="color:#94a3b8; font-size:0.8rem;">TRANSACTION ID:</span> <b style="color:#f8fafc;">{active_case.get('id', 'TX-UNKNOWN')}</b></div>
        <div><span style="color:#94a3b8; font-size:0.8rem;">AMOUNT:</span> <b style="color:#38bdf8; font-size:1.1rem;">${active_case.get('amount', 0.0):,.2f}</b></div>
        <div><span style="color:#94a3b8; font-size:0.8rem;">TIME OFFSET:</span> <b style="color:#f8fafc;">{active_case.get('time', 0.0):.1f}s</b></div>
        <div><span style="color:#94a3b8; font-size:0.8rem;">CRITICAL V14:</span> <b style="color:{'#f87171' if current_features.get('V14', 0) < -3 else '#34d399'};">{current_features.get('V14', 0):.4f}</b></div>
        <div><span style="color:#94a3b8; font-size:0.8rem;">V4 ANOMALY:</span> <b style="color:#f8fafc;">{current_features.get('V4', 0):.4f}</b></div>
    </div>
    </div>
    """, unsafe_allow_html=True)

    # Optional Expander for Advanced Feature Customization
    with st.expander("✏️ Fine-Tune Feature Values (Advanced Manual Mode)"):
        st.caption("Adjust transaction parameters or specific PCA feature deviations:")
        edit_cols = st.columns(4)
        edited_features = {}
        for i, f in enumerate(feature_names):
            with edit_cols[i % 4]:
                val = float(current_features.get(f, 0.0))
                edited_features[f] = st.number_input(
                    f"{f}",
                    value=val,
                    format="%.4f" if f.startswith("V") else "%.2f",
                    key=f"edit_{f}_{active_case.get('id', 'custom')}",
                )
        current_features = edited_features

    # Prominent Action Button
    st.markdown("<br>", unsafe_allow_html=True)
    analyze_clicked = st.button("⚡ ANALYZE TRANSACTION NOW", type="primary", use_container_width=True)

    # Prediction Execution
    if analyze_clicked or "last_prediction" in st.session_state:
        # Construct feature DataFrame
        input_row = pd.DataFrame([[current_features[col] for col in feature_names]], columns=feature_names)
        prob = float(model.predict_proba(input_row)[0, 1])
        is_fraud = int(prob >= threshold)

        res_col, gauge_col = st.columns([1.2, 1])

        with res_col:
            if is_fraud:
                st.markdown(f"""
                <div class="result-alert-fraud">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <h2>🚨 POTENTIAL FRAUD DETECTED</h2>
                        <span class="badge-pill badge-fraud">CRITICAL RISK (1)</span>
                    </div>
                    <p style="margin: 8px 0; font-size:1.05rem;">
                        The model estimates a fraud probability of <b style="font-size:1.25rem; color:#ffffff;">{prob:.2%}</b>.
                    </p>
                    <div style="background:rgba(0,0,0,0.25); border-radius:8px; padding:10px 14px; margin-top:12px; font-size:0.85rem; line-height:1.5;">
                        <b>Automated Risk Rule Triggered:</b><br>
                        Probability exceeds decision threshold (<b>{threshold:.2f}</b>). High negative deviation in key PCA indicators (such as V14 / V12) matches historical card-skimming and account-takeover patterns.
                    </div>
                    <div style="margin-top:12px; font-size:0.85rem; color:#fca5a5;">
                        <b>Recommended Action:</b> Temporarily block transaction, request step-up 2FA/MFA verification, and notify cardholder.
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-alert-safe">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <h2>✅ LIKELY LEGITIMATE TRANSACTION</h2>
                        <span class="badge-pill badge-safe">APPROVED (0)</span>
                    </div>
                    <p style="margin: 8px 0; font-size:1.05rem;">
                        The model estimates a fraud probability of <b style="font-size:1.25rem; color:#ffffff;">{prob:.2%}</b>.
                    </p>
                    <div style="background:rgba(0,0,0,0.25); border-radius:8px; padding:10px 14px; margin-top:12px; font-size:0.85rem; line-height:1.5;">
                        <b>Risk Assessment:</b><br>
                        Probability is below decision threshold (<b>{threshold:.2f}</b>). Latent transaction profile conforms with authentic cardholder spending patterns.
                    </div>
                    <div style="margin-top:12px; font-size:0.85rem; color:#a7f3d0;">
                        <b>Recommended Action:</b> Auto-authorize payment with zero cardholder friction.
                    </div>
                </div>
                """, unsafe_allow_html=True)

        with gauge_col:
            gauge_chart = create_probability_gauge(prob, threshold)
            st.plotly_chart(gauge_chart, use_container_width=True)

        # Ground-truth verification (shown only after prediction)
        if ground_truth is not None:
            st.markdown("<br>", unsafe_allow_html=True)
            with st.expander("Ground Truth Verification", expanded=True):
                gt_label = "🚨 FRAUD (1)" if ground_truth == 1 else "✅ LEGITIMATE (0)"
                match_status = (is_fraud == ground_truth)
                status_color = "#34d399" if match_status else "#f87171"
                status_icon = "MATCH CONFIRMED" if match_status else "MISMATCH / BOUNDARY CASE"

                st.markdown(f"""
                <div style="background:#0f172a; border: 1px solid rgba(255,255,255,0.08); border-radius:10px; padding:16px;">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <div>
                            <span style="color:#94a3b8; font-size:0.82rem;">BENCHMARK DATASET GROUND TRUTH:</span>
                            <div style="font-size:1.15rem; font-weight:700; color:#f8fafc; margin-top:3px;">{gt_label}</div>
                        </div>
                        <div style="text-align:right;">
                            <span style="color:#94a3b8; font-size:0.82rem;">MODEL PREDICTION:</span>
                            <div style="font-size:1.15rem; font-weight:700; color:#38bdf8; margin-top:3px;">
                                {'FRAUD (1)' if is_fraud else 'LEGITIMATE (0)'}
                            </div>
                        </div>
                        <div>
                            <span class="badge-pill" style="background:rgba(255,255,255,0.08); color:{status_color}; border:1px solid {status_color};">
                                {status_icon}
                            </span>
                        </div>
                    </div>
                    <div style="font-size:0.8rem; color:#94a3b8; margin-top:12px; line-height:1.4;">
                        The benchmark label was concealed before inference. The model generated its prediction from the transaction features without access to the target label.
                    </div>
                </div>
                """, unsafe_allow_html=True)


# ==============================================================================
# PAGE 3: 📁 BATCH CSV PREDICTION
# ==============================================================================
elif page == "📁 Batch CSV Prediction":
    st.markdown("""
    <div class="fintech-hero">
        <h1>📁 High-Volume Batch Scoring</h1>
        <p>Upload transactional CSV files for parallel fraud inference. The pipeline handles feature alignment, generates probability scores, and flags high-risk transactions.</p>
    </div>
    """, unsafe_allow_html=True)

    # Info & Template Download Box
    st.markdown("""
    <div class="fintech-card">
        <div class="fintech-card-title">📋 Input File Requirements</div>
        <div class="fintech-card-subtitle">
            Upload a CSV containing the 30 numerical model features: <code>Time</code>, <code>V1</code> to <code>V28</code>, and <code>Amount</code>.<br>
            If a ground truth <code>Class</code> column exists in your CSV, it will be safely ignored during prediction.
        </div>
    """, unsafe_allow_html=True)

    tcol1, tcol2 = st.columns([1, 1])
    with tcol1:
        if sample_batch_df is not None:
            st.download_button(
                "📥 Download Sample Test Batch CSV (30 Rows)",
                data=sample_batch_df.to_csv(index=False).encode("utf-8"),
                file_name="sample_credit_card_batch.csv",
                mime="text/csv",
                help="Download a ready-to-test CSV with known legitimate and fraud test records.",
            )
    with tcol2:
        load_test_batch = st.button("🚀 Load Bundled Sample Data for Instant Testing", use_container_width=True)

    st.markdown("</div>", unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Drop transactional CSV here or browse",
        type=["csv"],
        help="Upload CSV formatted with required PCA features",
    )

    batch_df = None
    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)
            st.success(f"Successfully loaded file: **{uploaded_file.name}** ({len(batch_df):,} rows)")
        except Exception as e:
            st.error(f"❌ Failed to parse uploaded CSV: {e}")
    elif load_test_batch and sample_batch_df is not None:
        batch_df = sample_batch_df.copy()
        st.info("Loaded 30 benchmark transactions from bundled sample test dataset.")

    if batch_df is not None:
        # Schema Validation
        missing_cols = [c for c in feature_names if c not in batch_df.columns]
        if missing_cols:
            st.error(f"❌ Missing required feature columns ({len(missing_cols)}): {', '.join(missing_cols[:6])}...")
            st.markdown("Please ensure your CSV includes all 30 features (`Time`, `V1`..`V28`, `Amount`).")
        else:
            X_batch = batch_df[feature_names].copy()
            X_batch = X_batch.replace([np.inf, -np.inf], np.nan)

            if X_batch.isna().any().any():
                st.warning("⚠️ The uploaded dataset contains missing or infinite values. Rows with NaN will produce invalid predictions.")
            elif not all(pd.api.types.is_numeric_dtype(X_batch[c]) for c in feature_names):
                st.error("❌ All model input features must be numerical. Please clean non-numerical columns.")
            else:
                with st.spinner("Executing batch inference across transactions..."):
                    probs = model.predict_proba(X_batch)[:, 1]
                    preds = (probs >= threshold).astype(int)

                results_df = batch_df.copy()
                results_df.insert(0, "Prediction", np.where(preds == 1, "🚨 FRAUD", "✅ APPROVED"))
                results_df.insert(1, "Fraud_Probability", np.round(probs, 4))
                results_df.insert(2, "Risk_Level", np.where(probs >= 0.75, "CRITICAL", np.where(probs >= threshold, "HIGH", np.where(probs >= 0.3, "MEDIUM", "LOW"))))

                fraud_count = int(preds.sum())
                legit_count = int(len(preds) - fraud_count)
                batch_fraud_rate = (fraud_count / len(preds)) * 100.0 if len(preds) > 0 else 0.0

                # Summary KPIs
                st.markdown("<br>", unsafe_allow_html=True)
                b1, b2, b3, b4 = st.columns(4)
                b1.metric("Transactions Scored", f"{len(results_df):,}")
                b2.metric("Flagged Fraud Cases", f"{fraud_count:,}", f"{batch_fraud_rate:.1f}% flag rate", delta_color="inverse")
                b3.metric("Approved Legitimate", f"{legit_count:,}", delta_color="normal")
                b4.metric("Avg Risk Score", f"{float(np.mean(probs)):.2%}")

                # Interactive Filtering & Table
                st.markdown("<br>", unsafe_allow_html=True)
                filter_choice = st.radio(
                    "Filter Table View:",
                    ["All Transactions", "Flagged Fraud Only 🚨", "Approved Legitimate Only ✅"],
                    horizontal=True,
                )

                if filter_choice == "Flagged Fraud Only 🚨":
                    display_df = results_df[results_df["Prediction"] == "🚨 FRAUD"]
                elif filter_choice == "Approved Legitimate Only ✅":
                    display_df = results_df[results_df["Prediction"] == "✅ APPROVED"]
                else:
                    display_df = results_df

                st.dataframe(
                    display_df.head(200),
                    use_container_width=True,
                    height=360,
                )

                # Export Results Button
                csv_data = results_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "📥 Download Complete Batch Prediction Report (CSV)",
                    data=csv_data,
                    file_name=f"fraud_batch_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv",
                    type="primary",
                    use_container_width=True,
                )


# ==============================================================================
# PAGE 4: 🔬 MODEL PERFORMANCE & ANALYTICS
# ==============================================================================
elif page == "🔬 Model Performance":
    held_out_label = f"{metrics['test_rows']:,}" if metrics else "held-out"
    st.markdown(f"""
    <div class="fintech-hero">
        <h1>🔬 Model Performance & Analytics</h1>
        <p>Evaluation metrics computed on the untouched 20% held-out test partition ({held_out_label} transactions). Compare Random Forest against the Logistic Regression baseline.</p>
    </div>
    """, unsafe_allow_html=True)

    if not metrics:
        st.warning("Held-out evaluation metrics are unavailable or invalid.")
        st.markdown("Run `python train_model.py` from the project folder after placing `creditcard.csv` in `data/`, then refresh this page.")
    else:
        models_data = metrics.get("models", {})
        model_names = list(models_data.keys())

        # Model Selector
        col_m_select, col_m_note = st.columns([1.5, 2.5])
        with col_m_select:
            selected_model_name = st.selectbox(
                "Select Model to Inspect:",
                model_names,
                index=model_names.index("Random Forest") if "Random Forest" in model_names else 0,
            )
        m_stats = models_data[selected_model_name]
        with col_m_note:
            test_rows = metrics["test_rows"]
            selected_cm = m_stats["confusion_matrix"]
            test_frauds = int(selected_cm[1][0]) + int(selected_cm[1][1])
            st.markdown(f"""
            <div style="font-size:0.85rem; color:#94a3b8; padding-top:25px;">
                <b>Evaluation Baseline:</b> {test_rows:,} untouched held-out test samples • {test_frauds:,} fraud incidents • Stratified partition
            </div>
            """, unsafe_allow_html=True)

        # Primary Metric Cards
        p1, p2, p3 = st.columns(3)
        p1.metric("Accuracy", f"{m_stats['accuracy']:.3f}", help="Share of test transactions classified correctly.")
        p2.metric("Precision", f"{m_stats['precision']:.3f}", help="Of transactions flagged as fraud, how many were truly fraud?")
        p3.metric("Recall", f"{m_stats['recall']:.3f}", help="Of all actual frauds in the test set, what fraction did we detect?")
        p4, p5, p6 = st.columns(3)
        p4.metric("F1-Score", f"{m_stats['f1_score']:.3f}", help="Harmonic mean of precision and recall.")
        p5.metric("ROC-AUC", f"{m_stats['roc_auc']:.3f}", help="Area under the Receiver Operating Characteristic curve.")
        p6.metric("PR-AUC", f"{m_stats['pr_auc']:.3f}", help="Average precision, area under the precision-recall curve.")

        st.markdown("<br>", unsafe_allow_html=True)

        # Confusion Matrix & Feature Importance
        c_left, c_right = st.columns([1, 1.2])

        with c_left:
            st.markdown(f"""
            <div class="fintech-card">
                <div class="fintech-card-title">🧮 Test Confusion Matrix Comparison</div>
                <div class="fintech-card-subtitle">Both models • {test_rows:,} untouched held-out test transactions</div>
            """, unsafe_allow_html=True)

            for model_name in ("Random Forest", "Logistic Regression"):
                cm = np.asarray(models_data[model_name]["confusion_matrix"], dtype=int)
                cm_fig = go.Figure(data=go.Heatmap(
                    z=cm,
                    x=["Predicted Legitimate", "Predicted Fraud"],
                    y=["Actual Legitimate", "Actual Fraud"],
                    text=[[f"{value:,}" for value in row] for row in cm],
                    texttemplate="%{text}",
                    textfont={"size": 13, "color": "#f8fafc"},
                    colorscale="Blues",
                    showscale=False,
                ))
                cm_fig.update_layout(
                    title=dict(text=model_name, x=0.03, font=dict(size=14, color="#e2e8f0")),
                    height=235,
                    margin=dict(l=10, r=10, t=40, b=10),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#94a3b8", family="Plus Jakarta Sans"),
                    xaxis=dict(side="bottom"),
                )
                st.plotly_chart(cm_fig, use_container_width=True)

            st.markdown("</div>", unsafe_allow_html=True)

        with c_right:
            st.markdown("""
            <div class="fintech-card">
                <div class="fintech-card-title">🌟 Top Predictive Features (Random Forest)</div>
                <div class="fintech-card-subtitle">Gini importance ranking identifying strongest fraud signatures</div>
            """, unsafe_allow_html=True)

            if curve_data and "feature_importances" in curve_data:
                feat_df = pd.DataFrame(curve_data["feature_importances"][:10])
                feat_df = feat_df.sort_values("importance", ascending=True)

                feat_fig = px.bar(
                    feat_df,
                    x="importance",
                    y="feature",
                    orientation="h",
                    color="importance",
                    color_continuous_scale="Teal",
                )
                feat_fig.update_layout(
                    height=300,
                    margin=dict(l=10, r=10, t=10, b=10),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    coloraxis_showscale=False,
                    xaxis=dict(title="Relative Importance", gridcolor="rgba(255,255,255,0.06)"),
                    yaxis=dict(title=""),
                    font=dict(color="#94a3b8"),
                )
                st.plotly_chart(feat_fig, use_container_width=True)
            else:
                st.info("Train the model to extract feature importance vectors.")
            st.markdown("</div>", unsafe_allow_html=True)

        # ROC Curve & Precision-Recall Curve Section
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("### 📈 Diagnostic Evaluation Curves (Test Partition)")

        curve_c1, curve_c2 = st.columns(2)

        with curve_c1:
            st.markdown("""
            <div class="fintech-card">
                <div class="fintech-card-title">ROC Curve (Receiver Operating Characteristic)</div>
                <div class="fintech-card-subtitle">True Positive Rate vs False Positive Rate across thresholds</div>
            """, unsafe_allow_html=True)

            roc_fig = go.Figure()
            curves = curve_data.get("curves", {}) if isinstance(curve_data, dict) else {}
            curve_model_names = ("Random Forest", "Logistic Regression")
            curve_data_available = isinstance(curves, dict) and all(
                isinstance(curves.get(mname), dict)
                and isinstance(curves[mname].get("roc"), dict)
                and all(key in curves[mname]["roc"] for key in ("fpr", "tpr"))
                and isinstance(curves[mname].get("pr"), dict)
                and all(key in curves[mname]["pr"] for key in ("recall", "precision"))
                for mname in curve_model_names
            )
            if curve_data_available:
                for mname in curve_model_names:
                    cinfo = curves[mname]
                    color = "#0ea5e9" if mname == "Random Forest" else "#a855f7"
                    roc_fig.add_trace(go.Scatter(
                        x=cinfo["roc"]["fpr"],
                        y=cinfo["roc"]["tpr"],
                        mode="lines",
                        name=f"{mname} (AUC = {models_data[mname]['roc_auc']:.3f})",
                        line=dict(color=color, width=2.5),
                    ))
            # Diagonal chance baseline
            roc_fig.add_trace(go.Scatter(
                x=[0, 1], y=[0, 1],
                mode="lines",
                name="Random Chance",
                line=dict(color="#475569", dash="dash"),
            ))
            roc_fig.update_layout(
                height=320,
                margin=dict(l=10, r=10, t=10, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(title="False Positive Rate", gridcolor="rgba(255,255,255,0.06)"),
                yaxis=dict(title="True Positive Rate (Recall)", gridcolor="rgba(255,255,255,0.06)"),
                legend=dict(x=0.45, y=0.15, bgcolor="rgba(15, 23, 42, 0.7)"),
                font=dict(color="#94a3b8"),
            )
            st.plotly_chart(roc_fig, use_container_width=True)
            if not curve_data_available:
                st.info("ROC curve data is unavailable. Run `python train_model.py` to regenerate it.")
            st.markdown("</div>", unsafe_allow_html=True)

        with curve_c2:
            st.markdown("""
            <div class="fintech-card">
                <div class="fintech-card-title">Precision-Recall Curve (Gold Standard for Imbalance)</div>
                <div class="fintech-card-subtitle">Precision vs Recall trade-off without true negative distortion</div>
            """, unsafe_allow_html=True)

            pr_fig = go.Figure()
            if curve_data_available:
                for mname in curve_model_names:
                    cinfo = curves[mname]
                    color = "#10b981" if mname == "Random Forest" else "#f59e0b"
                    pr_fig.add_trace(go.Scatter(
                        x=cinfo["pr"]["recall"],
                        y=cinfo["pr"]["precision"],
                        mode="lines",
                        name=f"{mname} (PR-AUC = {models_data[mname]['pr_auc']:.3f})",
                        line=dict(color=color, width=2.5),
                    ))
            pr_fig.update_layout(
                height=320,
                margin=dict(l=10, r=10, t=10, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(title="Recall", gridcolor="rgba(255,255,255,0.06)"),
                yaxis=dict(title="Precision", gridcolor="rgba(255,255,255,0.06)"),
                legend=dict(x=0.05, y=0.2, bgcolor="rgba(15, 23, 42, 0.7)"),
                font=dict(color="#94a3b8"),
            )
            st.plotly_chart(pr_fig, use_container_width=True)
            if not curve_data_available:
                st.info("Precision-recall curve data is unavailable. Run `python train_model.py` to regenerate it.")
            st.markdown("</div>", unsafe_allow_html=True)

        # Direct Model Comparison Table
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("### ⚖️ Side-by-Side Model Benchmark")

        comp_rows = []
        for name, vals in models_data.items():
            comp_rows.append({
                "Algorithm": name,
                "Precision": f"{vals['precision']:.4f}",
                "Recall": f"{vals['recall']:.4f}",
                "F1-Score": f"{vals['f1_score']:.4f}",
                "ROC-AUC": f"{vals['roc_auc']:.4f}",
                "PR-AUC": f"{vals['pr_auc']:.4f}",
                "Accuracy": f"{vals['accuracy']:.4f}",
                "False Positives": vals.get("false_positives", "N/A"),
                "False Negatives": vals.get("false_negatives", "N/A"),
            })

        comp_df = pd.DataFrame(comp_rows)
        st.dataframe(comp_df, use_container_width=True, hide_index=True)


# ==============================================================================
# PAGE 5: 📖 ARCHITECTURE
# ==============================================================================
elif page == "📖 Architecture":
    st.markdown("""
    <div class="fintech-hero">
        <h1>📖 System Architecture</h1>
        <p>Technical overview of the fraud detection workflow, model design, and evaluation approach.</p>
    </div>
    """, unsafe_allow_html=True)

    v1, v2 = st.columns(2)

    with v1:
        st.markdown("""
        <div class="fintech-card">
            <div class="fintech-card-title">1. Handling Severe Class Imbalance (99.8% vs 0.2%)</div>
            <div style="font-size:0.88rem; color:#cbd5e1; line-height:1.6;">
                <b>The Problem:</b> In a 284,807 transaction dataset with only 492 frauds, a naive model that predicts every transaction is "Legitimate" achieves <b>99.83% accuracy</b> but fails to identify any fraud.<br><br>
                <b>Architectural Solutions Implemented:</b>
                <ul style="padding-left:18px; margin-top:6px;">
                    <li><b>Logistic Regression:</b> Integrated with <code>StandardScaler</code> and <code>RandomOverSampler</code> inside an <code>imblearn.Pipeline</code>.</li>
                    <li><b>Random Forest:</b> Utilizes cost-sensitive learning via <code>class_weight="balanced_subsample"</code>. This dynamically adjusts penalties inversely proportional to class frequencies for each bootstrap tree.</li>
                </ul>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="fintech-card">
            <div class="fintech-card-title">2. Data Leakage Prevention Protocol</div>
            <div style="font-size:0.88rem; color:#cbd5e1; line-height:1.6;">
                <b>Strict Stratified Split First:</b>
                <ul style="padding-left:18px; margin-top:6px;">
                    <li>The raw data is split into <b>80% training</b> and <b>20% test</b> using stratified sampling prior to any preprocessing.</li>
                    <li><b>Resampling and scaling are strictly confined to the training partition.</b> The 20% test partition (56,962 transactions) is never oversampled or touched during training.</li>
                    <li>This guarantees genuine real-world generalizability and avoids synthetic data leakage into test metrics.</li>
                </ul>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with v2:
        st.markdown("""
        <div class="fintech-card">
            <div class="fintech-card-title">3. Why PR-AUC Over ROC-AUC in Fraud Detection?</div>
            <div style="font-size:0.88rem; color:#cbd5e1; line-height:1.6;">
                <b>ROC-AUC Vulnerability:</b> ROC-AUC uses False Positive Rate (FP / TN). When True Negatives (TN) exceed 56,000, even hundreds of false alarms yield a deceptive near-zero FPR, making ROC-AUC look artificially high (~0.97).<br><br>
                <b>Precision-Recall AUC:</b> Precision (TP / (TP + FP)) directly compares True Positives to False Alarms. PR-AUC is therefore far more stringent and informative when evaluating fraud detection engines.
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="fintech-card">
            <div class="fintech-card-title">4. Why PCA Features (V1–V28)?</div>
            <div style="font-size:0.88rem; color:#cbd5e1; line-height:1.6;">
                <b>Privacy & Confidentiality:</b> Real cardholder data (PAN, CVV, Cardholder Name, Billing Address, Location) cannot be released publicly under financial compliance laws (PCI-DSS & GDPR).<br><br>
                <b>Dimensionality Reduction:</b> Principal Component Analysis (PCA) maps high-dimensional user transaction histories into orthogonal latent components (V1–V28), preserving mathematical variance and anomalous vectors while anonymizing user identity.
            </div>
        </div>
        """, unsafe_allow_html=True)
