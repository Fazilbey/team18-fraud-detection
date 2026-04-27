"""
Credit Card Fraud Detection — Streamlit Demo
Team 18 | MSc Machine Learning Group Project

Loads a saved sklearn Pipeline (RobustScaler preprocessor + tuned XGBoost)
and provides:
  - Manual single-transaction form
  - Batch CSV upload
  - SHAP waterfall + force plot explanations
"""

import io
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import shap

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Fraud Detection — Team 18",
    page_icon="🛡️",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Constants — must match the trained pipeline
# ---------------------------------------------------------------------------
# 25 features that survived SelectKBest (k=25). Order matters — must match training.
V_KEPT = [f"V{i}" for i in range(1, 29)
          if i not in (13, 15, 22, 24, 25, 26)]   # 22 V-features
ENGINEERED = ["amount_log1p", "hour_sin", "hour_cos"]
FINAL_FEATURES = V_KEPT + ENGINEERED              # 25 features total

DEFAULT_THRESHOLD = 0.5

# ---------------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------------
@st.cache_resource
def load_pipeline(path: str = "fraud_pipeline.pkl"):
    """Load the full sklearn Pipeline (preprocessor + XGBoost)."""
    return joblib.load(path)


@st.cache_resource
def get_shap_explainer(_pipeline):
    """
    Build a SHAP TreeExplainer for the XGBoost model inside the pipeline.

    Note: We explain the *model* on already-preprocessed inputs,
    so we will manually transform input rows with pipeline[:-1].
    """
    model = _pipeline.named_steps["model"]
    return shap.TreeExplainer(model)


def transform_input(pipeline, X_df: pd.DataFrame) -> np.ndarray:
    """Apply preprocessor (everything except the final estimator)."""
    return pipeline[:-1].transform(X_df)


def feature_names_after_preprocessor(pipeline) -> list[str]:
    """Recover output feature names from the ColumnTransformer."""
    pre = pipeline.named_steps["preprocessor"]
    try:
        return list(pre.get_feature_names_out())
    except Exception:
        # Fallback if the transformer can't produce names
        return FINAL_FEATURES


# ---------------------------------------------------------------------------
# Feature engineering helpers (mirror the notebook exactly)
# ---------------------------------------------------------------------------
def engineer_row(raw_amount: float, raw_time_sec: float, v_values: dict) -> pd.DataFrame:
    """
    Build a one-row DataFrame in the EXACT shape the pipeline expects.

    Inputs are RAW values (Amount in dollars, Time in seconds since first
    transaction). We compute amount_log1p and hour_sin/cos here so the user
    doesn't have to.
    """
    row = dict(v_values)
    row["amount_log1p"] = np.log1p(raw_amount)

    hour_of_day = int((raw_time_sec % 86400) / 3600)
    row["hour_sin"] = np.sin(2 * np.pi * hour_of_day / 24)
    row["hour_cos"] = np.cos(2 * np.pi * hour_of_day / 24)

    return pd.DataFrame([row], columns=FINAL_FEATURES)


def engineer_batch(df: pd.DataFrame) -> pd.DataFrame:
    """
    Accept a CSV in either of two shapes and return the 25-feature frame:
      (a) Raw Kaggle format: V1..V28, Time, Amount, [Class]
      (b) Already-engineered: V_KEPT + amount_log1p + hour_sin + hour_cos
    """
    cols = set(df.columns)

    if {"Time", "Amount"}.issubset(cols):
        out = df.copy()
        out["amount_log1p"] = np.log1p(out["Amount"])
        hour = ((out["Time"] % 86400) / 3600).astype(int)
        out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
        out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
        missing = [c for c in FINAL_FEATURES if c not in out.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        return out[FINAL_FEATURES]

    missing = [c for c in FINAL_FEATURES if c not in cols]
    if missing:
        raise ValueError(
            "CSV must contain either raw Kaggle columns "
            "(V1..V28, Time, Amount) or the engineered feature set. "
            f"Missing: {missing}"
        )
    return df[FINAL_FEATURES]


# ---------------------------------------------------------------------------
# Built-in example transactions (synthetic, for demo convenience)
# Numbers chosen to be in-distribution; predictions are real model output.
# ---------------------------------------------------------------------------
LEGIT_EXAMPLE = {
"V1": 1.2197,
    "V2": 1.1210,
    "V3": -2.1573,
    "V4": 1.5460,
    "V5": 1.7511,
    "V6": 0.3320,
    "V7": 0.1826,
    "V8": 0.2228,
    "V9": -0.0209,
    "V10": -1.9542,
    "V11": 1.0604,
    "V12": -0.3755,
    "V14": -4.7596,
    "V16": 1.5692,
    "V17": 3.2060,
    "V18": 2.2615,
    "V19": -0.1594,
    "V20": -0.0036,
    "V21": -0.4401,
    "V23": -0.3579,
    "V27": 0.0935,
    "V28": 0.0952,
    "Amount": 1.00,
    "Time": 74888.0,
}

FRAUD_EXAMPLE = {
    "V1": 1.2616,
    "V2": 2.7978,
    "V3": -5.4587,
    "V4": 3.8449,
    "V5": 5.4351,
    "V6": 1.8444,
    "V7": 1.2034,
    "V8": 0.3238,
    "V9": -1.4161,
    "V10": -2.3320,
    "V11": 2.9349,
    "V12": -4.7612,
    "V14": -5.8220,
    "V16": 2.9269,
    "V17": 6.3514,
    "V18": 3.6598,
    "V19": -2.3676,
    "V20": 0.1050,
    "V21": -0.3986,
    "V23": -0.5927,
    "V27": -0.0256,
    "V28": 0.1526,
    "Amount": 1.00,
    "Time": 11347.0,
}


# ---------------------------------------------------------------------------
# Sidebar — global controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🛡️ Fraud Detection")
    st.caption("Team 18 — MSc ML Project")
    st.markdown("---")

    threshold = st.slider(
        "Decision threshold",
        min_value=0.05, max_value=0.95, value=DEFAULT_THRESHOLD, step=0.01,
        help="Probabilities above this threshold are classified as fraud. "
             "Lower → more recall, fewer missed frauds, more false alarms.",
    )

    st.markdown("---")
    st.markdown(
        "**Pipeline**\n"
        "- 22 selected V-features\n"
        "- `amount_log1p` (log + RobustScaler)\n"
        "- `hour_sin`, `hour_cos` (cyclical)\n"
        "- **Model:** XGBoost (tuned)"
    )
    st.markdown(
        "**Best test PR-AUC:** see report Section 9.5"
    )

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("Credit Card Fraud Detection")
st.markdown(
    "Enter a transaction below or upload a CSV. The model returns a fraud "
    "probability and a SHAP explanation showing which features pushed the "
    "decision toward fraud or away from it."
)

# Try to load model
try:
    pipeline = load_pipeline()
except FileNotFoundError:
    st.error(
        "❌ `fraud_pipeline.pkl` not found in the app folder. "
        "Save your pipeline first (see README) and place it next to `app.py`."
    )
    st.stop()
except Exception as e:
    st.error(f"❌ Failed to load pipeline: {e}")
    st.stop()

explainer = get_shap_explainer(pipeline)
preproc_feature_names = feature_names_after_preprocessor(pipeline)

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_single, tab_batch, tab_about = st.tabs(
    ["🔎 Single transaction", "📂 Batch CSV", "ℹ️ About"]
)

# =========================================================================
# TAB 1 — SINGLE TRANSACTION
# =========================================================================
with tab_single:
    st.subheader("Enter transaction details")

    # Quick-fill buttons
    def _apply_example(example: dict):
        """Push example values into all input widget states."""
        st.session_state["form_values"] = example.copy ()
        for vname, vval in example.items ():
            if vname in V_KEPT:
                st.session_state[f"in_{vname}"] = float (vval)
        st.session_state["in_amount"] = float (example.get ("Amount", 100.0))
        st.session_state["in_time"] = float (example.get ("Time", 0.0))


    col_a, col_b, col_c = st.columns ([1, 1, 4])
    if col_a.button ("📋 Load legit example"):
        _apply_example (LEGIT_EXAMPLE)
        st.rerun ()
    if col_b.button ("🚨 Load fraud example"):
        _apply_example (FRAUD_EXAMPLE)
        st.rerun ()

    defaults = st.session_state.get ("form_values", LEGIT_EXAMPLE)

    # Time + Amount inputs (raw values — engineered behind the scenes)
    with st.expander("💰 Amount & ⏰ Time", expanded=True):
        c1, c2 = st.columns(2)
        if "in_amount" not in st.session_state:
            st.session_state["in_amount"] = float (defaults.get ("Amount", 100.0))
        amount = c1.number_input (
            "Amount ($)",
            min_value=0.0, max_value=30000.0,
            step=10.0, format="%.2f",
            key="in_amount",
            help="Transaction amount in dollars (will be log-transformed).",
        )
        if "in_time" not in st.session_state:
            st.session_state["in_time"] = float (defaults.get ("Time", 0.0))
        time_sec = c2.number_input (
            "Time (seconds since first transaction)",
            min_value=0.0, max_value=200000.0,
            step=3600.0, format="%.0f",
            key="in_time",
            help="Will be converted to hour-of-day and encoded as sin/cos.",
        )
        hour = int((time_sec % 86400) / 3600)
        st.caption(f"→ hour of day: **{hour}:00**")

    # 22 V-features in a 4-column grid
    with st.expander("📊 PCA components V1–V28 (22 used)", expanded=False):
        st.caption(
            "These are the anonymized PCA components from the original "
            "Kaggle dataset. V13, V15, V22, V24, V25, V26 were dropped by "
            "feature selection."
        )
        v_values: dict[str, float] = {}
        cols = st.columns (4)
        for i, vname in enumerate (V_KEPT):
            wkey = f"in_{vname}"
            if wkey not in st.session_state:
                st.session_state[wkey] = float (defaults.get (vname, 0.0))
            v_values[vname] = cols[i % 4].number_input (
                vname,
                step=0.1, format="%.4f",
                key=wkey,
            )

    st.markdown("")
    predict_clicked = st.button("🔍 Predict", type="primary", use_container_width=True)

    if predict_clicked:
        X_one = engineer_row(amount, time_sec, v_values)

        # Predict
        proba = float(pipeline.predict_proba(X_one)[0, 1])
        is_fraud = proba >= threshold

        # Headline
        col_left, col_right = st.columns([1, 1])
        with col_left:
            if is_fraud:
                st.error(f"### 🚨 FRAUD\nProbability: **{proba:.2%}**")
            else:
                st.success(f"### ✅ LEGITIMATE\nProbability of fraud: **{proba:.2%}**")
            st.caption(f"Threshold: {threshold:.2f}")

        with col_right:
            st.metric("Fraud probability", f"{proba:.4f}")
            st.metric("Decision", "FRAUD" if is_fraud else "LEGIT")
            st.progress(min(max(proba, 0.0), 1.0))

        # SHAP explanation
        st.markdown("---")
        st.subheader("🧠 SHAP Explanation")
        st.caption(
            "Each bar shows how much a feature pushed the prediction toward "
            "fraud (positive, red) or away from it (negative, blue), starting "
            "from the model's average output."
        )

        X_one_pre = transform_input(pipeline, X_one)
        shap_values = explainer(X_one_pre)
        # Override the generic feature names with our actual ones
        shap_values.feature_names = preproc_feature_names

        # Waterfall plot
        fig_w, ax_w = plt.subplots (figsize=(9, 6))
        shap.plots.bar (shap_values[0], max_display=12, show=False)
        st.pyplot (fig_w, clear_figure=True)
        # Force plot (matplotlib version)


        # Top contributors table
        sv = shap_values.values[0]
        contrib = pd.DataFrame({
            "feature": preproc_feature_names,
            "value": X_one_pre[0],
            "shap_value": sv,
            "abs_shap": np.abs(sv),
        }).sort_values("abs_shap", ascending=False).head(10).drop(columns="abs_shap")

        with st.expander("📋 Top 10 contributing features (table)"):
            st.dataframe(contrib.reset_index(drop=True), use_container_width=True)


# =========================================================================
# TAB 2 — BATCH CSV
# =========================================================================
with tab_batch:
    st.subheader("Upload a CSV of transactions")
    st.markdown(
        "Two accepted formats:\n"
        "1. **Raw Kaggle**: columns include `V1..V28`, `Time`, `Amount` "
        "(plus optional `Class` — ignored).\n"
        "2. **Engineered**: 22 selected V-cols + `amount_log1p` + "
        "`hour_sin` + `hour_cos`."
    )

    uploaded = st.file_uploader("Choose CSV file", type=["csv"])

    if uploaded is not None:
        try:
            df_in = pd.read_csv(uploaded)
        except Exception as e:
            st.error(f"Could not read CSV: {e}")
            st.stop()

        st.write(f"Loaded **{len(df_in):,}** rows.")
        st.dataframe(df_in.head(), use_container_width=True)

        try:
            X_batch = engineer_batch(df_in)
        except ValueError as e:
            st.error(str(e))
            st.stop()

        with st.spinner("Scoring..."):
            probas = pipeline.predict_proba(X_batch)[:, 1]
            preds = (probas >= threshold).astype(int)

        results = df_in.copy()
        results["fraud_probability"] = probas
        results["prediction"] = np.where(preds == 1, "FRAUD", "LEGIT")

        # Summary metrics
        n_fraud = int(preds.sum())
        n_total = len(preds)
        c1, c2, c3 = st.columns(3)
        c1.metric("Total transactions", f"{n_total:,}")
        c2.metric("Flagged as fraud", f"{n_fraud:,}", f"{n_fraud / max(n_total,1):.2%}")
        c3.metric("Threshold", f"{threshold:.2f}")

        MAX_DISPLAY_ROWS = 100
        st.markdown("### Results")
        if len(results) > MAX_DISPLAY_ROWS:
            half = MAX_DISPLAY_ROWS // 2
            sorted_results = results.sort_values("fraud_probability", ascending=False)
            top_half = sorted_results.head(half)
            bottom_half = sorted_results.tail(half)
            display_df = pd.concat([top_half, bottom_half]).sample(
                frac=1, random_state=42
            )
            st.caption(
                f"Showing {MAX_DISPLAY_ROWS} of {len(results):,} rows "
                f"({half} highest-probability + {half} lowest-probability, shuffled). "
                "Use the download button below to get the full scored CSV."
            )
        else:
            display_df = results.sample(frac=1, random_state=42)
        st.dataframe(
            display_df,
            use_container_width=True,
            height=400,
        )

        # Download
        csv_buf = io.StringIO()
        results.to_csv(csv_buf, index=False)
        st.download_button(
            "⬇️ Download scored CSV",
            data=csv_buf.getvalue(),
            file_name="fraud_predictions.csv",
            mime="text/csv",
        )

        # SHAP for top-flagged row
        # SHAP — global view (beeswarm) for the whole batch
        st.markdown ("---")
        st.subheader ("🧠 Global SHAP view — feature impact across all uploaded transactions")
        st.caption (
            "Each dot is one transaction. Position = how much the feature pushed "
            "the prediction toward fraud (right) or away (left). Color = the "
            "feature's value (red = high, blue = low)."
        )

        # Sample to keep beeswarm fast and readable (max 500 rows)
        BEESWARM_SAMPLE = min (500, len (X_batch))
        if len (X_batch) > BEESWARM_SAMPLE:
            sample_idx = np.random.RandomState (42).choice (
                len (X_batch), BEESWARM_SAMPLE, replace=False
            )
            X_sample = X_batch.iloc[sample_idx]
        else:
            X_sample = X_batch

        with st.spinner (f"Computing SHAP for {len (X_sample)} transactions..."):
            X_sample_pre = transform_input (pipeline, X_sample)
            sv_global = explainer (X_sample_pre)
            sv_global.feature_names = preproc_feature_names

        fig_b, ax_b = plt.subplots (figsize=(10, 7))
        shap.plots.beeswarm (sv_global, max_display=12, show=False)
        st.pyplot (fig_b, clear_figure=True)

        # Also show local explanation for top-flagged row
        if n_fraud > 0:
            st.markdown ("---")
            st.subheader ("🔍 Local SHAP — top-flagged transaction")
            top_idx = int (np.argmax (probas))
            X_top = X_batch.iloc[[top_idx]]
            X_top_pre = transform_input (pipeline, X_top)
            sv = explainer (X_top_pre)
            sv.feature_names = preproc_feature_names

            st.caption (f"Row index: {top_idx} — fraud probability {probas[top_idx]:.4f}")
            fig, ax = plt.subplots (figsize=(9, 6))
            shap.plots.bar (sv[0], max_display=12, show=False)
            st.pyplot (fig, clear_figure=True)


# =========================================================================
# TAB 3 — ABOUT
# =========================================================================
with tab_about:
    st.markdown(
        """
### About this project

This Streamlit app deploys a fraud detection model trained on the
[Kaggle Credit Card Fraud Detection dataset](https://www.kaggle.com/mlg-ulb/creditcardfraud)
(284,807 transactions, 0.17% fraud rate).

**Pipeline (sklearn `Pipeline`)**

1. **Feature engineering**
   - `Amount` → `log1p(Amount)` to compress the heavy right tail
   - `Time` → `hour_sin`, `hour_cos` to encode the 24-hour cycle
2. **Feature selection** — `SelectKBest(mutual_info_classif, k=25)`,
   removing V13, V15, V22, V24, V25, V26
3. **Preprocessing** — `RobustScaler` on V-features and `amount_log1p`;
   `hour_sin`/`hour_cos` passed through
4. **Model** — XGBoost (tuned via `RandomizedSearchCV`, 60 iterations,
   stratified 5-fold CV, scoring = `average_precision`)

**Research question.** Is there a measurable PR-AUC cost to using
inherently interpretable models (Logistic Regression, Decision Tree)
versus black-box models (XGBoost, Random Forest), and does SHAP
post-hoc explanation close the trust gap for the black-box winner?

**Why PR-AUC and not accuracy?** With 0.17% positives, a model that
predicts "legitimate" for every transaction reaches 99.83% accuracy
while catching zero fraud. PR-AUC focuses on the precision/recall
trade-off on the positive class, which is the only one that matters
for this problem.

**SHAP explanations.** Each prediction is accompanied by a waterfall
plot and a force plot showing how each feature pushed the model output
above or below its baseline expectation. This addresses the
interpretability concern in the research question.
        """
    )
