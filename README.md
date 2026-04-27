# Credit Card Fraud Detection — Streamlit Demo

Team 18 · MSc Machine Learning Group Project

A web app that scores credit-card transactions with a tuned XGBoost
pipeline and explains every prediction using SHAP.

---

## What it does

- **Single-transaction form** — enter Amount, Time, and 22 PCA features;
  get a fraud probability + SHAP waterfall + force plot.
- **Batch CSV upload** — score thousands of transactions at once,
  download the scored CSV.
- **Decision threshold slider** — tune precision vs recall live during
  the demo.
- **Quick-fill buttons** — load a typical legitimate or fraud-shaped
  example so you don't have to type 22 V-values during your live demo.

---

## File layout

```
fraud_app/
├── app.py                  # Streamlit app
├── fraud_pipeline.pkl      # YOU ADD THIS (see step 1 below)
├── requirements.txt        # Pinned dependencies
├── save_model_snippet.py   # Run this in your notebook to produce the .pkl
└── README.md
```

---

## Step 1 — Save the trained pipeline

Open your training notebook and at the very end add the contents of
`save_model_snippet.py`. It refits the best XGBoost pipeline on the
full training set and writes `fraud_pipeline.pkl` next to the notebook.

Move (or copy) the resulting `fraud_pipeline.pkl` into this `fraud_app/`
folder.

---

## Step 2 — Run locally

```bash
cd fraud_app
pip install -r requirements.txt
streamlit run app.py
```

Open the URL Streamlit prints (default `http://localhost:8501`).

---

## Step 3 — Deploy to Streamlit Community Cloud (free, public URL)

1. Push this folder to a **public GitHub repo**. Make sure
   `fraud_pipeline.pkl` is committed (Git LFS only needed if it exceeds
   100 MB; an XGBoost model is typically a few MB).
2. Go to <https://share.streamlit.io>, sign in with GitHub, click
   **New app**.
3. Pick the repo, branch `main`, main file `app.py`. Click **Deploy**.
4. After ~2 minutes you'll have a public URL like
   `https://team18-fraud-detection.streamlit.app`.

That URL is what goes in your technical report's Deployment section
and what you'll open during your live demo.

---

## Step 4 — Pre-presentation sanity check (do this 48 h before)

The brief is explicit that local servers are not acceptable. Test the
public URL from a different machine and a different network
(e.g. mobile hotspot). Run through:

- [ ] Public URL loads
- [ ] "Load fraud example" → click **Predict** → fraud probability
      shows + SHAP waterfall renders
- [ ] "Load legit example" → click **Predict** → low probability + SHAP
- [ ] Upload a small CSV → results table appears → download works
- [ ] Decision-threshold slider changes the verdict

---

## Notes on the CSV upload format

The app accepts either:

- **Raw Kaggle format**: columns `V1..V28`, `Time`, `Amount`
  (a `Class` column, if present, is ignored). The app does the
  feature engineering for you.
- **Engineered format**: the 22 selected `V` columns plus
  `amount_log1p`, `hour_sin`, `hour_cos`.

For your demo, the simplest move is: take a small slice of the original
`creditcard.csv` (say 100 rows including a few frauds) and upload that.

---

## Troubleshooting

**`fraud_pipeline.pkl not found`** — you didn't run the save snippet,
or the .pkl is in the wrong folder. Place it next to `app.py`.

**`InconsistentVersionWarning` from sklearn** — the package versions
on Streamlit Cloud differ from your training environment. Edit
`requirements.txt` to match `pip show scikit-learn xgboost` from your
training env, then redeploy.

**SHAP force plot is blank** — sometimes the SVG renderer hiccups.
Refresh once. The waterfall plot is the more important explanation.

**`ModuleNotFoundError: xgboost`** — the saved pipeline uses XGBoost,
so it must be in `requirements.txt`. It already is — but if you swap
to a different best model later, update accordingly.
