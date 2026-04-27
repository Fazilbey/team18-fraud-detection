# =============================================================================
# Save the final pipeline for the Streamlit app
# Run this cell at the END of your notebook, after section 9.5
# =============================================================================
import joblib
from sklearn.base import clone
from sklearn.pipeline import Pipeline

# Best model = tuned XGBoost. Rebuild a fresh pipeline and refit on the FULL
# training set so the saved artefact contains both the preprocessor and the
# fitted XGBoost together.
final_pipeline_for_deployment = Pipeline([
    ('preprocessor', preprocessor),
    ('model', clone(xgb_search.best_estimator_)),
])

final_pipeline_for_deployment.fit(X_train, y_train)

# Sanity check
test_proba = final_pipeline_for_deployment.predict_proba(X_test)[:, 1]
print(f"Saved-pipeline test PR-AUC: "
      f"{average_precision_score(y_test, test_proba):.4f}")

# Save
joblib.dump(final_pipeline_for_deployment, 'fraud_pipeline.pkl')
print("Saved -> fraud_pipeline.pkl")

# Also dump the exact feature order used at training time, so the app
# never silently re-orders columns.
feature_order = list(X_train.columns)
print("Feature order:", feature_order)
