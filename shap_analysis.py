# ============================================================
# SHAP EXPLAINABILITY - ROAD ACCIDENT RISK PREDICTION
# ============================================================

import pandas as pd
import shap
import joblib
import matplotlib.pyplot as plt


print("="*60)
print("SHAP EXPLAINABILITY ANALYSIS")
print("="*60)


# ============================================================
# 1. LOAD TRAINED MODEL
# ============================================================

model = joblib.load(
    "xgboost_model.pkl"
)


print("\nXGBoost Model Loaded")


# ============================================================
# 2. LOAD FUSED FEATURES
# ============================================================

X = pd.read_csv(
    "fusion_features.csv"
)


print("Feature Shape :", X.shape)



# Take sample for SHAP

X_sample = X.sample(
    1000,
    random_state=42
)



# ============================================================
# 3. CREATE SHAP EXPLAINER
# ============================================================


print("\nGenerating SHAP Values...")


explainer = shap.TreeExplainer(
    model
)


shap_values = explainer.shap_values(
    X_sample
)



# ============================================================
# 4. SHAP SUMMARY PLOT
# ============================================================


plt.figure(
    figsize=(12,8)
)


shap.summary_plot(
    shap_values,
    X_sample,
    show=False
)


plt.title(
    "SHAP Feature Importance - Road Accident Risk"
)


plt.tight_layout()


plt.savefig(
    "shap_summary.png",
    dpi=300
)


plt.close()



# ============================================================
# 5. FEATURE IMPORTANCE CSV
# ============================================================


importance = pd.DataFrame({

    "Feature":
    X.columns,

    "Importance":
    abs(shap_values).mean(axis=0)

})


importance = importance.sort_values(
    by="Importance",
    ascending=False
)


importance.to_csv(
    "shap_feature_importance.csv",
    index=False
)



print("\nSaved Files:")
print("shap_summary.png")
print("shap_feature_importance.csv")


print("="*60)
print("SHAP ANALYSIS COMPLETED")
print("="*60)