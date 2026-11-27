# ==========================================================
# REAL-TIME ROAD ACCIDENT RISK PREDICTION
# GCN + TRANSFORMER + XGBOOST
# EXACT TRAINING FEATURE COMPATIBILITY
# ==========================================================

import pandas as pd
import numpy as np
import joblib

print("=" * 60)
print("REAL-TIME ROAD ACCIDENT RISK PREDICTION")
print("=" * 60)


# ==========================================================
# 1. LOAD GCN EMBEDDING
# ==========================================================

gcn = pd.read_csv(
    "realtime_gcn_embedding.csv"
)

print("\nGCN Embedding Loaded")
print("Shape :", gcn.shape)


# ==========================================================
# 2. LOAD TRANSFORMER EMBEDDING
# ==========================================================

transformer = pd.read_csv(
    "realtime_transformer_embedding.csv"
)

print("\nTransformer Embedding Loaded")
print("Shape :", transformer.shape)


# ==========================================================
# 3. CHECK SHAPES
# ==========================================================

if gcn.shape != (1, 64):

    raise ValueError(
        f"GCN embedding must be (1,64), got {gcn.shape}"
    )


if transformer.shape != (1, 64):

    raise ValueError(
        f"Transformer embedding must be (1,64), got {transformer.shape}"
    )


# ==========================================================
# 4. LOAD XGBOOST MODEL FIRST
# ==========================================================

model = joblib.load(
    "xgboost_model.pkl"
)

print("\nXGBoost Model Loaded Successfully")


# ==========================================================
# 5. GET ORIGINAL TRAINING FEATURE NAMES
# ==========================================================

training_features = list(
    model.get_booster().feature_names
)

print(
    "\nTraining Feature Count :",
    len(training_features)
)

print(
    "Training Feature Names :",
    training_features[:10],
    "...",
    training_features[-10:]
)


# ==========================================================
# 6. CREATE RAW 128 FEATURE MATRIX
# ==========================================================

gcn_values = gcn.to_numpy(
    dtype=np.float32
)

transformer_values = transformer.to_numpy(
    dtype=np.float32
)

raw_features = np.concatenate(
    [
        gcn_values,
        transformer_values
    ],
    axis=1
)


print(
    "\nRaw Fusion Shape :",
    raw_features.shape
)


# ==========================================================
# 7. CREATE EXACT TRAINING COLUMN NAMES
# ==========================================================

# Original training fusion was created by pandas concat.
#
# First dataframe:
# 0,1,2,...,63
#
# Second dataframe:
# 0,1,2,...,63
#
# pandas automatically renamed duplicate columns:
# 0.1,1.1,...,63.1
#
# We reproduce EXACTLY that structure.

expected_columns = []

for i in range(64):

    expected_columns.append(
        str(i)
    )

for i in range(64):

    expected_columns.append(
        f"{i}.1"
    )


# ==========================================================
# 8. CREATE DATAFRAME
# ==========================================================

fusion = pd.DataFrame(
    raw_features,
    columns=expected_columns
)


# ==========================================================
# 9. REORDER USING MODEL FEATURE NAMES
# ==========================================================

fusion = fusion[
    training_features
]


print(
    "\nFinal Fusion Shape :",
    fusion.shape
)


# ==========================================================
# 10. VERIFY EXACT COLUMN MATCH
# ==========================================================

if list(fusion.columns) != training_features:

    print("\nERROR: Feature order mismatch")

    print(
        "Fusion:",
        list(fusion.columns)
    )

    print(
        "Model:",
        training_features
    )

    raise SystemExit


print(
    "Feature Names Match : YES"
)


# ==========================================================
# 11. CHECK INVALID VALUES
# ==========================================================

fusion = fusion.replace(
    [np.inf, -np.inf],
    0
)

fusion = fusion.fillna(0)


# ==========================================================
# 12. SAVE REAL-TIME FUSION FEATURES
# ==========================================================

fusion.to_csv(
    "realtime_fusion_features.csv",
    index=False
)

print(
    "\nSaved:"
)

print(
    "realtime_fusion_features.csv"
)


# ==========================================================
# 13. XGBOOST PREDICTION
# ==========================================================

print(
    "\nRunning XGBoost Prediction..."
)

prediction = model.predict(
    fusion
)

probability = model.predict_proba(
    fusion
)


# ==========================================================
# 14. RISK LABEL
# ==========================================================

risk_labels = {
    0: "LOW",
    1: "MEDIUM",
    2: "HIGH"
}

risk_class = int(
    prediction[0]
)

risk_category = risk_labels[
    risk_class
]


# ==========================================================
# 15. DISPLAY FINAL RESULT
# ==========================================================

print("\n")
print("=" * 60)
print("FINAL REAL-TIME RISK PREDICTION")
print("=" * 60)

print(
    "\nRisk Category :",
    risk_category
)

print(
    "Risk Class    :",
    risk_class
)


# ==========================================================
# 16. PROBABILITIES
# ==========================================================

low_probability = probability[0][0]
medium_probability = probability[0][1]
high_probability = probability[0][2]


print("\nRisk Probabilities")

print(
    f"Low Risk    : {low_probability * 100:.2f}%"
)

print(
    f"Medium Risk : {medium_probability * 100:.2f}%"
)

print(
    f"High Risk   : {high_probability * 100:.2f}%"
)


# ==========================================================
# 17. SAVE PREDICTION
# ==========================================================

result = pd.DataFrame({

    "Predicted_Class": [
        risk_class
    ],

    "Predicted_Risk": [
        risk_category
    ],

    "Low_Probability": [
        low_probability
    ],

    "Medium_Probability": [
        medium_probability
    ],

    "High_Probability": [
        high_probability
    ]

})


result.to_csv(
    "realtime_risk_prediction.csv",
    index=False
)


# ==========================================================
# 18. COMPLETE
# ==========================================================

print("\nPrediction Saved:")
print(
    "realtime_risk_prediction.csv"
)

print("\n" + "=" * 60)
print("REAL-TIME PREDICTION COMPLETED")
print("=" * 60)