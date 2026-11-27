# ============================================================
# XGBOOST MODEL - ROAD ACCIDENT RISK PREDICTION
# GCN + TRANSFORMER FEATURE FUSION
# ============================================================

import pandas as pd
import numpy as np

from xgboost import XGBClassifier

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

import joblib


print("="*60)
print("XGBOOST RISK PREDICTION MODEL")
print("="*60)


# ============================================================
# 1. LOAD FUSED FEATURES
# ============================================================

X = pd.read_csv(
    "fusion_features.csv"
)

y = pd.read_csv(
    "y_train_balanced.csv"
)


print("\nDataset Loaded")

print("Feature Shape :", X.shape)
print("Target Shape :", y.shape)



# Convert target

y = y.values.ravel()



# ============================================================
# 2. TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


print("\nTraining Data :", X_train.shape)
print("Testing Data :", X_test.shape)



# ============================================================
# 3. XGBOOST CLASSIFIER
# ============================================================


model = XGBClassifier(

    n_estimators=300,

    learning_rate=0.05,

    max_depth=6,

    subsample=0.8,

    colsample_bytree=0.8,

    objective="multi:softmax",

    num_class=3,

    eval_metric="mlogloss",

    random_state=42

)



print("\nTraining XGBoost...")


model.fit(
    X_train,
    y_train
)



# ============================================================
# 4. MODEL EVALUATION
# ============================================================


prediction = model.predict(
    X_test
)


accuracy = accuracy_score(
    y_test,
    prediction
)


print("\n================================================")
print("MODEL PERFORMANCE")
print("================================================")


print(
    f"Accuracy : {accuracy*100:.2f}%"
)


print("\nClassification Report\n")

report = classification_report(
    y_test,
    prediction,
    target_names=[
        "Low Risk",
        "Medium Risk",
        "High Risk"
    ]
)


print(report)



print("\nConfusion Matrix")

print(
    confusion_matrix(
        y_test,
        prediction
    )
)



# ============================================================
# 5. SAVE MODEL
# ============================================================


joblib.dump(
    model,
    "xgboost_model.pkl"
)


print("\nModel Saved:")
print("xgboost_model.pkl")



# ============================================================
# 6. SAVE PREDICTIONS
# ============================================================


result = pd.DataFrame({

    "Actual_Risk":
    y_test,

    "Predicted_Risk":
    prediction

})


result.to_csv(
    "risk_predictions.csv",
    index=False
)


print("\nPrediction File Saved:")
print("risk_predictions.csv")



# ============================================================
# 7. SAVE REPORT
# ============================================================


with open(
    "classification_report.txt",
    "w"
) as file:

    file.write(report)


print("\nReport Saved:")
print("classification_report.txt")


print("="*60)
print("XGBOOST TRAINING COMPLETED")
print("="*60)