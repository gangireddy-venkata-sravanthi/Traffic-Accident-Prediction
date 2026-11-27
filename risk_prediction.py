# ============================================================
# STEP 8: RISK PREDICTION
# Hybrid GNN + Transformer
# ============================================================

import pandas as pd
import numpy as np
import torch

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

import torch.nn as nn
import torch.optim as optim


print("=" * 60)
print("STEP 8: RISK PREDICTION")
print("=" * 60)


# ============================================================
# 1. LOAD HYBRID FEATURES
# ============================================================

hybrid_features = torch.load(
    "hybrid_spatial_temporal_features.pt",
    weights_only=False
)

print("\nHybrid Features Loaded!")

print(
    "Hybrid Feature Shape:",
    hybrid_features.shape
)


# ============================================================
# 2. LOAD RISK LABELS
# ============================================================

df = pd.read_csv(
    "processed_road_accident_dataset.csv"
)


# Check target column

if "risk_category" not in df.columns:

    print(
        "\nERROR: risk_category column not found."
    )

    print(
        "Available columns:"
    )

    print(
        df.columns.tolist()
    )

    exit()


# ============================================================
# 3. GET RISK LABELS
# ============================================================

labels = torch.tensor(
    df["risk_category"].values,
    dtype=torch.long
)


print("\nRisk Labels Shape:")
print(labels.shape)


print("\nRisk Distribution:")

print(
    df["risk_category"]
    .value_counts()
    .sort_index()
)


# ============================================================
# 4. ALIGN FEATURES AND LABELS
# ============================================================

minimum_samples = min(
    hybrid_features.shape[0],
    labels.shape[0]
)


hybrid_features = hybrid_features[
    :minimum_samples
]


labels = labels[
    :minimum_samples
]


print("\nAligned Samples:")
print(minimum_samples)


# ============================================================
# 5. TRAIN-TEST SPLIT
# ============================================================

X = hybrid_features.numpy()

y = labels.numpy()


X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.20,

    random_state=42,

    stratify=y
)


# Convert to tensors

X_train = torch.tensor(
    X_train,
    dtype=torch.float32
)

X_test = torch.tensor(
    X_test,
    dtype=torch.float32
)

y_train = torch.tensor(
    y_train,
    dtype=torch.long
)

y_test = torch.tensor(
    y_test,
    dtype=torch.long
)


print("\nTraining Samples:")
print(len(X_train))


print("\nTesting Samples:")
print(len(X_test))


# ============================================================
# 6. DEFINE RISK PREDICTION MODEL
# ============================================================

class RiskPredictionModel(
    nn.Module
):

    def __init__(
        self,
        input_features
    ):

        super().__init__()


        self.network = nn.Sequential(

            nn.Linear(
                input_features,
                64
            ),

            nn.ReLU(),

            nn.Dropout(
                0.2
            ),

            nn.Linear(
                64,
                32
            ),

            nn.ReLU(),

            nn.Linear(
                32,
                3
            )

        )


    def forward(
        self,
        x
    ):

        return self.network(x)


# ============================================================
# 7. CREATE MODEL
# ============================================================

input_features = X_train.shape[1]


model = RiskPredictionModel(
    input_features
)


print("\nRisk Prediction Model:")

print(model)


# ============================================================
# 8. LOSS AND OPTIMIZER
# ============================================================

criterion = nn.CrossEntropyLoss()


optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)


# ============================================================
# 9. TRAIN MODEL
# ============================================================

epochs = 30


print("\n" + "=" * 60)

print("MODEL TRAINING STARTED")

print("=" * 60)


for epoch in range(
    epochs
):

    model.train()


    # Forward pass

    outputs = model(
        X_train
    )


    # Calculate loss

    loss = criterion(
        outputs,
        y_train
    )


    # Clear gradients

    optimizer.zero_grad()


    # Backpropagation

    loss.backward()


    # Update weights

    optimizer.step()


    if (
        (epoch + 1) % 5 == 0
        or
        epoch == 0
    ):

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Loss: {loss.item():.4f}"
        )


# ============================================================
# 10. MODEL EVALUATION
# ============================================================

model.eval()


with torch.no_grad():

    test_outputs = model(
        X_test
    )


    predictions = torch.argmax(
        test_outputs,
        dim=1
    )


# Convert to NumPy

y_true = y_test.numpy()

y_pred = predictions.numpy()


# ============================================================
# 11. CALCULATE PERFORMANCE METRICS
# ============================================================

accuracy = accuracy_score(
    y_true,
    y_pred
)


precision = precision_score(
    y_true,
    y_pred,
    average="weighted",
    zero_division=0
)


recall = recall_score(
    y_true,
    y_pred,
    average="weighted",
    zero_division=0
)


f1 = f1_score(
    y_true,
    y_pred,
    average="weighted",
    zero_division=0
)


print("\n" + "=" * 60)

print("RISK PREDICTION RESULTS")

print("=" * 60)


print(
    "\nAccuracy:",
    round(
        accuracy * 100,
        2
    ),
    "%"
)


print(
    "Precision:",
    round(
        precision * 100,
        2
    ),
    "%"
)


print(
    "Recall:",
    round(
        recall * 100,
        2
    ),
    "%"
)


print(
    "F1-Score:",
    round(
        f1 * 100,
        2
    ),
    "%"
)


# ============================================================
# 12. CLASSIFICATION REPORT
# ============================================================

print("\nClassification Report:")


print(
    classification_report(
        y_true,
        y_pred,
        target_names=[
            "Low Risk",
            "Medium Risk",
            "High Risk"
        ],
        zero_division=0
    )
)


# ============================================================
# 13. CONFUSION MATRIX
# ============================================================

print("\nConfusion Matrix:")


cm = confusion_matrix(
    y_true,
    y_pred
)


print(cm)


# ============================================================
# 14. SAVE MODEL
# ============================================================

torch.save(
    model.state_dict(),
    "risk_prediction_model.pt"
)


print(
    "\nRisk Prediction Model Saved:"
)


print(
    "risk_prediction_model.pt"
)


# ============================================================
# 15. SAVE PREDICTIONS
# ============================================================

prediction_results = pd.DataFrame({

    "Actual_Risk": y_true,

    "Predicted_Risk": y_pred

})


prediction_results[
    "Actual_Risk_Label"
] = prediction_results[
    "Actual_Risk"
].map({

    0: "Low Risk",

    1: "Medium Risk",

    2: "High Risk"

})


prediction_results[
    "Predicted_Risk_Label"
] = prediction_results[
    "Predicted_Risk"
].map({

    0: "Low Risk",

    1: "Medium Risk",

    2: "High Risk"

})


prediction_results.to_csv(

    "risk_predictions.csv",

    index=False

)


print(
    "\nPredictions Saved:"
)


print(
    "risk_predictions.csv"
)


# ============================================================
# 16. COMPLETION
# ============================================================

print("\n" + "=" * 60)

print(
    "STEP 8: RISK PREDICTION COMPLETED"
)

print("=" * 60)


print("\nNext Step:")

print(
    "STEP 9: ACCIDENT HOTSPOT IDENTIFICATION"
)