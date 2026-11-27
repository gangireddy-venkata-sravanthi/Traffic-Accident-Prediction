# ==========================================================
# DATA PREPROCESSING
# ==========================================================

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

print("="*60)
print("DATA PREPROCESSING")
print("="*60)

# ==========================================================
# LOAD DATA
# ==========================================================

df = pd.read_csv("feature_engineered_dataset.csv")

print("\nDataset Loaded")
print(df.shape)

# ==========================================================
# REMOVE UNNECESSARY COLUMNS
# ==========================================================

drop_columns = [
    "accident_id",
    "date",
    "time",
    "risk_score"      # IMPORTANT
]

for col in drop_columns:
    if col in df.columns:
        df.drop(columns=col, inplace=True)

# ==========================================================
# TARGET
# ==========================================================

target = "risk_category"

# ==========================================================
# ENCODE TARGET
# ==========================================================

target_encoder = LabelEncoder()

df[target] = target_encoder.fit_transform(df[target])

# ==========================================================
# ENCODE FEATURES
# ==========================================================

categorical = X = df.drop(columns=[target]).select_dtypes(include="object").columns

feature_encoder = LabelEncoder()

for col in categorical:
    df[col] = feature_encoder.fit_transform(df[col].astype(str))

# ==========================================================
# SPLIT
# ==========================================================

X = df.drop(columns=[target])

y = df[target]

# ==========================================================
# SCALE
# ==========================================================

scaler = StandardScaler()

X = pd.DataFrame(
    scaler.fit_transform(X),
    columns=X.columns
)

# ==========================================================
# TRAIN TEST SPLIT
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTrain Shape :", X_train.shape)
print("Test Shape  :", X_test.shape)

print("\nTrain Distribution")
print(y_train.value_counts())

# ==========================================================
# SAVE
# ==========================================================

X_train.to_csv("X_train.csv", index=False)
X_test.to_csv("X_test.csv", index=False)

pd.DataFrame(y_train, columns=["risk_category"]).to_csv(
    "y_train.csv",
    index=False
)

pd.DataFrame(y_test, columns=["risk_category"]).to_csv(
    "y_test.csv",
    index=False
)

print("\nFiles Saved Successfully")

print("="*60)