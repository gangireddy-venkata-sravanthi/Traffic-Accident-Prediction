import pandas as pd
import numpy as np

# ======================================================
# Load Dataset
# ======================================================

df = pd.read_csv("indian_roads_dataset.csv")

print("="*60)
print("ORIGINAL DATASET")
print("="*60)
print("Shape :", df.shape)

# ======================================================
# Standardize Column Names
# ======================================================

df.columns = (
    df.columns.str.strip()
              .str.lower()
              .str.replace(" ", "_")
)

# ======================================================
# Remove Duplicates
# ======================================================

df.drop_duplicates(inplace=True)

# ======================================================
# Trim Spaces
# ======================================================

for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].astype(str).str.strip()

# ======================================================
# Festival Missing Values
# ======================================================

df["festival"] = df["festival"].fillna("No Festival")

# ======================================================
# Convert Date
# ======================================================

df["date"] = pd.to_datetime(df["date"], errors="coerce")

# ======================================================
# Convert Time
# ======================================================

df["time"] = pd.to_datetime(df["time"], format="%H:%M:%S", errors="coerce").dt.time

# ======================================================
# Latitude / Longitude Validation
# ======================================================

df = df[
    (df["latitude"] >= -90) &
    (df["latitude"] <= 90) &
    (df["longitude"] >= -180) &
    (df["longitude"] <= 180)
]

# ======================================================
# Remove Negative Values
# ======================================================

numeric_cols = [
    "hour",
    "lanes",
    "temperature",
    "vehicles_involved",
    "casualties",
    "risk_score"
]

for col in numeric_cols:
    df = df[df[col] >= 0]

# ======================================================
# Missing Values Report
# ======================================================

print("\nMissing Values")
print(df.isnull().sum())

print("\nFinal Shape :", df.shape)

# ======================================================
# Save Clean Dataset
# ======================================================

df.to_csv("cleaned_indian_roads_dataset.csv", index=False)

print("\nCleaning Completed Successfully!")
print("Saved as cleaned_indian_roads_dataset.csv")