import pandas as pd

# Load preprocessed dataset
df = pd.read_csv("US_Accidents_Preprocessed.csv")

print("Dataset Loaded Successfully!")
print("Shape:", df.shape)

# Check columns
print("\nColumns:")
print(df.columns.tolist())

# Check Severity
print("\nSeverity Distribution:")
print(df["Severity"].value_counts())

def create_risk(severity):
    if severity <= 2:
        return 0
    else:
        return 1

df["Risk"] = df["Severity"].apply(create_risk)

print("\nRisk Distribution:")
print(df["Risk"].value_counts())

print("\nRisk Percentage:")
print(df["Risk"].value_counts(normalize=True) * 100)

df.to_csv(
    "US_Accidents_Feature_Engineered.csv",
    index=False
)

print("\nFeature Engineering Completed!")
print("File saved as US_Accidents_Feature_Engineered.csv")
