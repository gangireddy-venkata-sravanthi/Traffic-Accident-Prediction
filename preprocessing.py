import pandas as pd
import numpy as np
import os

print("=" * 60)
print("ROAD TRAFFIC ACCIDENT DATA PREPROCESSING")
print("=" * 60)

# ============================================================
# 1. LOAD DATASET
# ============================================================

file_path = "US_Accidents_March23.csv"

print("\n[1] Loading dataset...")

df = pd.read_csv(file_path, low_memory=False)

print("Dataset loaded successfully!")
print("Original Shape:", df.shape)


# ============================================================
# 2. BASIC INFORMATION
# ============================================================

print("\n[2] Dataset Information")

print("Number of Rows:", df.shape[0])
print("Number of Columns:", df.shape[1])

print("\nColumn Names:")
print(df.columns.tolist())


# ============================================================
# 3. CHECK DUPLICATES
# ============================================================

print("\n[3] Checking duplicate records...")

duplicate_count = df.duplicated().sum()

print("Duplicate Records:", duplicate_count)

if duplicate_count > 0:
    df = df.drop_duplicates()
    print("Duplicates removed.")

print("Shape after duplicate removal:", df.shape)


# ============================================================
# 4. MISSING VALUES ANALYSIS
# ============================================================

print("\n[4] Missing Values Analysis")

missing_values = df.isnull().sum()

missing_percentage = (
    df.isnull().sum() / len(df) * 100
)

missing_table = pd.DataFrame({
    "Missing_Count": missing_values,
    "Missing_Percentage": missing_percentage
})

missing_table = missing_table.sort_values(
    by="Missing_Percentage",
    ascending=False
)

print(missing_table.head(20))


# ============================================================
# 5. REMOVE COLUMNS WITH VERY HIGH MISSING VALUES
# ============================================================

print("\n[5] Removing columns with excessive missing values...")

# Remove columns having more than 70% missing values
high_missing_columns = missing_table[
    missing_table["Missing_Percentage"] > 70
].index.tolist()

print("Columns removed due to high missing values:")
print(high_missing_columns)

df = df.drop(
    columns=high_missing_columns,
    errors="ignore"
)

print("Shape after removing high-missing columns:", df.shape)


# ============================================================
# 6. DATE AND TIME FEATURE ENGINEERING
# ============================================================

print("\n[6] Creating Date and Time Features...")

if "Start_Time" in df.columns:

    df["Start_Time"] = pd.to_datetime(
        df["Start_Time"],
        errors="coerce"
    )

    df["Year"] = df["Start_Time"].dt.year

    df["Month"] = df["Start_Time"].dt.month

    df["Day"] = df["Start_Time"].dt.day

    df["Hour"] = df["Start_Time"].dt.hour

    df["DayOfWeek"] = df["Start_Time"].dt.dayofweek

    print("Date and time features created.")


# ============================================================
# 7. REMOVE ORIGINAL DATE COLUMNS
# ============================================================

print("\n[7] Removing unnecessary date columns...")

date_columns_to_remove = [
    "Start_Time",
    "End_Time"
]

df = df.drop(
    columns=date_columns_to_remove,
    errors="ignore"
)


# ============================================================
# 8. REMOVE UNNECESSARY / HIGH-CARDINALITY COLUMNS
# ============================================================

print("\n[8] Removing unnecessary columns...")

columns_to_remove = [
    "ID",
    "Description",
    "Country",
    "Zipcode"
]

df = df.drop(
    columns=columns_to_remove,
    errors="ignore"
)

print("Remaining columns:", df.shape[1])


# ============================================================
# 9. HANDLE NUMERICAL MISSING VALUES
# ============================================================

print("\n[9] Handling numerical missing values...")

numeric_columns = df.select_dtypes(
    include=["int64", "float64"]
).columns

for column in numeric_columns:

    if df[column].isnull().sum() > 0:

        df[column] = df[column].fillna(
            df[column].median()
        )

print("Numerical missing values handled.")


# ============================================================
# 10. HANDLE CATEGORICAL MISSING VALUES
# ============================================================

print("\n[10] Handling categorical missing values...")

categorical_columns = df.select_dtypes(
    include=["object"]
).columns

for column in categorical_columns:

    if df[column].isnull().sum() > 0:

        mode_value = df[column].mode()

        if len(mode_value) > 0:

            df[column] = df[column].fillna(
                mode_value[0]
            )

print("Categorical missing values handled.")


# ============================================================
# 11. CHECK REMAINING MISSING VALUES
# ============================================================

print("\n[11] Remaining Missing Values:")

remaining_missing = df.isnull().sum().sum()

print(
    "Total remaining missing values:",
    remaining_missing
)


# ============================================================
# 12. HANDLE INFINITE VALUES
# ============================================================

print("\n[12] Handling infinite values...")

df = df.replace(
    [np.inf, -np.inf],
    np.nan
)

# Fill numerical NaN values again
for column in numeric_columns:

    if column in df.columns:

        if df[column].isnull().sum() > 0:

            df[column] = df[column].fillna(
                df[column].median()
            )

print("Infinite values handled.")


# ============================================================
# 13. CHECK TARGET VARIABLE
# ============================================================

print("\n[13] Accident Severity Distribution")

if "Severity" in df.columns:

    print(
        df["Severity"].value_counts()
    )

    print("\nSeverity Percentage:")

    print(
        df["Severity"]
        .value_counts(normalize=True)
        * 100
    )

else:

    print("ERROR: Severity column not found!")


# ============================================================
# 14. FINAL DATASET INFORMATION
# ============================================================

print("\n[14] Final Dataset Information")

print("Final Shape:", df.shape)

print("\nRemaining Missing Values:")
print(
    df.isnull().sum()
    .sort_values(ascending=False)
    .head(20)
)


# ============================================================
# 15. SAVE PREPROCESSED DATASET
# ============================================================

output_file = "US_Accidents_Preprocessed.csv"

print("\n[15] Saving preprocessed dataset...")

df.to_csv(
    output_file,
    index=False
)

print("\n" + "=" * 60)
print("PREPROCESSING COMPLETED SUCCESSFULLY!")
print("=" * 60)

print("\nOutput File:")
print(output_file)

print("Final Dataset Shape:")
print(df.shape)

print("\nFirst 5 Rows:")
print(df.head())
