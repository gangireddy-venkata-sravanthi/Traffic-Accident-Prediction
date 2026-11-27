import pandas as pd

# Load dataset
df = pd.read_csv("indian_roads_dataset.csv")

# 1. Dataset shape
print("=" * 50)
print("DATASET SHAPE")
print("=" * 50)
print(df.shape)

# 2. First 5 rows
print("\nFIRST 5 ROWS")
print(df.head())

# 3. Last 5 rows
print("\nLAST 5 ROWS")
print(df.tail())

# 4. Column names
print("\nCOLUMN NAMES")
print(df.columns.tolist())

# 5. Data types
print("\nDATA TYPES")
print(df.dtypes)

# 6. Dataset information
print("\nDATASET INFO")
df.info()

# 7. Statistical summary
print("\nSTATISTICAL SUMMARY")
print(df.describe(include="all"))

# 8. Missing values
print("\nMISSING VALUES")
print(df.isnull().sum())

# 9. Duplicate records
print("\nDUPLICATE RECORDS")
print(df.duplicated().sum())

# 10. Unique values in each column
print("\nUNIQUE VALUES")
for col in df.columns:
    print(f"{col}: {df[col].nunique()} unique values")