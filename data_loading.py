import pandas as pd

# Load the Indian road accident dataset
df = pd.read_csv(
    r"C:\Users\laksh\Downloads\4422\road accident project\indian_roads_dataset.csv"
)

# Display first 5 rows
print("First 5 rows of the dataset:")
print(df.head())

# Display dataset shape
print("\nDataset Shape:")
print(df.shape)

# Display column names
print("\nColumn Names:")
print(df.columns.tolist())