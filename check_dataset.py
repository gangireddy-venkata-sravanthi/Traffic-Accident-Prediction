import pandas as pd

df = pd.read_csv("cleaned_indian_roads_dataset.csv")

print(df.dtypes)

print("\nVisibility Unique Values:")
print(df["visibility"].unique())

print("\nTraffic Density Unique Values:")
print(df["traffic_density"].unique())

print("\nWeather Unique Values:")
print(df["weather"].unique())

print("\nRoad Type Unique Values:")
print(df["road_type"].unique())