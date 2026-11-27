# ==========================================================
# FEATURE ENGINEERING
# ==========================================================

import pandas as pd
import numpy as np

print("="*60)
print("FEATURE ENGINEERING")
print("="*60)

# ==========================================================
# LOAD DATA
# ==========================================================

df = pd.read_csv("cleaned_indian_roads_dataset.csv")

print("\nDataset Loaded")
print(df.shape)

# ==========================================================
# DATE FEATURES
# ==========================================================

df["date"] = pd.to_datetime(df["date"])

df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["day"] = df["date"].dt.day

# ==========================================================
# WEEKDAY NUMBER
# ==========================================================

weekday = {
    "monday":0,
    "tuesday":1,
    "wednesday":2,
    "thursday":3,
    "friday":4,
    "saturday":5,
    "sunday":6
}

df["weekday_number"] = (
    df["day_of_week"]
    .str.lower()
    .map(weekday)
)

# ==========================================================
# VISIBILITY SCORE
# ==========================================================

visibility = {
    "low":1,
    "medium":2,
    "high":3
}

df["visibility_score"] = (
    df["visibility"]
    .str.lower()
    .map(visibility)
)

# ==========================================================
# TRAFFIC SCORE
# ==========================================================

traffic = {
    "low":1,
    "medium":2,
    "high":3
}

df["traffic_score"] = (
    df["traffic_density"]
    .str.lower()
    .map(traffic)
)

# ==========================================================
# WEATHER SCORE
# ==========================================================

weather = {
    "clear":1,
    "fog":2,
    "rain":3
}

df["weather_score"] = (
    df["weather"]
    .str.lower()
    .map(weather)
)

# ==========================================================
# ROAD TYPE SCORE
# ==========================================================

road = {
    "rural":1,
    "urban":2,
    "highway":3
}

df["road_score"] = (
    df["road_type"]
    .str.lower()
    .map(road)
)

# ==========================================================
# CASUALTY RATIO
# ==========================================================

df["casualty_ratio"] = (
    df["casualties"] /
    df["vehicles_involved"].replace(0,1)
)

# ==========================================================
# ACCIDENT DENSITY
# ==========================================================

df["accident_density"] = (
    df.groupby("city")["accident_id"]
      .transform("count")
)

# ==========================================================
# TIME SLOT
# ==========================================================

def slot(hour):

    if hour < 6:
        return "Night"

    elif hour < 12:
        return "Morning"

    elif hour < 18:
        return "Afternoon"

    else:
        return "Evening"

df["time_slot"] = df["hour"].apply(slot)

# ==========================================================
# SEASON
# ==========================================================

def season(month):

    if month in [12,1,2]:
        return "Winter"

    elif month in [3,4,5]:
        return "Summer"

    elif month in [6,7,8,9]:
        return "Monsoon"

    else:
        return "PostMonsoon"

df["season"] = df["month"].apply(season)

# ==========================================================
# TEMPERATURE LEVEL
# ==========================================================

def temp(t):

    if t < 20:
        return "Cold"

    elif t < 30:
        return "Moderate"

    else:
        return "Hot"

df["temperature_level"] = df["temperature"].apply(temp)

# ==========================================================
# RISK CATEGORY
# ==========================================================

def risk(score):

    if score < 0.35:
        return "Low"

    elif score < 0.65:
        return "Medium"

    else:
        return "High"

df["risk_category"] = df["risk_score"].apply(risk)

print("\nRisk Category Distribution")
print(df["risk_category"].value_counts())

# ==========================================================
# SAVE
# ==========================================================

df.to_csv(
    "feature_engineered_dataset.csv",
    index=False
)

print("\nFeature Engineering Completed")

print(df.shape)

print("="*60)