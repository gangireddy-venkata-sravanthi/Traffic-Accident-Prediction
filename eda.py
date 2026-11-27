# ============================================================
# STEP 4: EXPLORATORY DATA ANALYSIS (EDA)
# ROAD ACCIDENT RISK PREDICTION
# ============================================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ============================================================
# 1. LOAD CLEANED DATASET
# ============================================================

INPUT_FILE = "complete_cleaned_indian_roads_dataset.csv"

df = pd.read_csv(INPUT_FILE)

print("=" * 70)
print("EXPLORATORY DATA ANALYSIS")
print("=" * 70)

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Columns:")
print(df.columns.tolist())

# ============================================================
# 2. BASIC INFORMATION
# ============================================================

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe(include="all"))

# ============================================================
# 3. CHECK MISSING VALUES
# ============================================================

print("\nMissing Values:")

missing_values = df.isnull().sum()

if missing_values.sum() == 0:
    print("No missing values found.")
else:
    print(
        missing_values[
            missing_values > 0
        ]
    )

# ============================================================
# 4. CREATE EDA OUTPUT FOLDER
# ============================================================

output_folder = "eda_results"

os.makedirs(
    output_folder,
    exist_ok=True
)

# ============================================================
# 5. ACCIDENT SEVERITY DISTRIBUTION
# ============================================================

plt.figure(figsize=(8, 5))

sns.countplot(
    x="accident_severity",
    data=df
)

plt.title(
    "Accident Severity Distribution"
)

plt.xlabel(
    "Accident Severity"
)

plt.ylabel(
    "Number of Accidents"
)

plt.tight_layout()

plt.savefig(
    f"{output_folder}/01_accident_severity.png",
    dpi=300
)

plt.show()

# ============================================================
# 6. RISK SCORE DISTRIBUTION
# ============================================================

plt.figure(figsize=(8, 5))

sns.histplot(
    df["risk_score"],
    bins=30,
    kde=True
)

plt.title(
    "Risk Score Distribution"
)

plt.xlabel(
    "Risk Score"
)

plt.ylabel(
    "Frequency"
)

plt.tight_layout()

plt.savefig(
    f"{output_folder}/02_risk_score_distribution.png",
    dpi=300
)

plt.show()

# ============================================================
# 7. CREATE RISK CATEGORY
# ============================================================

def risk_category(score):

    if score < 0.33:
        return "Low"

    elif score < 0.66:
        return "Medium"

    else:
        return "High"


df["risk_category"] = (
    df["risk_score"]
    .apply(risk_category)
)

print("\nRisk Category Distribution:")

print(
    df["risk_category"]
    .value_counts()
)

# ============================================================
# 8. RISK CATEGORY DISTRIBUTION
# ============================================================

plt.figure(figsize=(8, 5))

sns.countplot(
    x="risk_category",
    data=df,
    order=[
        "Low",
        "Medium",
        "High"
    ]
)

plt.title(
    "Accident Risk Category Distribution"
)

plt.xlabel(
    "Risk Category"
)

plt.ylabel(
    "Number of Accidents"
)

plt.tight_layout()

plt.savefig(
    f"{output_folder}/03_risk_category.png",
    dpi=300
)

plt.show()

# ============================================================
# 9. WEATHER CONDITION ANALYSIS
# ============================================================

plt.figure(figsize=(10, 5))

sns.countplot(
    x="weather",
    data=df,
    order=df[
        "weather"
    ].value_counts().index
)

plt.title(
    "Accidents by Weather Condition"
)

plt.xlabel(
    "Weather Condition"
)

plt.ylabel(
    "Number of Accidents"
)

plt.xticks(
    rotation=45
)

plt.tight_layout()

plt.savefig(
    f"{output_folder}/04_weather_distribution.png",
    dpi=300
)

plt.show()

# ============================================================
# 10. WEATHER VS RISK
# ============================================================

weather_risk = (
    df.groupby(
        "weather",
        observed=True
    )["risk_score"]
    .mean()
    .sort_values(
        ascending=False
    )
)

print(
    "\nAverage Risk Score by Weather:"
)

print(
    weather_risk
)

plt.figure(
    figsize=(10, 5)
)

weather_risk.plot(
    kind="bar"
)

plt.title(
    "Average Accident Risk by Weather Condition"
)

plt.xlabel(
    "Weather Condition"
)

plt.ylabel(
    "Average Risk Score"
)

plt.xticks(
    rotation=45
)

plt.tight_layout()

plt.savefig(
    f"{output_folder}/05_weather_vs_risk.png",
    dpi=300
)

plt.show()

# ============================================================
# 11. TRAFFIC DENSITY ANALYSIS
# ============================================================

plt.figure(
    figsize=(8, 5)
)

sns.countplot(
    x="traffic_density",
    data=df,
    order=[
        "low",
        "medium",
        "high"
    ]
)

plt.title(
    "Accidents by Traffic Density"
)

plt.xlabel(
    "Traffic Density"
)

plt.ylabel(
    "Number of Accidents"
)

plt.tight_layout()

plt.savefig(
    f"{output_folder}/06_traffic_density.png",
    dpi=300
)

plt.show()

# ============================================================
# 12. TRAFFIC DENSITY VS RISK
# ============================================================

traffic_risk = (
    df.groupby(
        "traffic_density",
        observed=True
    )["risk_score"]
    .mean()
    .sort_values(
        ascending=False
    )
)

print(
    "\nAverage Risk Score by Traffic Density:"
)

print(
    traffic_risk
)

plt.figure(
    figsize=(8, 5)
)

traffic_risk.plot(
    kind="bar"
)

plt.title(
    "Average Accident Risk by Traffic Density"
)

plt.xlabel(
    "Traffic Density"
)

plt.ylabel(
    "Average Risk Score"
)

plt.tight_layout()

plt.savefig(
    f"{output_folder}/07_traffic_vs_risk.png",
    dpi=300
)

plt.show()

# ============================================================
# 13. ROAD TYPE ANALYSIS
# ============================================================

plt.figure(
    figsize=(10, 5)
)

sns.countplot(
    x="road_type",
    data=df,
    order=df[
        "road_type"
    ].value_counts().index
)

plt.title(
    "Accidents by Road Type"
)

plt.xlabel(
    "Road Type"
)

plt.ylabel(
    "Number of Accidents"
)

plt.xticks(
    rotation=45
)

plt.tight_layout()

plt.savefig(
    f"{output_folder}/08_road_type.png",
    dpi=300
)

plt.show()

# ============================================================
# 14. HOURLY ACCIDENT ANALYSIS
# ============================================================

hourly_accidents = (
    df["hour"]
    .value_counts()
    .sort_index()
)

plt.figure(
    figsize=(10, 5)
)

hourly_accidents.plot(
    kind="bar"
)

plt.title(
    "Accidents by Hour of Day"
)

plt.xlabel(
    "Hour"
)

plt.ylabel(
    "Number of Accidents"
)

plt.tight_layout()

plt.savefig(
    f"{output_folder}/09_hourly_accidents.png",
    dpi=300
)

plt.show()

# ============================================================
# 15. HOURLY RISK ANALYSIS
# ============================================================

hourly_risk = (
    df.groupby(
        "hour",
        observed=True
    )["risk_score"]
    .mean()
)

plt.figure(
    figsize=(10, 5)
)

hourly_risk.plot(
    marker="o"
)

plt.title(
    "Average Accident Risk by Hour"
)

plt.xlabel(
    "Hour of Day"
)

plt.ylabel(
    "Average Risk Score"
)

plt.grid(
    True
)

plt.tight_layout()

plt.savefig(
    f"{output_folder}/10_hourly_risk.png",
    dpi=300
)

plt.show()

# ============================================================
# 16. TOP 10 CITIES
# ============================================================

top_cities = (
    df["city"]
    .value_counts()
    .head(10)
)

print(
    "\nTop 10 Cities with Highest Accident Counts:"
)

print(
    top_cities
)

plt.figure(
    figsize=(12, 6)
)

top_cities.plot(
    kind="bar"
)

plt.title(
    "Top 10 Cities with Highest Number of Accidents"
)

plt.xlabel(
    "City"
)

plt.ylabel(
    "Number of Accidents"
)

plt.xticks(
    rotation=45
)

plt.tight_layout()

plt.savefig(
    f"{output_folder}/11_top_10_cities.png",
    dpi=300
)

plt.show()

# ============================================================
# 17. TOP 10 STATES
# ============================================================

top_states = (
    df["state"]
    .value_counts()
    .head(10)
)

print(
    "\nTop 10 States with Highest Accident Counts:"
)

print(
    top_states
)

plt.figure(
    figsize=(12, 6)
)

top_states.plot(
    kind="bar"
)

plt.title(
    "Top 10 States with Highest Number of Accidents"
)

plt.xlabel(
    "State"
)

plt.ylabel(
    "Number of Accidents"
)

plt.xticks(
    rotation=45
)

plt.tight_layout()

plt.savefig(
    f"{output_folder}/12_top_10_states.png",
    dpi=300
)

plt.show()

# ============================================================
# 18. TOP ACCIDENT CAUSES
# ============================================================

top_causes = (
    df["cause"]
    .value_counts()
    .head(10)
)

print(
    "\nTop Accident Causes:"
)

print(
    top_causes
)

plt.figure(
    figsize=(12, 6)
)

top_causes.plot(
    kind="bar"
)

plt.title(
    "Top 10 Causes of Road Accidents"
)

plt.xlabel(
    "Cause"
)

plt.ylabel(
    "Number of Accidents"
)

plt.xticks(
    rotation=45
)

plt.tight_layout()

plt.savefig(
    f"{output_folder}/13_top_accident_causes.png",
    dpi=300
)

plt.show()

# ============================================================
# 19. WEEKDAY ANALYSIS
# ============================================================

day_order = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday"
]

day_counts = (
    df["day_of_week"]
    .value_counts()
    .reindex(
        day_order
    )
)

plt.figure(
    figsize=(10, 5)
)

day_counts.plot(
    kind="bar"
)

plt.title(
    "Accidents by Day of Week"
)

plt.xlabel(
    "Day"
)

plt.ylabel(
    "Number of Accidents"
)

plt.xticks(
    rotation=45
)

plt.tight_layout()

plt.savefig(
    f"{output_folder}/14_day_of_week.png",
    dpi=300
)

plt.show()

# ============================================================
# 20. ACCIDENT HOTSPOT ANALYSIS
# ============================================================

hotspots = (
    df.groupby(
        [
            "latitude",
            "longitude"
        ],
        observed=True
    )
    .size()
    .reset_index(
        name="accident_count"
    )
    .sort_values(
        "accident_count",
        ascending=False
    )
)

print(
    "\nTop 20 Accident Hotspots:"
)

print(
    hotspots.head(20)
)

hotspots.head(
    20
).to_csv(
    f"{output_folder}/top_20_hotspots.csv",
    index=False
)

# ============================================================
# 21. GEOGRAPHICAL ACCIDENT MAP
# ============================================================

plt.figure(
    figsize=(10, 7)
)

plt.scatter(
    df["longitude"],
    df["latitude"],
    s=5,
    alpha=0.5
)

plt.title(
    "Geographical Distribution of Road Accidents"
)

plt.xlabel(
    "Longitude"
)

plt.ylabel(
    "Latitude"
)

plt.tight_layout()

plt.savefig(
    f"{output_folder}/15_accident_geographical_distribution.png",
    dpi=300
)

plt.show()

# ============================================================
# 22. CORRELATION HEATMAP
# ============================================================

numeric_df = df.select_dtypes(
    include=["number"]
)

plt.figure(
    figsize=(14, 10)
)

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title(
    "Correlation Heatmap of Numerical Features"
)

plt.tight_layout()

plt.savefig(
    f"{output_folder}/16_correlation_heatmap.png",
    dpi=300
)

plt.show()

# ============================================================
# 23. RISK SCORE VS ACCIDENT SEVERITY
# ============================================================

plt.figure(
    figsize=(8, 5)
)

sns.boxplot(
    x="accident_severity",
    y="risk_score",
    data=df
)

plt.title(
    "Risk Score vs Accident Severity"
)

plt.xlabel(
    "Accident Severity"
)

plt.ylabel(
    "Risk Score"
)

plt.tight_layout()

plt.savefig(
    f"{output_folder}/17_risk_vs_severity.png",
    dpi=300
)

plt.show()

# ============================================================
# 24. CASUALTIES VS RISK
# ============================================================

plt.figure(
    figsize=(8, 5)
)

sns.scatterplot(
    x="casualties",
    y="risk_score",
    data=df,
    alpha=0.5
)

plt.title(
    "Casualties vs Accident Risk Score"
)

plt.xlabel(
    "Number of Casualties"
)

plt.ylabel(
    "Risk Score"
)

plt.tight_layout()

plt.savefig(
    f"{output_folder}/18_casualties_vs_risk.png",
    dpi=300
)

plt.show()

# ============================================================
# 25. VEHICLES VS RISK
# ============================================================

plt.figure(
    figsize=(8, 5)
)

sns.boxplot(
    x="vehicles_involved",
    y="risk_score",
    data=df
)

plt.title(
    "Vehicles Involved vs Accident Risk"
)

plt.xlabel(
    "Vehicles Involved"
)

plt.ylabel(
    "Risk Score"
)

plt.tight_layout()

plt.savefig(
    f"{output_folder}/19_vehicles_vs_risk.png",
    dpi=300
)

plt.show()

# ============================================================
# 26. SAVE EDA SUMMARY
# ============================================================

summary = {

    "total_accidents":
    len(df),

    "highest_accident_city":
    df["city"].value_counts().idxmax(),

    "highest_accident_state":
    df["state"].value_counts().idxmax(),

    "most_common_weather":
    df["weather"].value_counts().idxmax(),

    "most_common_road_type":
    df["road_type"].value_counts().idxmax(),

    "most_common_accident_cause":
    df["cause"].value_counts().idxmax(),

    "highest_accident_hour":
    df["hour"].value_counts().idxmax(),

    "average_risk_score":
    df["risk_score"].mean()

}

summary_df = pd.DataFrame(
    [summary]
)

summary_df.to_csv(
    f"{output_folder}/eda_summary.csv",
    index=False
)

# ============================================================
# COMPLETION
# ============================================================

print(
    "\n" + "=" * 70
)

print(
    "EDA COMPLETED SUCCESSFULLY"
)

print(
    "=" * 70
)

print(
    "\nEDA results saved in:"
)

print(
    "eda_results/"
)