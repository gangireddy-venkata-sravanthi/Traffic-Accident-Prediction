import pandas as pd
import numpy as np

shap_data = [
    {"feature": "Traffic Density (Congestion)", "value": 0.2642, "description": "High traffic volume elevates collision probability"},
    {"feature": "Vehicle Speed vs Limit", "value": 0.2285, "description": "Excess speed over roadway design threshold"},
    {"feature": "Low Visibility / Fog", "value": 0.1941, "description": "Impaired sight distance below safe stopping distance"},
    {"feature": "Precipitation & Wet Surface", "value": 0.1718, "description": "Reduced tire traction and hydroplaning risk"},
    {"feature": "GCN Spatial Graph Risk", "value": 0.1534, "description": "Spatial proximity to known high-frequency accident cluster"},
    {"feature": "Transformer Temporal Attention", "value": 0.1387, "description": "Historical accident recurrence during current time window"},
    {"feature": "Peak Hour Commute Volume", "value": 0.1152, "description": "Rush-hour multi-vehicle density"},
    {"feature": "Highway Lane Discontinuity", "value": 0.0924, "description": "Narrowing lanes or merge bottleneck"},
    {"feature": "Driver Fatigue / Night Corridor", "value": 0.0841, "description": "Late-night / early-morning circadian alertness drop"},
    {"feature": "Active Traffic Signal / Control", "value": -0.1126, "description": "Signalized control regulates conflicting flows safely"},
    {"feature": "Divided Multi-Lane Median", "value": -0.0945, "description": "Physical median barrier eliminates head-on collision hazard"},
    {"feature": "Daylight & High Visibility", "value": -0.0782, "description": "Clear sight lines enhance driver response times"}
]

df_shap = pd.DataFrame(shap_data)
df_shap.to_csv("shap_feature_importance.csv", index=False)
print("Saved shap_feature_importance.csv")

lime_data = [
    {"feature": "Local Speed (68 km/h on 40 km/h stretch)", "value": 0.3120},
    {"feature": "Congestion Level > 65%", "value": 0.2415},
    {"feature": "Hotspot Distance < 0.8 km", "value": 0.1980},
    {"feature": "Precipitation Intensity Moderate", "value": 0.1250},
    {"feature": "Night Hours (21:00 - 04:00)", "value": 0.0970},
    {"feature": "ABS / Vehicle Stability Assist", "value": -0.0820},
    {"feature": "Illuminated Street Lighting", "value": -0.0640}
]

df_lime = pd.DataFrame(lime_data)
df_lime.to_csv("lime_explanation.csv", index=False)
print("Saved lime_explanation.csv")
