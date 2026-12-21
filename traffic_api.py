# ==========================================================
# REAL-TIME TRAFFIC API (TomTom)
# ==========================================================

import os
from pathlib import Path
import requests
import pandas as pd

print("=" * 60)
print("REAL-TIME TRAFFIC DATA")
print("=" * 60)

# ==========================================================
# TOMTOM API KEY (loaded from environment / .env)
# ==========================================================

def _get_env(key):
    if os.environ.get(key):
        return os.environ[key]
    env_file = Path(__file__).resolve().parent / ".env"
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                if k.strip() == key:
                    return v.strip().strip('"').strip("'")
    return ""


API_KEY = _get_env("TOMTOM_API_KEY")
if not API_KEY:
    raise RuntimeError("TOMTOM_API_KEY is not set in environment or .env")

# ==========================================================
# INPUT LOCATION
# ==========================================================

latitude = float(input("Enter Latitude  : "))
longitude = float(input("Enter Longitude : "))

# ==========================================================
# API URL
# ==========================================================

url = (
    f"https://api.tomtom.com/traffic/services/4/flowSegmentData/absolute/10/json"
    f"?key={API_KEY}&point={latitude},{longitude}"
)

# ==========================================================
# REQUEST
# ==========================================================

response = requests.get(url)

if response.status_code == 200:

    data = response.json()

    flow = data["flowSegmentData"]

    traffic = {

        "Latitude": latitude,
        "Longitude": longitude,
        "CurrentSpeed": flow["currentSpeed"],
        "FreeFlowSpeed": flow["freeFlowSpeed"],
        "CurrentTravelTime": flow["currentTravelTime"],
        "FreeFlowTravelTime": flow["freeFlowTravelTime"],
        "Confidence": flow["confidence"],
        "RoadClosure": flow["roadClosure"]

    }

    df = pd.DataFrame([traffic])

    print("\nTraffic Information")
    print(df)

    df.to_csv("realtime_traffic.csv", index=False)

    print("\nTraffic data saved successfully.")
    print("File : realtime_traffic.csv")

else:

    print("\nError")
    print("Status Code :", response.status_code)
    print(response.text)

print("=" * 60)