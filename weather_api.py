import os
from pathlib import Path
import requests
import pandas as pd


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


API_KEY = _get_env("OPENWEATHER_API_KEY")
if not API_KEY:
    raise RuntimeError("OPENWEATHER_API_KEY is not set in environment or .env")

city = input("Enter City Name: ")

url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={API_KEY}&units=metric"

response = requests.get(url)

if response.status_code == 200:

    data = response.json()

    weather = {
        "City": data["name"],
        "Temperature": data["main"]["temp"],
        "Humidity": data["main"]["humidity"],
        "Pressure": data["main"]["pressure"],
        "Visibility": data["visibility"] / 1000,
        "WindSpeed": data["wind"]["speed"],
        "Weather": data["weather"][0]["main"],
        "Latitude": data["coord"]["lat"],
        "Longitude": data["coord"]["lon"]
    }

    df = pd.DataFrame([weather])

    print(df)

    df.to_csv("realtime_weather.csv", index=False)

    print("\nWeather data saved successfully.")

else:

    print("Status:", response.status_code)
    print(response.text)