import requests
import pandas as pd

API_KEY = "21fa561677e3bae297bc6c894f73fa50"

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