import requests

API_KEY = "21fa561677e3bae297bc6c894f73fa50"

url = f"https://api.openweathermap.org/data/2.5/weather?q=Guntur&appid={API_KEY}&units=metric"

response = requests.get(url)

print("Status Code:", response.status_code)
print(response.text)