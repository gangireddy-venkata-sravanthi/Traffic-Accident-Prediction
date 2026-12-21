import os
from pathlib import Path
import requests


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

url = f"https://api.openweathermap.org/data/2.5/weather?q=Guntur&appid={API_KEY}&units=metric"

response = requests.get(url)

print("Status Code:", response.status_code)
print(response.text)