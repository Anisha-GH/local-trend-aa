import os
from pytrends.request import TrendReq
import requests
import pandas as pd
from datetime import datetime

OPENWEATHER_KEY = os.getenv("OPENWEATHER_API_KEY")

pytrends = TrendReq(hl='en-US', tz=330)

def fetch_google_trends(keywords, geo="IN", timeframe="today 12-m"):
    """
    keywords: list of strings
    geo: 'IN' or 'IN-<STATECODE>' (pytrends uses geo codes like 'IN' or 'IN-DL' may vary)
    timeframe: pytrends timeframe string
    """
    pytrends.build_payload(kw_list=keywords, geo=geo, timeframe=timeframe)
    df = pytrends.interest_over_time()
    if 'isPartial' in df.columns:
        df = df.drop(columns=['isPartial'])
    return df  # datetime-indexed

def fetch_current_weather(city):
    if not OPENWEATHER_KEY:
        return {"error": "no api key set"}
    url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={OPENWEATHER_KEY}&units=metric"
    r = requests.get(url, timeout=10)
    if r.status_code != 200:
        return {"error": r.text}
    return r.json()

def detect_weather_signals(weather_json):
    """
    Simple mapping: return dict flags like {'rain':True, 'cold':False}
    """
    out = {"rain": False, "cold": False, "hot": False}
    if "weather" in weather_json and isinstance(weather_json["weather"], list):
        wmain = weather_json["weather"][0]["main"].lower()
        if "rain" in wmain or "drizzle" in wmain or "thunderstorm" in wmain:
            out["rain"] = True
    if "main" in weather_json:
        temp = weather_json["main"].get("temp")
        if temp is not None:
            if temp < 18:
                out["cold"] = True
            if temp > 30:
                out["hot"] = True
    return out

def pretty_pct_change(base, new):
    if base == 0:
        return "inf" if new>0 else "0%"
    return f"{(new-base)/base*100:.1f}%"