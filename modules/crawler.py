import json
from datetime import datetime
from urllib.parse import quote_plus

import feedparser
import requests

TAIPEI_LAT = 25.0330
TAIPEI_LON = 121.5654

WEATHER_CODE = {
    0: "Clear", 1: "Mostly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Rime fog", 51: "Light drizzle", 53: "Drizzle", 55: "Heavy drizzle",
    61: "Light rain", 63: "Rain", 65: "Heavy rain", 66: "Freezing rain", 67: "Freezing rain",
    71: "Light snow", 73: "Snow", 75: "Heavy snow", 80: "Rain showers", 81: "Rain showers",
    82: "Heavy showers", 95: "Thunderstorm", 96: "Thunderstorm hail", 99: "Thunderstorm hail",
}

AQI_LEVEL = [
    (50, "Good"), (100, "Moderate"), (150, "Unhealthy for sensitive"),
    (200, "Unhealthy"), (300, "Very unhealthy"), (9999, "Hazardous"),
]


def _safe_get(url, params=None, timeout=8):
    try:
        r = requests.get(url, params=params, timeout=timeout, headers={"User-Agent": "MagicMirror/1.0"})
        r.raise_for_status()
        return r.json()
    except Exception:
        return None


def get_taipei_weather():
    """Fetch Taipei weather, UV, rain and AQI with offline fallback."""
    result = {
        "location": "Taipei",
        "updated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "ok": False,
        "temperature": None,
        "apparent_temperature": None,
        "humidity": None,
        "weather": "Unavailable",
        "uv_index": None,
        "uv_max": None,
        "rain_probability": None,
        "precipitation": None,
        "us_aqi": None,
        "pm2_5": None,
        "aqi_level": "Unavailable",
        "advice": "Network unavailable. Showing default data.",
    }

    weather = _safe_get(
        "https://api.open-meteo.com/v1/forecast",
        {
            "latitude": TAIPEI_LAT,
            "longitude": TAIPEI_LON,
            "current": "temperature_2m,relative_humidity_2m,apparent_temperature,precipitation,weather_code,uv_index",
            "daily": "uv_index_max,precipitation_probability_max,precipitation_sum",
            "timezone": "Asia/Taipei",
            "forecast_days": 1,
        },
    )
    air = _safe_get(
        "https://air-quality-api.open-meteo.com/v1/air-quality",
        {
            "latitude": TAIPEI_LAT,
            "longitude": TAIPEI_LON,
            "current": "us_aqi,pm2_5",
            "timezone": "Asia/Taipei",
        },
    )

    if weather and "current" in weather:
        cur = weather.get("current", {})
        daily = weather.get("daily", {})
        code = cur.get("weather_code")
        result.update(
            {
                "ok": True,
                "temperature": cur.get("temperature_2m"),
                "apparent_temperature": cur.get("apparent_temperature"),
                "humidity": cur.get("relative_humidity_2m"),
                "weather": WEATHER_CODE.get(code, f"Code {code}"),
                "uv_index": cur.get("uv_index"),
                "uv_max": (daily.get("uv_index_max") or [None])[0],
                "rain_probability": (daily.get("precipitation_probability_max") or [None])[0],
                "precipitation": cur.get("precipitation"),
                "advice": "",
            }
        )

    if air and "current" in air:
        cur = air.get("current", {})
        aqi = cur.get("us_aqi")
        result["us_aqi"] = aqi
        result["pm2_5"] = cur.get("pm2_5")
        if aqi is not None:
            for limit, label in AQI_LEVEL:
                if aqi <= limit:
                    result["aqi_level"] = label
                    break
        result["ok"] = True

    if result["ok"]:
        tips = []
        uv = result["uv_max"] or result["uv_index"] or 0
        rain = result["rain_probability"] or 0
        aqi = result["us_aqi"] or 0
        temp = result["temperature"]
        if temp is not None and temp <= 18:
            tips.append("Cool weather, bring a jacket.")
        if temp is not None and temp >= 30:
            tips.append("Hot weather, stay hydrated.")
        if uv >= 6:
            tips.append("High UV, use sunscreen.")
        if rain >= 50:
            tips.append("High rain chance, bring an umbrella.")
        if aqi > 100:
            tips.append("Air quality is poor, consider a mask.")
        result["advice"] = " ".join(tips) if tips else "Conditions look comfortable today."
    return result


def get_news(limit=5):
    """Fetch Google News RSS for Taiwan, world, sports with fallback."""
    feeds = {
        "taiwan": "https://news.google.com/rss?hl=zh-TW&gl=TW&ceid=TW:zh-Hant",
        "world": "https://news.google.com/rss/headlines/section/topic/WORLD?hl=zh-TW&gl=TW&ceid=TW:zh-Hant",
        "sports": "https://news.google.com/rss/headlines/section/topic/SPORTS?hl=zh-TW&gl=TW&ceid=TW:zh-Hant",
    }
    out = {}
    for key, url in feeds.items():
        items = []
        try:
            feed = feedparser.parse(url)
            for entry in getattr(feed, "entries", [])[:limit]:
                items.append(
                    {
                        "title": getattr(entry, "title", "No title"),
                        "link": getattr(entry, "link", ""),
                        "published": getattr(entry, "published", ""),
                        "source": getattr(getattr(entry, "source", None), "title", ""),
                    }
                )
        except Exception:
            items = []
        if not items:
            items = [{"title": "News unavailable (offline or feed error).", "link": "", "published": "", "source": ""}]
        out[key] = items
    return out


def get_news_brief(limit=2):
    """Compact text summary for TTS."""
    news = get_news(limit=limit)
    parts = []
    for cat, label in [("taiwan", "Taiwan"), ("world", "World"), ("sports", "Sports")]:
        titles = [n["title"] for n in news.get(cat, []) if n.get("title") and "unavailable" not in n["title"].lower()]
        if titles:
            parts.append(f"{label}: " + "；".join(titles[:limit]))
    return "。".join(parts) if parts else "目前無法取得新聞摘要。"


def get_daily_bundle():
    """Convenience bundle for UI/AI."""
    weather = get_taipei_weather()
    news = get_news(limit=5)
    return {
        "weather": weather,
        "news": news,
        "news_brief": get_news_brief(limit=2),
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


if __name__ == "__main__":
    print(json.dumps(get_daily_bundle(), ensure_ascii=False, indent=2))
