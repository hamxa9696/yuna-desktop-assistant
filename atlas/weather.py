"""Weather from Open-Meteo (free, no account, no key): today's numbers in plain words. The owner's city is remembered in
workspace/settings.json the first time they name one."""
from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from pathlib import Path

SETTINGS = Path(__file__).resolve().parent.parent / "workspace" / "settings.json"
WEATHER_RE = re.compile(r"\b(weather|temperature|forecast|will it rain|is it (?:going to )?rain|how (?:hot|cold) is it|raining)\b", re.I)
CITY_RE = re.compile(r"\b(?:in|at|for)\s+([a-z][a-z .'-]{1,40}?)(?:\s+(?:today|tomorrow|now|right now|this week|please))?[?.!]*$", re.I)
CODES = {0: "clear sky", 1: "mostly clear", 2: "partly cloudy", 3: "cloudy", 45: "foggy", 48: "foggy", 51: "light drizzle",
         53: "drizzle", 55: "heavy drizzle", 61: "light rain", 63: "rain", 65: "heavy rain", 66: "freezing rain", 67: "freezing rain",
         71: "light snow", 73: "snow", 75: "heavy snow", 77: "snow grains", 80: "rain showers", 81: "rain showers",
         82: "heavy rain showers", 85: "snow showers", 86: "snow showers", 95: "a thunderstorm", 96: "a thunderstorm with hail",
         99: "a thunderstorm with hail"}


def _get(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "local-assistant/1.0"})
    with urllib.request.urlopen(req, timeout=12) as r:
        return json.loads(r.read().decode("utf-8"))


def settings() -> dict:
    try:
        return json.loads(SETTINGS.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_setting(key: str, value) -> None:
    s = settings()
    s[key] = value
    SETTINGS.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS.write_text(json.dumps(s, indent=1), encoding="utf-8")


def city_in(text: str) -> str | None:
    m = CITY_RE.search(text.strip())
    if not m:
        return None
    c = m.group(1).strip(" .")
    return None if c.lower() in ("the", "my area", "my city", "here", "general") else c


def report(city: str) -> str:
    g = _get("https://geocoding-api.open-meteo.com/v1/search?count=1&name=" + urllib.parse.quote(city))
    if not g.get("results"):
        raise RuntimeError("I couldn't find a place called %s" % city)
    p = g["results"][0]
    f = _get("https://api.open-meteo.com/v1/forecast?latitude=%s&longitude=%s&timezone=auto&forecast_days=2"
             "&current=temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,wind_speed_10m"
             "&daily=temperature_2m_max,temperature_2m_min,precipitation_probability_max,weather_code" % (p["latitude"], p["longitude"]))
    c, d = f["current"], f["daily"]
    where = p["name"] + (", " + p["country"] if p.get("country") else "")
    rain = d["precipitation_probability_max"]
    return ("Right now in %s: %s, %.0f°C (feels like %.0f°C), humidity %d%%, wind %.0f km/h.\n"
            "Today: %.0f° to %.0f°C, %s, %s%% chance of rain.\nTomorrow: %.0f° to %.0f°C, %s, %s%% chance of rain."
            % (where, CODES.get(c["weather_code"], "mixed weather"), c["temperature_2m"], c["apparent_temperature"],
               c["relative_humidity_2m"], c["wind_speed_10m"], d["temperature_2m_min"][0], d["temperature_2m_max"][0],
               CODES.get(d["weather_code"][0], "mixed"), rain[0] if rain[0] is not None else "?",
               d["temperature_2m_min"][1], d["temperature_2m_max"][1], CODES.get(d["weather_code"][1], "mixed"),
               rain[1] if rain[1] is not None else "?"))
