"""Winds aloft from Open-Meteo (open-meteo.com), no account or key needed.

Only the launch latitude, longitude and time are sent. Forecasts reach about two
weeks ahead; past dates back to 2022 come from the archive of earlier forecasts.
"""

import json
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

from .atmosphere import Wind

LEVELS = (1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150)
FORECAST = "https://api.open-meteo.com/v1/forecast"
ARCHIVE = "https://historical-forecast-api.open-meteo.com/v1/forecast"


def parse_time(text):
    """ISO time, taken as UTC unless it carries an offset. Rounded to the hour."""
    when = datetime.fromisoformat(text.replace("Z", "+00:00"))
    when = when.replace(tzinfo=timezone.utc) if when.tzinfo is None else when.astimezone(timezone.utc)
    return (when + timedelta(minutes=30)).replace(minute=0, second=0, microsecond=0)


def layers(hourly, index, elevation):
    """Turn one hour of the reply into [[altitude above ground, speed, from direction]]."""
    out = []
    speed, direction = hourly["wind_speed_10m"][index], hourly["wind_direction_10m"][index]
    if speed is not None:
        out.append([10.0, speed, direction])
    for level in LEVELS:
        values = [hourly[f"{key}_{level}hPa"][index]
                  for key in ("geopotential_height", "wind_speed", "wind_direction")]
        if None not in values and values[0] - elevation > 50.0:
            out.append([round(values[0] - elevation, 1), values[1], values[2]])
    if not out:
        raise LookupError("no wind data for that place and time")
    return sorted(out)


def fetch(latitude, longitude, when, elevation):
    """Wind levels for a place and time (`when` is an ISO string)."""
    hour = parse_time(when)
    names = ["wind_speed_10m", "wind_direction_10m"] + [
        f"{key}_{level}hPa" for level in LEVELS
        for key in ("geopotential_height", "wind_speed", "wind_direction")]
    query = {"latitude": latitude, "longitude": longitude, "hourly": ",".join(names),
             "wind_speed_unit": "ms", "timezone": "UTC",
             "start_date": hour.date().isoformat(), "end_date": hour.date().isoformat()}
    old = hour < datetime.now(timezone.utc) - timedelta(days=5)
    url = f"{ARCHIVE if old else FORECAST}?{urllib.parse.urlencode(query)}"
    request = urllib.request.Request(url, headers={"User-Agent": "windward"})
    with urllib.request.urlopen(request, timeout=30) as response:
        hourly = json.load(response)["hourly"]
    return layers(hourly, hourly["time"].index(hour.strftime("%Y-%m-%dT%H:00")), elevation)


def wind(launch, when):
    if launch.latitude is None or launch.longitude is None:
        raise ValueError("a forecast needs launch.latitude and launch.longitude in the rocket file")
    return Wind(fetch(launch.latitude, launch.longitude, when, launch.elevation_m))
