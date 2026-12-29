"""Checks for motor files, extra physics, forecasts, flight comparison and the optimiser."""

import json
from dataclasses import replace
from math import radians
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from windward import compare, dynamics, forecast, optimize
from windward.atmosphere import Wind
from windward.drag import estimate_cd
from windward.motors import read_eng
from windward.rocket import Vehicle, load
from windward.flight import simulate

ROOT = Path(__file__).resolve().parents[1]


def single():
    return load(ROOT / "rockets/single_stage.json")


@pytest.mark.parametrize("path", sorted((ROOT / "motors").glob("*.eng")), ids=lambda p: p.stem)
def test_motor_files_match_their_designation(path):
    data = read_eng(path)
    t, force = np.array(data["thrust_curve"]).T
    assert t[0] == 0 and np.all(np.diff(t) > 0) and force[-1] == 0
    impulse = np.trapezoid(force, t)
    letter = next(c for c in path.stem.split("_")[1] if c in "KLM")
    low = {"K": 1280, "L": 2560, "M": 5120}[letter]     # impulse class limits, N s
    assert 0.98 * low < impulse < 2.0 * low


def test_canted_fins_settle_at_the_predicted_roll_rate():
    rocket, launch = single()
    stage = rocket.stages[0]
    stage = replace(stage, fins=replace(stage.fins, cant=1.0))
    vehicle = Vehicle([stage])
    speed = 100.0
    y0 = np.array([0, 0, 1000, 0, 0, speed, 1, 0, 0, 0, 0, 0, 0], dtype=float)
    _, _, r_mean, r_square = vehicle.roll_surfaces[0]
    steady = speed * radians(1.0) * r_mean / r_square
    y = y0.copy()
    y[12] = steady
    rate = dynamics.flight_derivative(0.0, y, vehicle, replace(launch, wind=Wind()), None)
    assert rate[12] == pytest.approx(0.0, abs=1e-6)
    assert dynamics.flight_derivative(0.0, y0, vehicle, replace(launch, wind=Wind()), None)[12] > 0


def test_uncanted_rocket_does_not_roll():
    body = simulate(*single())[0]
    assert np.nanmax(np.abs(body["roll_rate"])) == 0.0


def test_boattail_moves_the_centre_of_pressure_forward():
    rocket, _ = single()
    stage = rocket.stages[0]
    tail = {"position": 2.45, "length": 0.1, "fore_diameter": 0.127, "aft_diameter": 0.09}
    with_tail = Vehicle([replace(stage, transitions=[tail])])
    assert with_tail.centre_of_pressure() < Vehicle([stage]).centre_of_pressure()


def test_falling_body_is_deflected_east_in_the_north():
    a = dynamics.coriolis(np.array([0.0, 0.0, -100.0]), 45.0)
    assert a[0] > 0 and a[1] == 0 and a[2] == 0
    assert dynamics.coriolis(np.array([1.0, 2.0, 3.0]), None) == pytest.approx(0.0)


def test_rocket_swings_under_the_parachute_and_settles():
    body = simulate(*single())[0]
    opened = body.events["chute:drogue"][0]
    tilt = np.degrees(np.arccos(np.clip(body["nz"], -1, 1)))
    early = tilt[(body["t"] > opened) & (body["t"] < opened + 5)]
    late = tilt[body["t"] > body["t"][-1] - 10]
    assert early.max() > 20 > late.max()


@pytest.mark.parametrize("name", ["single_stage", "two_stage", "ndrt_2020", "bella_lui"])
def test_estimated_drag_is_plausible_and_rises_through_mach_one(name):
    rocket, _ = load(ROOT / f"rockets/{name}.json")
    table = dict(estimate_cd(rocket.stages))
    assert 0.15 < table[0.4] < 0.8
    assert table[0.4] < table[1.05] < 1.6


@pytest.mark.parametrize("name,tolerance", [("ndrt_2020", 0.02), ("bella_lui", 0.04)])
def test_apogee_matches_the_real_flight(name, tolerance):
    rocket, launch = load(ROOT / f"rockets/{name}.json")
    t, z = compare.read_log(ROOT / f"flights/{name}.csv")
    stats = compare.compare(simulate(rocket, launch)[0], t, z)
    assert abs(stats["apogee_error_pct"]) < 100 * tolerance


def test_forecast_reply_becomes_wind_above_ground():
    hourly = {"wind_speed_10m": [3.0], "wind_direction_10m": [270]}
    for level in forecast.LEVELS:
        hourly[f"geopotential_height_{level}hPa"] = [(1000 - level) * 10.0]
        hourly[f"wind_speed_{level}hPa"] = [5.0]
        hourly[f"wind_direction_{level}hPa"] = [280]
    levels = forecast.layers(hourly, 0, 1400.0)
    assert levels[0] == [10.0, 3.0, 270]
    assert levels[1][0] == 100.0                  # 1500 m level is 100 m above the site
    assert [h for h, _, _ in levels] == sorted(h for h, _, _ in levels)
    assert forecast.parse_time("2027-01-05T15:40").hour == 16


def test_optimiser_reaches_the_target_apogee():
    path = ROOT / "rockets/single_stage.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["stages"][0]["ballast"] = {"mass": 0.0, "position": 0.6}
    _, values, apogee, margin = optimize.optimize(
        data, path.parent, {"stages.0.ballast.mass": (0.0, 6.0)}, 2700.0, iterations=8)
    assert apogee == pytest.approx(2700.0, rel=0.02)
    assert margin >= 1.5 and 0 < values["stages.0.ballast.mass"] < 6
