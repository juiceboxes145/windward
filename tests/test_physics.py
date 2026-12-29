"""Checks against closed-form results and conservation laws."""

from dataclasses import replace
from math import log, sqrt
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from windward import dynamics, flight as sim, montecarlo
from windward.atmosphere import G0, Wind, gravity, isa
from windward.rocket import Launch, Motor, Parachute, Rocket, Stage, Vehicle, load

ROCKETS = Path(__file__).resolve().parents[1] / "rockets"


@pytest.fixture
def vacuum(monkeypatch):
    def no_air(altitude, delta_t=0.0):
        return 288.15, 0.0, 0.0, 340.0
    monkeypatch.setattr(dynamics, "isa", no_air)
    monkeypatch.setattr(sim, "isa", no_air)


def single():
    return load(ROCKETS / "single_stage.json")


def test_standard_atmosphere_table_values():
    t, p, rho, a = isa(0.0)
    assert (t, p) == pytest.approx((288.15, 101325.0))
    assert rho == pytest.approx(1.225, abs=1e-3)
    assert a == pytest.approx(340.29, abs=0.01)
    t, p, *_ = isa(11019.0)          # 11 km geopotential
    assert t == pytest.approx(216.65, abs=0.01)
    assert p == pytest.approx(22632.0, rel=1e-3)


def test_wind_direction_is_where_it_comes_from():
    east, north, up = Wind([(0, 10, 270)]).velocity(100.0)
    assert (east, north, up) == pytest.approx((10.0, 0.0, 0.0), abs=1e-9)


@pytest.mark.parametrize("inclination,heading", [(90, 0), (85, 90), (70, 225), (45, 10)])
def test_initial_attitude_points_along_rail(inclination, heading):
    direction = dynamics.launch_direction(inclination, heading)
    q = dynamics.quaternion_from_axis(direction)
    assert dynamics.rotation_matrix(q) @ [0, 0, 1] == pytest.approx(direction, abs=1e-9)


def test_vacuum_vertical_flight_matches_rocket_equation(vacuum):
    thrust, burn, propellant, dry = 2000.0, 3.0, 3.0, 12.0
    motor = Motor([[0, thrust], [burn, thrust]], propellant, 1.5, 0.5, 0.04)
    stage = Stage("s", 2.0, 0.1, dry, 1.0, (4.0, 0.02), [[0, 0.0]], motor=motor)
    body = sim.simulate(Rocket("r", [stage]), Launch(inclination=90.0))[0]

    exhaust = thrust * burn / propellant
    speed = exhaust * log((dry + propellant) / dry) - G0 * burn
    i = np.searchsorted(body["t"], burn)
    assert body["speed"][i] == pytest.approx(speed, rel=2e-3)
    # after burnout energy is conserved, with gravity falling off with altitude
    h_burnout = body["z"][i]
    climb = body["speed"][i] ** 2 / (2 * gravity(h_burnout))
    assert body["z"].max() == pytest.approx(h_burnout + climb, rel=2e-3)


def test_torque_free_tumble_conserves_angular_momentum(vacuum):
    rocket, launch = single()
    vehicle = Vehicle(rocket.stages)
    mp = vehicle.mass_properties(None)
    inertia = np.diag([mp.inertia_t, mp.inertia_t, mp.inertia_a])

    def momentum(y):
        return dynamics.rotation_matrix(y[6:10]) @ (inertia @ y[10:13])

    y0 = np.array([0, 0, 1000, 0, 0, 0, 1, 0, 0, 0, 0.7, -0.4, 6.0], dtype=float)
    sol = solve_ivp(dynamics.flight_derivative, (0, 5), y0, rtol=1e-9, atol=1e-11,
                    args=(vehicle, launch, None))
    assert momentum(sol.y[:, -1]) == pytest.approx(momentum(y0), rel=1e-6)


def test_calm_vertical_launch_goes_straight_up():
    rocket, launch = single()
    launch = replace(launch, wind=Wind(), inclination=90.0, latitude=None)
    body = sim.simulate(rocket, launch)[0]
    assert np.abs(body["x"]).max() < 1e-6
    assert np.abs(body["y"]).max() < 1e-6


def test_stable_rocket_weathercocks_into_the_wind():
    rocket, launch = single()
    launch = replace(launch, wind=Wind([(0, 8, 270)]), inclination=90.0)
    body = sim.simulate(rocket, launch)[0]
    apogee_east = body.events["apogee"][1][0]
    assert apogee_east < -50.0                    # flies west, into the wind
    assert body["x"][-1] > apogee_east            # then drifts downwind


def test_parachute_reaches_terminal_velocity():
    rocket, launch = single()
    stage = replace(rocket.stages[0], parachutes=[Parachute("p", 3.0, "apogee", 1.0, 1.0)])
    body = sim.simulate(replace(rocket, stages=[stage]), replace(launch, wind=Wind()))[0]
    mass = body["mass"][-1]
    _, _, rho, _ = isa(launch.elevation_m)
    expected = sqrt(2 * mass * G0 / (rho * 3.0))
    assert body["speed"][-1] == pytest.approx(expected, rel=0.01)


def test_propellant_is_used_up():
    rocket, _ = single()
    stage = rocket.stages[0]
    vehicle = Vehicle(rocket.stages)
    loaded = vehicle.mass_properties(0.0)
    empty = vehicle.mass_properties(stage.motor.burn_time)
    assert loaded.mass == pytest.approx(stage.dry_mass + stage.motor.propellant_mass)
    assert empty.mass == pytest.approx(stage.dry_mass)
    assert empty.cg < loaded.cg                   # aft propellant gone, CG moves forward


def test_staging_keeps_mass_and_lands_both_parts():
    rocket, launch = load(ROCKETS / "two_stage.json")
    sustainer, booster = sim.simulate(rocket, launch)
    t_sep = sustainer.events["separation"][0]
    i = np.searchsorted(sustainer["t"], t_sep, side="right")
    assert sustainer["mass"][i - 1] == pytest.approx(sustainer["mass"][i] + booster["mass"][0])
    assert sustainer.landed and booster.landed
    assert sustainer["z"].max() > booster["z"].max()
    assert "ignition:Sustainer" in sustainer.events


def test_motor_too_weak_to_lift_off():
    rocket, launch = single()
    weak = rocket.stages[0].motor.scaled(0.05)
    with pytest.raises(RuntimeError, match="never left the rail"):
        sim.simulate(replace(rocket, stages=[replace(rocket.stages[0], motor=weak)]), launch)


def test_dispersion_is_repeatable():
    rocket, launch = single()
    a = montecarlo.run(rocket, launch, runs=3, seed=7, workers=1)["Kestrel"]
    b = montecarlo.run(rocket, launch, runs=3, seed=7, workers=1)["Kestrel"]
    assert np.array_equal(a, b)
    assert a[:, 0].std() > 0


def test_ellipse_holds_the_stated_share_of_points():
    points = np.random.default_rng(0).multivariate_normal([50, -20], [[900, 300], [300, 400]], 20000)
    inverse = np.linalg.inv(np.cov(points.T))
    edge = montecarlo.ellipse(points, 0.95)[0] - points.mean(axis=0)
    delta = points - points.mean(axis=0)
    inside = np.einsum("ij,jk,ik->i", delta, inverse, delta) <= edge @ inverse @ edge
    assert inside.mean() == pytest.approx(0.95, abs=0.01)
