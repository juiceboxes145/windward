"""Event-driven flight sequencing: rail, powered flight, staging, recovery, landing."""

from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp

from . import dynamics as dyn
from .atmosphere import isa
from .rocket import Vehicle

CHANNELS = ("t", "x", "y", "z", "vx", "vy", "vz", "accel", "mach", "q_dyn",
            "aoa", "margin", "mass", "speed", "thrust", "cg", "nx", "ny", "nz", "roll_rate")


@dataclass
class Body:
    """Flight history of one physical object (a stage or a stack that lands)."""
    name: str
    data: dict = field(default_factory=lambda: {k: [] for k in CHANNELS})
    events: dict = field(default_factory=dict)   # name -> (t, position)
    landed: bool = False

    def __getitem__(self, key):
        return self.data[key]

    def finish(self):
        self.data = {k: np.asarray(v) for k, v in self.data.items()}

    def summary(self):
        d, t_apogee = self.data, self.events.get("apogee", (np.inf,))[0]
        ascent = d["t"] <= t_apogee
        out = {
            "apogee_agl_m": float(d["z"].max()),
            "max_speed_ms": float(d["speed"].max()),
            "max_mach": float(d["mach"].max()),
            "max_ascent_accel_g": float(d["accel"][ascent].max() / 9.80665) if ascent.any() else 0.0,
            "max_q_kpa": float(d["q_dyn"].max() / 1000.0),
            "flight_time_s": float(d["t"][-1]),
        }
        if "apogee" in self.events:
            out["time_to_apogee_s"] = float(t_apogee)
        if "rail_exit" in self.events:
            t_exit = self.events["rail_exit"][0]
            i = int(np.searchsorted(d["t"], t_exit))
            out["rail_exit_speed_ms"] = float(d["speed"][i])
            out["rail_exit_margin_cal"] = float(d["margin"][i])
        if self.landed:
            out["impact_speed_ms"] = float(d["speed"][-1])
            out["landing_east_m"] = float(d["x"][-1])
            out["landing_north_m"] = float(d["y"][-1])
            out["drift_m"] = float(np.hypot(d["x"][-1], d["y"][-1]))
        return out


def _record(body, t, r, v, a, q, vehicle, launch, ignition, hanging=None, roll=np.nan):
    h = r[2]
    _, _, rho, sound = isa(launch.elevation_m + h, launch.delta_t)
    air = v - launch.wind.velocity(h)
    airspeed = float(np.linalg.norm(air))
    tau = None if ignition is None else t - ignition
    mp = vehicle.mass_properties(tau)
    mach = airspeed / sound
    aoa = margin = np.nan                       # undefined under parachute
    nose = (np.nan, np.nan, np.nan)             # unit vector the nose points along
    if hanging is not None:
        nose = -hanging / np.linalg.norm(hanging)
    if q is not None:
        nose = dyn.rotation_matrix(q)[:, 2]
        margin = vehicle.static_margin(mach, mp.cg)
        if airspeed > 1.0:
            aoa = np.degrees(dyn.angle_of_attack(dyn.rotation_matrix(q).T @ air))
    values = (t, r[0], r[1], r[2], v[0], v[1], v[2], np.linalg.norm(a), mach,
              0.5 * rho * airspeed ** 2, aoa, margin, mp.mass, np.linalg.norm(v),
              vehicle.thrust(tau), mp.cg, *nose, roll)
    for key, value in zip(CHANNELS, values):
        body.data[key].append(float(value))


def _event(function, direction):
    function.terminal = True
    function.direction = direction
    return function


def _solve(rhs, t0, t1, y0, events, max_step):
    sol = solve_ivp(rhs, (t0, t1), y0, method="RK45", events=events or None,
                    dense_output=True, rtol=1e-6, atol=1e-8, max_step=max_step)
    if not sol.success:
        raise RuntimeError(f"integration failed at t={sol.t[-1]:.2f}: {sol.message}")
    return sol


def _sample_times(t0, t1, dt):
    n = max(int(np.ceil((t1 - t0) / dt)), 1)
    return np.linspace(t0, t1, n + 1)[1:]


def _rail_phase(body, vehicle, launch, dt_out):
    direction = dyn.launch_direction(launch.inclination, launch.heading)
    q0 = dyn.quaternion_from_axis(direction)
    motor = vehicle.stages[-1].motor
    exit_event = _event(lambda t, y: y[0] - launch.rail_length, 1)
    sol = _solve(lambda t, y: dyn.rail_derivative(t, y, vehicle, launch, 0.0),
                 0.0, motor.burn_time, [0.0, 0.0], [exit_event], 0.01)
    if not sol.t_events[0].size:
        raise RuntimeError("the rocket never left the rail: thrust is too low")
    t_exit = float(sol.t[-1])
    for t in np.concatenate([[0.0], _sample_times(0.0, t_exit, dt_out)]):
        s, v = sol.sol(t)
        a = dyn.rail_derivative(t, [s, v], vehicle, launch, 0.0)[1]
        _record(body, t, s * direction, v * direction, a * direction, q0, vehicle, launch, 0.0, roll=0.0)
    s, v = sol.y[:, -1]
    body.events["liftoff"] = (0.0, np.zeros(3))
    body.events["rail_exit"] = (t_exit, s * direction)
    return t_exit, np.concatenate([s * direction, v * direction, q0, np.zeros(3)])


def _fly(body, vehicle, rocket, launch, t, state, ignition, t_max, dt_out):
    """Integrate one body from (t, state) to the ground, recursing at staging."""
    bodies = []
    chutes = [c for stage in vehicle.stages for c in stage.parachutes]
    pending = list(chutes)           # waiting for their trigger
    deploys = {}                     # deploy time -> parachute
    drag = None                      # (t_deploy, cd_s_before, chute) once under canopy
    separate_at = ignite_at = None
    if len(vehicle.stages) > 1 and ignition is not None:
        lower = vehicle.stages[-1]
        separate_at = ignition + lower.motor.burn_time + lower.separation_delay

    def drag_area(now):
        t0, before, chute = drag
        fill = 1.0 if chute.lag <= 0 else min(max((now - t0) / chute.lag, 0.0), 1.0)
        return before + (chute.cd_s - before) * fill

    while t < t_max - 1e-9:
        # next scheduled discontinuity
        times = [t_max] + [d for d in deploys if d > t]
        if separate_at is not None:
            times.append(separate_at)
        if ignite_at is not None:
            times.append(ignite_at)
        burning = False
        motor = vehicle.stages[-1].motor
        if ignition is not None and motor is not None and t < ignition + motor.burn_time - 1e-9:
            burning = True
            times.append(ignition + motor.burn_time)
        if drag is not None and t < drag[0] + drag[2].lag - 1e-9:
            times.append(drag[0] + drag[2].lag)
        t_next = max(min(times), t)

        events, names = [], []
        if state[2] > 0.0 and "apogee" not in body.events:
            events.append(_event(lambda _, y: y[5], -1))
            names.append("apogee")
        events.append(_event(lambda _, y: y[2], -1))
        names.append("ground")
        if "apogee" in body.events:
            for chute in pending:
                if chute.trigger != "apogee":
                    level = float(chute.trigger)
                    events.append(_event(lambda _, y, level=level: y[2] - level, -1))
                    names.append(chute)

        fired = []
        if t_next - t > 1e-9:
            if drag is None:
                def rhs(now, y):
                    return dyn.flight_derivative(now, y, vehicle, launch, ignition)
                max_step = 0.02 if burning else 0.25
            else:
                def rhs(now, y):
                    return dyn.descent_derivative(now, y, vehicle, launch, ignition, drag_area,
                                                  drag[2].line_length)
                max_step = 0.5
            sol = _solve(rhs, t, t_next, state, events, max_step)
            t_end = float(sol.t[-1])
            for now in _sample_times(t, t_end, dt_out):
                y = sol.sol(now)
                a = rhs(now, y)[3:6]
                if drag is None:
                    _record(body, now, y[0:3], y[3:6], a, y[6:10], vehicle, launch, ignition,
                            roll=np.degrees(y[12]))
                else:
                    _record(body, now, y[0:3], y[3:6], a, None, vehicle, launch, ignition,
                            hanging=y[6:9])
            t, state = t_end, sol.y[:, -1].copy()
            fired = [n for n, hits in zip(names, sol.t_events or []) if hits.size]
        else:
            t = t_next

        if "apogee" in fired:
            body.events["apogee"] = (t, state[0:3].copy())
            for chute in list(pending):
                # a main whose altitude is above apogee opens at apogee
                if chute.trigger == "apogee" or state[2] <= float(chute.trigger):
                    deploys[t + chute.delay] = chute
                    pending.remove(chute)
        for item in fired:
            if not isinstance(item, str) and item in pending:
                deploys[t + item.delay] = item
                pending.remove(item)
        if "ground" in fired:
            body.events["landing"] = (t, state[0:3].copy())
            body.landed = True
            break

        if separate_at is not None and t >= separate_at - 1e-9:
            separate_at = None
            vehicle, state, booster, booster_state = _separate(
                vehicle, rocket, state, t - ignition, drag is not None)
            body.events["separation"] = (t, state[0:3].copy())
            dropped = Body(booster.stages[0].name)
            dropped.events["separation"] = (t, booster_state[0:3].copy())
            bodies.extend(_fly(dropped, booster, rocket, launch, t, booster_state,
                               ignition, t_max, dt_out))
            body.name = "+".join(s.name for s in vehicle.stages)
            ignite_at = t + vehicle.stages[-1].ignition_delay
            ignition = None
            pending = [c for stage in vehicle.stages for c in stage.parachutes]
            deploys = {}

        if ignite_at is not None and t >= ignite_at - 1e-9:
            ignite_at, ignition = None, t
            body.events[f"ignition:{vehicle.stages[-1].name}"] = (t, state[0:3].copy())
            if len(vehicle.stages) > 1:
                lower = vehicle.stages[-1]
                separate_at = ignition + lower.motor.burn_time + lower.separation_delay

        for when in sorted(deploys):
            if t >= when - 1e-9:
                chute = deploys.pop(when)
                if drag is None:
                    before = vehicle.cd(0.0) * vehicle.area
                    # start the pendulum from the attitude and body rates at deployment
                    rot = dyn.rotation_matrix(state[6:10])
                    nose = rot[:, 2]
                    swing = -np.cross(rot @ state[10:13], nose)
                    state = np.concatenate([state[0:6], -nose, swing])
                else:
                    before = drag_area(t)
                drag = (t, before, chute)
                body.events[f"chute:{chute.name}"] = (t, state[0:3].copy())

    body.finish()
    return [body] + bodies


def _separate(vehicle, rocket, state, tau, under_chute):
    """Split off the lowest stage, keeping both parts where they were in space."""
    if under_chute:
        raise RuntimeError("a parachute opened before stage separation")
    upper = Vehicle(vehicle.stages[:-1], rocket.stack_cd)
    lower = Vehicle(vehicle.stages[-1:])
    stack_cg = vehicle.mass_properties(tau).cg
    upper_cg = upper.mass_properties(None).cg
    lower_cg = vehicle.offsets[-1] + lower.mass_properties(tau).cg
    rot = dyn.rotation_matrix(state[6:10])
    parts = []
    for cg in (upper_cg, lower_cg):
        arm = np.array([0.0, 0.0, stack_cg - cg])
        y = state.copy()
        y[0:3] += rot @ arm
        y[3:6] += rot @ np.cross(state[10:13], arm)
        parts.append(y)
    return upper, parts[0], lower, parts[1]


def simulate(rocket, launch, t_max=900.0, dt_out=0.05):
    """Fly the rocket. Returns a list of Body; the first is the top of the stack."""
    vehicle = Vehicle(rocket.stages, rocket.stack_cd)
    body = Body("+".join(s.name for s in vehicle.stages))
    t, state = _rail_phase(body, vehicle, launch, dt_out)
    return _fly(body, vehicle, rocket, launch, t, state, 0.0, t_max, dt_out)
