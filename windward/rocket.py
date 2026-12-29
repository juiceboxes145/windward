"""Vehicle definition: motors, stages, mass properties and aerodynamic surfaces.

Stations are distances in metres measured aft from the top of the stage (the nose
tip for the top stage). The widest stage sets the reference diameter.
"""

import json
from dataclasses import dataclass, field
from math import pi, radians, sqrt
from pathlib import Path

import numpy as np

from .atmosphere import Wind
from .drag import estimate_cd
from .motors import read_eng

NOSE_CP_FRACTION = {"conical": 2.0 / 3.0, "ogive": 0.466, "vonKarman": 0.5}


class Motor:
    """Solid motor: thrust curve plus a cylindrical propellant grain.

    Propellant is consumed in proportion to delivered impulse.
    """

    def __init__(self, thrust_curve, propellant_mass, position, length, radius):
        curve = np.asarray(thrust_curve, dtype=float)
        self.time, self.force = curve[:, 0], curve[:, 1]
        if self.time[0] != 0.0 or np.any(np.diff(self.time) <= 0):
            raise ValueError("thrust curve times must start at 0 and increase")
        if np.any(self.force < 0):
            raise ValueError("thrust cannot be negative")
        steps = 0.5 * (self.force[1:] + self.force[:-1]) * np.diff(self.time)
        self._impulse = np.concatenate([[0.0], np.cumsum(steps)])
        self.total_impulse = float(self._impulse[-1])
        self.burn_time = float(self.time[-1])
        self.propellant_mass = float(propellant_mass)
        self.position = float(position)   # station of the grain centre
        self.length = float(length)
        self.radius = float(radius)

    def thrust(self, tau):
        """Thrust [N] `tau` seconds after ignition."""
        if tau < 0.0 or tau > self.burn_time:
            return 0.0
        return float(np.interp(tau, self.time, self.force))

    def remaining_mass(self, tau):
        burnt = float(np.interp(tau, self.time, self._impulse)) / self.total_impulse
        return self.propellant_mass * (1.0 - burnt)

    def mass_flow(self, tau):
        return self.propellant_mass * self.thrust(tau) / self.total_impulse

    def scaled(self, factor):
        curve = np.column_stack([self.time, self.force * factor])
        return Motor(curve, self.propellant_mass, self.position, self.length, self.radius)


@dataclass
class Fins:
    count: int
    root_chord: float
    tip_chord: float
    span: float
    sweep: float        # leading-edge sweep length
    position: float     # station of the root leading edge
    cant: float = 0.0   # degrees; positive rolls the rocket counter-clockwise seen from the nose

    def roll_arms(self, body_diameter):
        """Area-weighted mean of the spanwise radius and of its square."""
        y = np.linspace(0.0, self.span, 201)
        chord = self.root_chord + (self.tip_chord - self.root_chord) * y / self.span
        r = body_diameter / 2.0 + y
        area = np.trapezoid(chord, y)
        return (float(np.trapezoid(chord * r, y) / area),
                float(np.trapezoid(chord * r * r, y) / area))

    def cn_alpha(self, diameter):
        """Barrowman normal-force slope per radian, with fin-body interference."""
        radius = diameter / 2.0
        mid_chord = sqrt(self.span ** 2 +
                         (self.sweep + (self.tip_chord - self.root_chord) / 2.0) ** 2)
        fins = (4.0 * self.count * (self.span / diameter) ** 2 /
                (1.0 + sqrt(1.0 + (2.0 * mid_chord /
                                   (self.root_chord + self.tip_chord)) ** 2)))
        return fins * (1.0 + radius / (self.span + radius))

    def centre_of_pressure(self):
        cr, ct = self.root_chord, self.tip_chord
        return (self.position + self.sweep * (cr + 2.0 * ct) / (3.0 * (cr + ct)) +
                (cr + ct - cr * ct / (cr + ct)) / 6.0)


@dataclass
class Parachute:
    name: str
    cd_s: float                  # drag coefficient times area [m^2]
    trigger: object = "apogee"   # "apogee" or altitude above ground [m]
    delay: float = 0.0           # seconds from trigger to line stretch
    lag: float = 1.0             # seconds to inflate
    line_length: float = 3.0     # riser length, sets how fast the rocket swings [m]


@dataclass
class Stage:
    name: str
    length: float
    diameter: float
    dry_mass: float
    dry_cg: float
    dry_inertia: tuple           # (transverse, axial) about the dry CG [kg m^2]
    cd: list                     # [[mach, cd], ...] when flying on its own
    motor: Motor = None
    nose: dict = None            # {"kind": ..., "length": ...}
    fins: Fins = None
    parachutes: list = field(default_factory=list)
    separation_delay: float = 1.0   # after this stage burns out
    ignition_delay: float = 0.0     # after the stage below separates
    transitions: list = field(default_factory=list)  # {position, length, fore_diameter, aft_diameter}
    ballast: dict = None            # {"mass": kg, "position": station}


@dataclass
class MassProperties:
    mass: float
    cg: float                    # station from the top of the vehicle
    inertia_t: float
    inertia_a: float
    mdot: float
    jet_damping: float           # N m s, opposes pitch and yaw rates


class Vehicle:
    """The stages currently bolted together, top to bottom."""

    def __init__(self, stages, stack_cd=None):
        self.stages = list(stages)
        self.diameter = max(s.diameter for s in self.stages)
        self.area = pi * self.diameter ** 2 / 4.0
        self.offsets = np.concatenate(
            [[0.0], np.cumsum([s.length for s in self.stages])[:-1]])
        cd = self.stages[0].cd if len(self.stages) == 1 or stack_cd is None else stack_cd
        if cd == "estimate":
            cd = estimate_cd(self.stages)
        self._cd_mach = np.array([p[0] for p in cd], dtype=float)
        self._cd = np.array([p[1] for p in cd], dtype=float)
        self.surfaces = self._surfaces()
        # (CN_alpha, cant in radians, mean radius, mean square radius) per fin set
        self.roll_surfaces = [
            (self._fin_slope(s), radians(s.fins.cant), *s.fins.roll_arms(s.diameter))
            for s in self.stages if s.fins]

    def _fin_slope(self, stage):
        """Fin CN_alpha referred to the vehicle's reference area."""
        return stage.fins.cn_alpha(stage.diameter) * (stage.diameter / self.diameter) ** 2

    def _surfaces(self):
        """(station, incompressible CN_alpha, is_fin) for each lifting surface."""
        top = self.stages[0]
        if top.nose:
            station = NOSE_CP_FRACTION[top.nose["kind"]] * top.nose["length"]
        else:
            station = 0.0        # blunt front of a separated lower stage
        front = top.transitions[0]["fore_diameter"] if top.transitions and not top.nose \
            else top.diameter
        surfaces = [(station, 2.0 * (front / self.diameter) ** 2, False)]
        for stage, offset in zip(self.stages, self.offsets):
            for t in stage.transitions:
                fore, aft = t["fore_diameter"], t["aft_diameter"]
                if abs(aft - fore) < 1e-9:
                    continue
                ratio = fore / aft
                cp = t["length"] / 3.0 * (1.0 + (1.0 - ratio) / (1.0 - ratio * ratio))
                surfaces.append((offset + t["position"] + cp,
                                 2.0 * (aft ** 2 - fore ** 2) / self.diameter ** 2, False))
            if stage.fins:
                surfaces.append((offset + stage.fins.centre_of_pressure(),
                                 self._fin_slope(stage), True))
        return surfaces

    def cd(self, mach):
        return float(np.interp(mach, self._cd_mach, self._cd))

    @staticmethod
    def compressibility(mach):
        """Prandtl-Glauert style factor for fins, bounded through the transonic band."""
        return 1.0 / sqrt(max(abs(1.0 - mach * mach), 0.36))

    def centre_of_pressure(self, mach=0.0):
        k = self.compressibility(mach)
        slopes = [cna * (k if is_fin else 1.0) for _, cna, is_fin in self.surfaces]
        return sum(x * c for (x, _, _), c in zip(self.surfaces, slopes)) / sum(slopes)

    def static_margin(self, mach, cg):
        return (self.centre_of_pressure(mach) - cg) / self.diameter

    def thrust(self, tau):
        """Only the lowest stage burns; `tau` is time since its ignition (or None)."""
        motor = self.stages[-1].motor
        return 0.0 if motor is None or tau is None else motor.thrust(tau)

    def mass_properties(self, tau):
        parts = []          # (mass, station, own transverse I, axial I)
        lower = len(self.stages) - 1
        mdot, grain_station = 0.0, 0.0
        for i, (stage, offset) in enumerate(zip(self.stages, self.offsets)):
            parts.append((stage.dry_mass, offset + stage.dry_cg, *stage.dry_inertia))
            if stage.ballast:
                parts.append((stage.ballast["mass"], offset + stage.ballast["position"], 0.0, 0.0))
            motor = stage.motor
            if motor is None:
                continue
            if i < lower or tau is None:      # not yet lit
                m = motor.propellant_mass
            else:
                m = motor.remaining_mass(tau)
                mdot = motor.mass_flow(tau)
                grain_station = offset + motor.position
            parts.append((m, offset + motor.position,
                          m * (3.0 * motor.radius ** 2 + motor.length ** 2) / 12.0,
                          m * motor.radius ** 2 / 2.0))
        mass = sum(p[0] for p in parts)
        cg = sum(p[0] * p[1] for p in parts) / mass
        inertia_t = sum(it + m * (x - cg) ** 2 for m, x, it, _ in parts)
        inertia_a = sum(ia for *_, ia in parts)
        nozzle = self.offsets[-1] + self.stages[-1].length
        damping = max(mdot * ((nozzle - cg) ** 2 - (grain_station - cg) ** 2), 0.0)
        return MassProperties(mass, cg, inertia_t, inertia_a, mdot, damping)


@dataclass
class Rocket:
    name: str
    stages: list                 # top to bottom
    stack_cd: list = None


@dataclass
class Launch:
    elevation_m: float = 0.0     # launch site height above sea level
    rail_length: float = 5.0     # effective guided length
    inclination: float = 85.0    # degrees above the horizon
    heading: float = 0.0         # degrees clockwise from north
    wind: Wind = field(default_factory=Wind)
    delta_t: float = 0.0         # temperature offset from ISA [K]
    latitude: float = None       # degrees; turns on the Coriolis force
    longitude: float = None      # degrees; used to fetch forecasts


def _motor_from_dict(d, base):
    d = dict(d)
    if "eng" in d:
        data = read_eng(Path(base) / d.pop("eng"))
        d = {"thrust_curve": data["thrust_curve"], "propellant_mass": data["propellant_mass"],
             "length": data["length"], "radius": 0.4 * data["diameter"], **d}
    return Motor(**d)


def _stage_from_dict(d, base):
    d = dict(d)
    if d.get("motor"):
        d["motor"] = _motor_from_dict(d["motor"], base)
    if d.get("fins"):
        d["fins"] = Fins(**d["fins"])
    d["parachutes"] = [Parachute(**p) for p in d.get("parachutes", [])]
    d["dry_inertia"] = tuple(d["dry_inertia"])
    return Stage(**d)


def from_dict(data, base="."):
    """Build (Rocket, Launch). Motor file paths are relative to `base`."""
    stages = [_stage_from_dict(s, base) for s in data["stages"]]
    if stages[-1].motor is None:
        raise ValueError("the lowest stage needs a motor")
    rocket = Rocket(data["name"], stages, data.get("stack_cd"))
    launch = dict(data.get("launch", {}))
    if "wind" in launch:
        launch["wind"] = Wind(launch["wind"])
    return rocket, Launch(**launch)


def load(path):
    """Read a JSON rocket file and return (Rocket, Launch)."""
    path = Path(path)
    return from_dict(json.loads(path.read_text(encoding="utf-8")), path.parent)
