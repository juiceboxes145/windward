"""Monte Carlo dispersion: how far from the pad will each piece land?"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

from .drag import estimate_cd
from .flight import simulate

# one-sigma uncertainties
SIGMA = {
    "wind_speed": 0.20,       # fraction
    "wind_direction": 15.0,   # degrees
    "inclination": 1.0,       # degrees
    "heading": 2.0,           # degrees
    "thrust": 0.03,           # fraction
    "drag": 0.08,             # fraction
    "dry_mass": 0.01,         # fraction
    "chute": 0.10,            # fraction
}


def perturb(rocket, launch, rng):
    """One random variant of the rocket and launch conditions."""
    def factor(key):
        return max(1.0 + rng.normal(0.0, SIGMA[key]), 0.05)

    wind = launch.wind.perturbed(factor("wind_speed"),
                                 rng.normal(0.0, SIGMA["wind_direction"]))
    new_launch = replace(
        launch, wind=wind,
        inclination=min(launch.inclination + rng.normal(0.0, SIGMA["inclination"]), 90.0),
        heading=launch.heading + rng.normal(0.0, SIGMA["heading"]))

    drag = factor("drag")
    def scale_cd(table, stages):
        if table == "estimate":
            table = estimate_cd(stages)
        return None if table is None else [[m, cd * drag] for m, cd in table]
    stages = [replace(
        s,
        motor=s.motor.scaled(factor("thrust")) if s.motor else None,
        dry_mass=s.dry_mass * factor("dry_mass"),
        cd=scale_cd(s.cd, [s]),
        parachutes=[replace(c, cd_s=c.cd_s * factor("chute")) for c in s.parachutes],
    ) for s in rocket.stages]
    return replace(rocket, stages=stages, stack_cd=scale_cd(rocket.stack_cd, rocket.stages)), new_launch


def _one(job):
    rocket, launch, seed = job
    rocket, launch = perturb(rocket, launch, np.random.default_rng(seed))
    bodies = simulate(rocket, launch, dt_out=0.25)
    return {b.name: (float(b["z"].max()), float(b["x"][-1]), float(b["y"][-1]), b.landed)
            for b in bodies}


def run(rocket, launch, runs=200, seed=1, workers=None):
    """Return {body name: array of rows [apogee, east, north]}."""
    seeds = np.random.SeedSequence(seed).spawn(runs)
    jobs = [(rocket, launch, s) for s in seeds]
    if workers == 1:
        results = [_one(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_one, jobs, chunksize=2))
    out = {}
    for result in results:
        for name, (apogee, east, north, landed) in result.items():
            if landed:
                out.setdefault(name, []).append((apogee, east, north))
    return {name: np.array(rows) for name, rows in out.items()}


def ellipse(points, probability, n=120):
    """Outline of the Gaussian region holding `probability` of landings."""
    mean = points.mean(axis=0)
    values, vectors = np.linalg.eigh(np.cov(points.T))
    radius = np.sqrt(-2.0 * np.log(1.0 - probability))   # chi-square, 2 dof
    angle = np.linspace(0.0, 2.0 * np.pi, n)
    circle = np.vstack([np.cos(angle), np.sin(angle)])
    return mean + radius * (vectors @ (np.sqrt(np.maximum(values, 0.0))[:, None] * circle)).T


def statistics(rows):
    apogee, east, north = rows.T
    distance = np.hypot(east, north)
    return {
        "runs": len(rows),
        "apogee_mean_m": float(apogee.mean()),
        "apogee_std_m": float(apogee.std(ddof=1)),
        "landing_mean_east_m": float(east.mean()),
        "landing_mean_north_m": float(north.mean()),
        "drift_p95_m": float(np.percentile(distance, 95)),
    }
