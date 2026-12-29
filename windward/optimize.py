"""Search design values for a target apogee while keeping the rocket stable."""

import copy

import numpy as np
from scipy.optimize import differential_evolution

from .flight import simulate
from .rocket import from_dict


def set_path(data, path, value):
    """Set a value such as 'stages.0.fins.span' in the rocket dictionary."""
    *parents, last = path.split(".")
    for key in parents:
        data = data[int(key)] if isinstance(data, list) else data.setdefault(key, {})
    if isinstance(data, list):
        data[int(last)] = value
    else:
        data[last] = value


def evaluate(data, base):
    """(apogee of the top body, smallest static margin from rail exit to 30 m/s before apogee)."""
    rocket, launch = from_dict(data, base)
    bodies = simulate(rocket, launch, dt_out=0.1)
    margins = []
    for body in bodies:
        t_apogee = body.events.get("apogee", (np.inf,))[0]
        start = body.events.get("rail_exit", body.events.get("separation", (0.0,)))[0]
        keep = (body["t"] >= start) & (body["t"] <= t_apogee) & (body["speed"] > 30.0)
        values = body["margin"][keep]
        values = values[~np.isnan(values)]
        if body is bodies[0] and values.size:
            margins.append(values.min())
    return float(bodies[0]["z"].max()), float(min(margins, default=-np.inf))


def optimize(data, base, variables, apogee, min_margin=1.5, iterations=20, seed=1):
    """`variables` maps a dotted path to (low, high). Returns (design, values, apogee, margin)."""
    names = list(variables)

    def build(x):
        design = copy.deepcopy(data)
        for name, value in zip(names, x):
            set_path(design, name, float(value))
        return design

    def cost(x):
        try:
            height, margin = evaluate(build(x), base)
        except (RuntimeError, ValueError):
            return 1e9
        return abs(height - apogee) / apogee + 10.0 * max(min_margin - margin, 0.0)

    result = differential_evolution(cost, [variables[n] for n in names], seed=seed,
                                    maxiter=iterations, popsize=8, tol=1e-4, polish=False)
    design = build(result.x)
    height, margin = evaluate(design, base)
    return design, dict(zip(names, map(float, result.x))), height, margin
