"""Interactive 3D replay: one self-contained HTML file that works offline."""

import html
import json
from pathlib import Path

import numpy as np

TEMPLATE = Path(__file__).with_name("replay.html")

# column -> decimals kept in the page
COLUMNS = {"t": 3, "x": 2, "y": 2, "z": 2, "vx": 2, "vy": 2, "vz": 2, "speed": 2,
           "mach": 3, "accel": 2, "aoa": 2, "thrust": 0, "cg": 3,
           "nx": 5, "ny": 5, "nz": 5}


def _samples(body, coarse=0.25):
    """Columns for one body: full rate in free flight, thinned under parachute."""
    t = body["t"]
    chutes = [when for name, (when, _) in body.events.items() if name.startswith("chute:")]
    calm = np.zeros(len(t), dtype=bool)
    if chutes:
        calm = t > min(chutes) + 3.0
        for when in chutes:
            calm &= ~((t > when - 1.0) & (t < when + 3.0))
    keep, last = [], -np.inf
    for i, now in enumerate(t):
        if not calm[i] or now - last >= coarse or i == len(t) - 1:
            keep.append(i)
            last = now
    columns = {key: body[key][keep] for key in COLUMNS}

    # The centre of gravity jumps when stages part. Add a row just after the split
    # so the page never interpolates across it.
    if "separation" in body.events:
        when, position = body.events["separation"]
        i = int(np.searchsorted(columns["t"], when + 1e-9, side="right"))
        row = {key: values[min(i, len(values) - 1)] for key, values in columns.items()}
        row.update(t=when, x=position[0], y=position[1], z=position[2])
        columns = {key: np.insert(values, i, row[key]) for key, values in columns.items()}

    return {key: [None if np.isnan(v) else round(float(v), COLUMNS[key]) for v in values]
            for key, values in columns.items()}


def _events(rocket, bodies):
    """Every milestone as {t, body, label, phase}, in time order."""
    out = []

    def add(t, body, label, phase):
        out.append({"t": round(float(t), 3), "body": body, "label": label, "phase": phase})

    many = len(rocket.stages) > 1
    burning = "Powered ascent"
    burns = {rocket.stages[-1].name: 0.0}
    for index, body in enumerate(bodies):
        for name, (t, _) in body.events.items():
            kind, _, detail = name.partition(":")
            if kind == "liftoff":
                add(t, index, "Liftoff", "On the rail")
            elif kind == "rail_exit":
                add(t, index, "Off the rail", burning)
            elif kind == "ignition":
                burns[detail] = t
                add(t, index, f"{detail} ignition", burning)
            elif kind == "separation" and index > 0:
                add(t, 0, f"{body.name} separates", "Coasting up")
                add(t, index, f"{body.name} separates", "Coasting up")
            elif kind == "apogee":
                add(t, index, f"{body.name} apogee" if many else "Apogee", "Past apogee")
            elif kind == "chute":
                add(t, index, f"{detail[0].upper()}{detail[1:]} opens", f"Under {detail}")
            elif kind == "landing":
                add(t, index, f"{body.name} lands" if many else "Landing", "Landed")
    for stage in rocket.stages:
        if stage.name in burns and stage.motor:
            add(burns[stage.name] + stage.motor.burn_time, 0,
                f"{stage.name} burnout" if many else "Burnout", "Coasting up")
    return sorted(out, key=lambda e: e["t"])


def _stage(stage):
    return {
        "name": stage.name, "length": stage.length, "diameter": stage.diameter,
        "nose": stage.nose, "transitions": stage.transitions, "fins": vars(stage.fins) if stage.fins else None,
        "chutes": {c.name: {"cd_s": c.cd_s, "lag": c.lag} for c in stage.parachutes},
    }


def payload(rocket, launch, bodies):
    """Everything the page needs, as plain JSON types.

    Body 0 is the top of the stack; each later body is one dropped stage.
    """
    by_name = {s.name: s for s in rocket.stages}
    out = []
    for index, body in enumerate(bodies):
        stages = rocket.stages if index == 0 else [by_name[body.name]]
        out.append({
            "name": body.name,
            "start": 0.0 if index == 0 else round(float(body.events["separation"][0]), 3),
            "stages": [_stage(s) for s in stages],
            "chutes": [{"t": round(float(t), 3), "name": name.partition(":")[2]}
                       for name, (t, _) in body.events.items() if name.startswith("chute:")],
            "landed": body.landed,
            "samples": _samples(body),
        })
    return {
        "name": rocket.name,
        "rail": {"length": launch.rail_length, "inclination": launch.inclination,
                 "heading": launch.heading},
        "wind": [[h, *(round(float(v), 3) for v in launch.wind.velocity(h)[:2])]
                 for h, _, _ in launch.wind.levels],
        "events": _events(rocket, bodies),
        "bodies": out,
    }


def write(rocket, launch, bodies, path):
    data = json.dumps(payload(rocket, launch, bodies), separators=(",", ":"), allow_nan=False)
    page = TEMPLATE.read_text(encoding="utf-8")
    page = page.replace("__TITLE__", html.escape(rocket.name.split(" (")[0]))
    page = page.replace("__FLIGHT__", data.replace("<", "\\u003c"))
    Path(path).write_text(page, encoding="utf-8")
    return Path(path)
