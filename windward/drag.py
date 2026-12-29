"""Drag coefficient estimated from geometry, for rockets without measured drag data.

Component build-up: turbulent skin friction, base drag and nose wave drag
(after Fleeman, Tactical Missile Design). It tends to read low (no rail buttons or
surface roughness) and is least certain through the transonic band.
"""

from math import atan, log10, pi, sqrt

MACH = (0.05, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.5, 2.0, 2.5, 3.0)
FIN_THICKNESS = 0.02        # thickness to chord ratio
RISE_START, RISE_END = 0.8, 1.05


def _wave(mach, angle):
    """Wave drag of a pointed nose, blended in smoothly through Mach 1."""
    if mach <= RISE_START:
        return 0.0
    m = max(mach, RISE_END)
    full = (1.59 + 1.83 / m ** 2) * angle ** 1.69
    x = min((mach - RISE_START) / (RISE_END - RISE_START), 1.0)
    return full * x * x * (3.0 - 2.0 * x)


def estimate_cd(stages):
    """[[mach, cd], ...] for the stages flying together, referred to the widest diameter."""
    d_ref = max(s.diameter for s in stages)
    area = pi * d_ref ** 2 / 4.0
    length = sum(s.length for s in stages)
    top, bottom = stages[0], stages[-1]
    nose_length = top.nose["length"] if top.nose else 0.0
    body_wet = sum(pi * s.diameter * s.length for s in stages) - 0.33 * pi * top.diameter * nose_length
    fins_wet = sum(s.fins.count * (s.fins.root_chord + s.fins.tip_chord) * s.fins.span
                   for s in stages if s.fins)
    d_base = bottom.transitions[-1]["aft_diameter"] if bottom.transitions else bottom.diameter
    angle = atan(0.5 * d_ref / nose_length) if nose_length else 0.6

    table = []
    for mach in MACH:
        reynolds = max(mach * 340.0 * length / 1.46e-5, 1e5)
        cf = 0.455 / log10(reynolds) ** 2.58 / (1.0 + 0.144 * mach ** 2) ** 0.65
        friction = cf * ((1.0 + d_ref / (2.0 * length)) * body_wet +
                         (1.0 + 2.0 * FIN_THICKNESS) * fins_wet) / area
        base = (0.12 + 0.13 * mach ** 2 if mach < 1.0 else 0.25 / mach) * (d_base / d_ref) ** 2
        fin_wave = 0.0
        if mach > RISE_START:
            planform = sum(s.fins.count * s.fins.span * (s.fins.root_chord + s.fins.tip_chord) / 2
                           for s in stages if s.fins)
            x = min((mach - RISE_START) / (RISE_END - RISE_START), 1.0)
            fin_wave = x * 4.0 * FIN_THICKNESS ** 2 / sqrt(max(mach ** 2 - 1.0, 0.5)) * planform / area
        table.append([mach, round(friction + base + _wave(mach, angle) + fin_wave, 4)])
    return table
