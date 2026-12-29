"""International Standard Atmosphere and a layered wind profile."""

from bisect import bisect_right
from math import cos, exp, radians, sin, sqrt

import numpy as np

G0 = 9.80665            # m/s^2
R_AIR = 287.05287       # J/(kg K)
GAMMA = 1.4
R_EARTH = 6356766.0     # m

# (base geopotential altitude [m], temperature lapse rate [K/m])
_LAPSE = [(0.0, -0.0065), (11000.0, 0.0), (20000.0, 0.001), (32000.0, 0.0028),
          (47000.0, 0.0), (51000.0, -0.0028), (71000.0, -0.002)]


def _layer_values(base_t, base_p, lapse, dh):
    t = base_t + lapse * dh
    if lapse == 0.0:
        p = base_p * exp(-G0 * dh / (R_AIR * base_t))
    else:
        p = base_p * (t / base_t) ** (-G0 / (R_AIR * lapse))
    return t, p


def _build_layers():
    layers, t, p = [], 288.15, 101325.0
    for i, (h, lapse) in enumerate(_LAPSE):
        layers.append((h, lapse, t, p))
        if i + 1 < len(_LAPSE):
            t, p = _layer_values(t, p, lapse, _LAPSE[i + 1][0] - h)
    return layers


_LAYERS = _build_layers()
_BASES = [layer[0] for layer in _LAYERS]


def isa(altitude_asl, delta_t=0.0):
    """Return (temperature K, pressure Pa, density kg/m^3, speed of sound m/s).

    `delta_t` shifts temperature (a hot or cold day) at unchanged pressure.
    """
    h = R_EARTH * altitude_asl / (R_EARTH + altitude_asl)  # geopotential
    h = min(h, 84852.0)
    base_h, lapse, base_t, base_p = _LAYERS[max(bisect_right(_BASES, h) - 1, 0)]
    t, p = _layer_values(base_t, base_p, lapse, h - base_h)
    t += delta_t
    return t, p, p / (R_AIR * t), sqrt(GAMMA * R_AIR * t)


def gravity(altitude_asl):
    return G0 * (R_EARTH / (R_EARTH + altitude_asl)) ** 2


class Wind:
    """Horizontal wind interpolated between levels.

    Levels are (altitude above ground [m], speed [m/s], direction [deg]) with the
    meteorological convention: the direction the wind blows FROM, clockwise from north.
    """

    def __init__(self, levels=((0.0, 0.0, 0.0),)):
        self.levels = sorted(tuple(float(v) for v in level) for level in levels)
        self._h = np.array([lv[0] for lv in self.levels])
        self._east = np.array([-s * sin(radians(d)) for _, s, d in self.levels])
        self._north = np.array([-s * cos(radians(d)) for _, s, d in self.levels])

    def velocity(self, altitude_agl):
        """Air velocity in the East-North-Up frame."""
        return np.array([np.interp(altitude_agl, self._h, self._east),
                         np.interp(altitude_agl, self._h, self._north),
                         0.0])

    def perturbed(self, speed_factor, direction_offset_deg):
        return Wind([(h, s * speed_factor, d + direction_offset_deg)
                     for h, s, d in self.levels])
