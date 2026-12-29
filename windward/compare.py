"""Compare a simulated flight with an altimeter log."""

import csv

import matplotlib.pyplot as plt
import numpy as np

from .plots import COLORS, INK, MUTED


def read_log(path):
    """CSV with `time_s` and `altitude_m` (above ground) columns; other lines starting # are notes."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith("#")))
    if not rows or not {"time_s", "altitude_m"} <= set(rows[0]):
        raise ValueError(f"{path}: needs time_s and altitude_m columns")
    t = np.array([float(r["time_s"]) for r in rows])
    z = np.array([float(r["altitude_m"]) for r in rows])
    order = np.argsort(t, kind="stable")
    return t[order], z[order]


def compare(body, t, z):
    """Measured against simulated. Times are seconds after liftoff."""
    top = int(np.argmax(z))
    sim_top = int(np.argmax(body["z"]))
    up = t <= t[top]
    error = np.interp(t[up], body["t"], body["z"]) - z[up]
    return {
        "apogee_measured_m": float(z[top]),
        "apogee_simulated_m": float(body["z"][sim_top]),
        "apogee_error_pct": float(100.0 * (body["z"][sim_top] - z[top]) / z[top]),
        "time_to_apogee_measured_s": float(t[top]),
        "time_to_apogee_simulated_s": float(body["t"][sim_top]),
        "ascent_rms_error_m": float(np.sqrt(np.mean(error ** 2))),
    }


def plot(body, t, z, title, path):
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(t, z, color=INK, label="altimeter")
    ax.plot(body["t"], body["z"], color=COLORS[0], label="simulation")
    ax.set_xlim(0, max(t[-1], 1.0))
    ax.set_title(f"{title}\nSimulated and measured altitude")
    ax.set_xlabel("time after liftoff (s)", color=MUTED)
    ax.set_ylabel("altitude above ground (m)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
