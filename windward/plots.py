"""Static figures. One y-axis per panel; colour identifies the body."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from .montecarlo import ellipse

COLORS = ["#257de0", "#f47230", "#00b894"]     # assigned to bodies in fixed order
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.titlecolor": INK,
    "axes.titlelocation": "left", "axes.titlesize": 11, "axes.labelsize": 9,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.6, "legend.frameon": False, "legend.fontsize": 9,
})

PANELS = [("z", "Altitude above ground", "m"), ("speed", "Speed", "m/s"),
          ("mach", "Mach number", ""), ("accel", "Acceleration magnitude (ascent)", "g"),
          ("aoa", "Angle of attack (ascent)", "deg"), ("margin", "Static margin (ascent)", "calibres")]


def _legend(fig, bodies):
    if len(bodies) > 1:
        handles = [plt.Line2D([], [], color=c, label=b.name) for b, c in zip(bodies, COLORS)]
        fig.legend(handles=handles, loc="upper right", ncols=len(handles))


def time_histories(bodies, title, path):
    fig, axes = plt.subplots(3, 2, figsize=(11, 9))
    for ax, (key, label, unit) in zip(axes.flat, PANELS):
        for body, color in zip(bodies, COLORS):
            t, values = body["t"], body[key]
            if key in ("accel", "aoa", "margin"):
                keep = t <= body.events.get("apogee", (t[-1],))[0]
                if key == "aoa":            # meaningless while nearly stationary in the air
                    keep &= body["q_dyn"] > 200.0
                t, values = t[keep], values[keep]
            if key == "accel":
                values = values / 9.80665
            ax.plot(t, values, color=color)
        ax.set_title(label)
        ax.set_xlabel("time (s)")
        ax.set_ylabel(unit)
    fig.suptitle(title, x=0.01, ha="left", color=INK)
    _legend(fig, bodies)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def trajectory(bodies, title, path):
    fig = plt.figure(figsize=(12, 6))
    ax3 = fig.add_subplot(1, 2, 1, projection="3d")
    ground = fig.add_subplot(1, 2, 2)
    for body, color in zip(bodies, COLORS):
        ax3.plot(body["x"], body["y"], body["z"], color=color)
        ground.plot(body["x"], body["y"], color=color)
        if body.landed:
            ground.plot(body["x"][-1], body["y"][-1], "o", color=color, ms=8, mec="white")
            ground.annotate(f"{body.name} lands", (body["x"][-1], body["y"][-1]),
                            textcoords="offset points", xytext=(6, 6), fontsize=8, color=MUTED)
    ground.plot(0, 0, "^", color=INK, ms=9)
    ground.annotate("pad", (0, 0), textcoords="offset points", xytext=(6, -12),
                    fontsize=8, color=MUTED)
    ax3.set_xlabel("east (m)")
    ax3.set_ylabel("north (m)")
    ax3.set_zlabel("altitude (m)")
    ax3.set_title("Trajectory")
    ground.set_title("Ground track")
    ground.set_xlabel("east (m)")
    ground.set_ylabel("north (m)")
    ground.set_aspect("equal", adjustable="datalim")
    fig.suptitle(title, x=0.01, ha="left", color=INK)
    _legend(fig, bodies)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def dispersion(results, title, path):
    fig, ax = plt.subplots(figsize=(8, 7))
    for (name, rows), color in zip(results.items(), COLORS):
        points = rows[:, 1:3]
        ax.scatter(points[:, 0], points[:, 1], s=14, color=color, alpha=0.5,
                   linewidths=0, label=name)
        if len(points) > 2:
            for probability, style in ((0.5, "-"), (0.95, "--")):
                outline = ellipse(points, probability)
                ax.plot(outline[:, 0], outline[:, 1], style, color=color)
    ax.plot(0, 0, "^", color=INK, ms=9)
    ax.annotate("pad", (0, 0), textcoords="offset points", xytext=(6, -12),
                fontsize=8, color=MUTED)
    ax.set_title(f"{title}\nLanding points; ellipses hold 50% (solid) and 95% (dashed)")
    ax.set_xlabel("east (m)")
    ax.set_ylabel("north (m)")
    ax.set_aspect("equal", adjustable="datalim")
    if len(results) > 1:
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
