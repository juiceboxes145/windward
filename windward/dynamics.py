"""Equations of motion.

Inertial frame: East, North, Up on a flat Earth; Coriolis force if a latitude is given.
Body frame: z along the rocket axis toward the nose, x and y transverse.
Attitude: unit quaternion [w, x, y, z] rotating body vectors into the inertial frame.
"""

from math import cos, hypot, radians, sin, sqrt

import numpy as np

from .atmosphere import gravity, isa


def rotation_matrix(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def launch_direction(inclination_deg, heading_deg):
    el, az = radians(inclination_deg), radians(heading_deg)
    return np.array([cos(el) * sin(az), cos(el) * cos(az), sin(el)])


def quaternion_from_axis(direction):
    """Shortest rotation taking the body z axis onto `direction`."""
    d = direction / np.linalg.norm(direction)
    if d[2] < -0.999999:
        return np.array([0.0, 1.0, 0.0, 0.0])
    q = np.array([1.0 + d[2], -d[1], d[0], 0.0])
    return q / np.linalg.norm(q)


def quaternion_rate(q, w):
    a, b, c, d = q
    p, r, s = w
    rate = 0.5 * np.array([
        -b * p - c * r - d * s,
        a * p + c * s - d * r,
        a * r - b * s + d * p,
        a * s + b * r - c * p,
    ])
    # pull the quaternion back to unit length against integration drift
    return rate + (1.0 - q @ q) * q


EARTH_RATE = 7.2921159e-5      # rad/s
SWING_DAMPING = 0.12           # damping ratio of the swing under a parachute


def coriolis(v, latitude):
    """Acceleration seen in the rotating East-North-Up frame. Zero if no latitude."""
    if latitude is None:
        return np.zeros(3)
    north, up = EARTH_RATE * cos(radians(latitude)), EARTH_RATE * sin(radians(latitude))
    return -2.0 * np.array([north * v[2] - up * v[1], up * v[0], -north * v[0]])


def rail_derivative(t, y, vehicle, launch, ignition):
    """State [distance along rail, speed]. No rotation while guided."""
    s, v = y
    direction = launch_direction(launch.inclination, launch.heading)
    h = s * direction[2]
    _, _, rho, a = isa(launch.elevation_m + h, launch.delta_t)
    tau = t - ignition
    m = vehicle.mass_properties(tau).mass
    axial_air = v - launch.wind.velocity(h) @ direction
    drag = 0.5 * rho * axial_air * abs(axial_air) * vehicle.area * vehicle.cd(abs(axial_air) / a)
    accel = (vehicle.thrust(tau) - drag) / m - gravity(launch.elevation_m + h) * direction[2]
    if s <= 0.0 and v <= 0.0 and accel < 0.0:
        return [0.0, 0.0]      # still resting on the stop
    return [v, accel]


def flight_derivative(t, y, vehicle, launch, ignition):
    """Full 6-DOF. State [position(3), velocity(3), quaternion(4), body rates(3)]."""
    r, v, q, w = y[0:3], y[3:6], y[6:10], y[10:13]
    rot = rotation_matrix(q)
    h = r[2]
    _, _, rho, sound = isa(launch.elevation_m + h, launch.delta_t)
    tau = None if ignition is None else t - ignition
    mp = vehicle.mass_properties(tau)

    air = rot.T @ (v - launch.wind.velocity(h))     # velocity relative to air, body axes
    speed = float(np.linalg.norm(air))
    mach = speed / sound
    k_fin = vehicle.compressibility(mach)
    area = vehicle.area

    fx = fy = mx = my = 0.0
    fz = vehicle.thrust(tau) - 0.5 * rho * speed * air[2] * area * vehicle.cd(mach)

    # Each surface sees its own local velocity, which gives pitch and yaw damping.
    wx, wy, wz = w
    for station, cn_alpha, is_fin in vehicle.surfaces:
        arm = mp.cg - station                       # +z is toward the nose
        ux = air[0] + wy * arm
        uy = air[1] - wx * arm
        local = sqrt(ux * ux + uy * uy + air[2] ** 2)
        gain = 0.5 * rho * local * area * cn_alpha * (k_fin if is_fin else 1.0)
        sx, sy = -gain * ux, -gain * uy
        fx += sx
        fy += sy
        mx += -arm * sy
        my += arm * sx

    mz = 0.0
    axial = abs(air[2])
    for cn_alpha, cant, r_mean, r_square in vehicle.roll_surfaces:
        gain = rho * area * cn_alpha * k_fin
        mz += gain * (axial * axial * cant * r_mean - axial * r_square * w[2])

    mx -= mp.jet_damping * wx
    my -= mp.jet_damping * wy

    accel = rot @ np.array([fx, fy, fz]) / mp.mass
    accel[2] -= gravity(launch.elevation_m + h)
    accel += coriolis(v, launch.latitude)

    it, ia = mp.inertia_t, mp.inertia_a
    wdot = np.array([(mx - (ia - it) * wy * wz) / it,
                     (my - (it - ia) * wz * wx) / it,
                     mz / ia])

    return np.concatenate([v, accel, quaternion_rate(q, w), wdot])


def descent_derivative(t, y, vehicle, launch, ignition, drag_area, line_length):
    """Under parachute. State [position(3), velocity(3), line(3), line rate(3)].

    The path is that of a point mass. The rocket also swings below the canopy as a
    damped pendulum: `line` is the unit vector from canopy to rocket. The swing does
    not feed back into the path. `drag_area(t)` returns the current Cd*S.
    """
    r, v, u, du = y[0:3], y[3:6], y[6:9], y[9:12]
    h = r[2]
    _, _, rho, _ = isa(launch.elevation_m + h, launch.delta_t)
    mass = vehicle.mass_properties(None if ignition is None else t - ignition).mass
    air = v - launch.wind.velocity(h)
    drag = -0.5 * rho * np.linalg.norm(air) * air * drag_area(t) / mass
    accel = drag + coriolis(v, launch.latitude)
    accel[2] -= gravity(launch.elevation_m + h)

    # in the canopy's frame the rocket hangs along minus the drag acceleration
    hang = -drag
    u = u / np.linalg.norm(u)
    rate = sqrt(max(float(np.linalg.norm(hang)), 1.0) / line_length)
    ddu = ((hang - (hang @ u) * u) / line_length - (du @ du) * u
           - 2.0 * SWING_DAMPING * rate * du)
    return np.concatenate([v, accel, du, ddu])


def angle_of_attack(air_body):
    return float(np.arctan2(hypot(air_body[0], air_body[1]), air_body[2]))
