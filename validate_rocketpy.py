"""Fly the single-stage rocket in both this simulator and RocketPy and compare.

    python validate_rocketpy.py [rocket.json]

RocketPy has no staging here, so the file must describe one stage without transitions.
"""

import sys

from rocketpy import Environment, Flight, GenericMotor, Rocket

from windward.flight import simulate
from windward.rocket import Vehicle, load


def rocketpy_flight(rocket, launch):
    (stage,) = rocket.stages
    env = Environment(elevation=launch.elevation_m, latitude=launch.latitude or 0.0,
                      longitude=launch.longitude or 0.0)
    wind = [(launch.elevation_m + h, launch.wind.velocity(h)) for h, _, _ in launch.wind.levels]
    env.set_atmospheric_model(
        type="custom_atmosphere",
        wind_u=[(h, v[0]) for h, v in wind],
        wind_v=[(h, v[1]) for h, v in wind])

    m = stage.motor
    motor = GenericMotor(
        thrust_source=[[t, f] for t, f in zip(m.time, m.force)],
        burn_time=m.burn_time,
        chamber_radius=m.radius,
        chamber_height=m.length,
        chamber_position=stage.length - m.position,
        propellant_initial_mass=m.propellant_mass,
        nozzle_radius=m.radius,
        center_of_dry_mass_position=stage.length - m.position)

    transverse, axial = stage.dry_inertia
    body = Rocket(
        radius=stage.diameter / 2, mass=stage.dry_mass,
        inertia=(transverse, transverse, axial),
        power_off_drag=stage.cd, power_on_drag=stage.cd,
        center_of_mass_without_motor=stage.dry_cg,
        coordinate_system_orientation="nose_to_tail")
    body.add_motor(motor, position=stage.length)
    kind = {"vonKarman": "von karman"}.get(stage.nose["kind"], stage.nose["kind"])
    body.add_nose(length=stage.nose["length"], kind=kind, position=0.0)
    f = stage.fins
    body.add_trapezoidal_fins(f.count, root_chord=f.root_chord, tip_chord=f.tip_chord,
                              span=f.span, sweep_length=f.sweep, position=f.position)
    for chute in stage.parachutes:
        # RocketPy opens a canopy instantly, so use the middle of our inflation ramp
        body.add_parachute(chute.name, cd_s=chute.cd_s, trigger=chute.trigger,
                           lag=chute.delay + chute.lag / 2)
    return body, Flight(body, env, rail_length=launch.rail_length,
                        inclination=launch.inclination, heading=launch.heading)


def main(path="rockets/single_stage.json"):
    rocket, launch = load(path)
    ours = simulate(rocket, launch)[0]
    mine = ours.summary()
    body, flight = rocketpy_flight(rocket, launch)

    vehicle = Vehicle(rocket.stages)
    margin = vehicle.static_margin(0.0, vehicle.mass_properties(None).cg)
    apogee_east, apogee_north, _ = ours.events["apogee"][1]

    rows = [
        ("static margin on pad [cal]", margin, body.static_margin(0)),
        ("rail exit speed [m/s]", mine["rail_exit_speed_ms"], flight.out_of_rail_velocity),
        ("max speed [m/s]", mine["max_speed_ms"], flight.max_speed),
        ("max Mach", mine["max_mach"], flight.max_mach_number),
        ("apogee AGL [m]", mine["apogee_agl_m"], flight.apogee - launch.elevation_m),
        ("time to apogee [s]", mine["time_to_apogee_s"], flight.apogee_time),
        ("apogee east [m]", apogee_east, flight.x(flight.apogee_time)),
        ("apogee north [m]", apogee_north, flight.y(flight.apogee_time)),
        ("flight time [s]", mine["flight_time_s"], flight.t_final),
        ("landing east [m]", mine["landing_east_m"], flight.x_impact),
        ("landing north [m]", mine["landing_north_m"], flight.y_impact),
    ]
    print(f"{'quantity':30s} {'windward':>10s} {'RocketPy':>10s} {'difference':>11s}")
    for name, a, b in rows:
        percent = f"{100 * (a - b) / abs(b):+.1f} %" if abs(b) > 1e-9 else "-"
        print(f"{name:30s} {a:10.2f} {b:10.2f} {percent:>11s}")


if __name__ == "__main__":
    main(*sys.argv[1:])
