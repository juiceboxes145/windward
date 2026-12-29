# Windward

A six-degree-of-freedom flight simulator for high-power rockets, written in Python.
It covers apogee, wind drift, parachute deployment, stage separation and Monte Carlo
landing dispersion, and is cross-checked against [RocketPy](https://github.com/RocketPy-Team/RocketPy).

## Run it

```powershell
py -m pip install -r requirements.txt
```

```powershell
py -m windward fly rockets/two_stage.json
```

```powershell
py -m windward view rockets/two_stage.json
```

```powershell
py -m windward disperse rockets/two_stage.json --runs 300
```

```powershell
py -m pytest
```

```powershell
py validate_rocketpy.py
```

`fly` writes a CSV per body, `summary.json`, `time_histories.png` and `trajectory.png`
to `outputs/<rocket>/`. `disperse` adds `dispersion.json` and `dispersion.png`.

## More tools

```powershell
# compare with a real flight
py -m windward compare rockets/ndrt_2020.json flights/ndrt_2020.csv
# fly in the forecast wind (needs latitude and longitude in the rocket file; time is UTC, up to about two weeks ahead)
py -m windward fly rockets/single_stage.json --forecast 2027-01-05T16:00
# find and download a certified motor from ThrustCurve.org
py -m windward motor M1670 --manufacturer Cesaroni
# tune a design for a target apogee while keeping it stable
py -m windward optimize rockets/single_stage.json --apogee 2800 --vary stages.0.ballast.mass=0:5 --vary stages.0.ballast.position=0.6:1.2
```

`optimize` can vary any number in the rocket file, such as `stages.0.fins.span` or
`stages.0.ignition_delay`, and saves the result as `<rocket>_optimized.json`.
`--forecast` also works with `view` and `disperse`.

## Checked against real flights

| Flight | Apogee measured | Apogee simulated | Error | Altitude error on the way up (RMS) |
|---|---|---|---|---|
| Notre Dame 2020 | 1320 m | 1326 m | +0.4 % | 50 m |
| EPFL Bella Lui | 459 m | 446 m | -2.7 % | 11 m |

Both use the published drag coefficients and reanalysis winds; nothing was tuned to fit.
These are two low, subsonic flights, so they say nothing about transonic or high-altitude accuracy.
Sources and credits are in [flights/README.md](flights/README.md).

## 3D replay

`view` flies the rocket, writes `replay.html` to the same folder and opens it in your
browser. The file is self-contained: it needs no internet connection or server.

- Drag to orbit, scroll to zoom, and click the altitude chart or a milestone to jump.
- The chart's time axis stretches the early seconds so the ascent has room; its ticks show real times.
- The mountains and dawn sky are scenery; the simulated ground is flat.
- Space plays and pauses; the arrow keys step 0.5 s, or 5 s with Shift.
- Cameras: chase, the whole flight, or a tracking lens at the pad.
- Auto speed plays the action in real time and hurries through parachute descents.

Motion comes from the simulation, including a simple pendulum swing under the parachute.
The flame, smoke and canopy shape are illustration only, and distant rockets are drawn enlarged (the view says so).

## What is modelled

| Area | Model |
|---|---|
| Rigid body | 3D position and velocity, quaternion attitude, body rates |
| Mass | Propellant burns in proportion to impulse; mass, CG and inertia update; jet damping |
| Aerodynamics | Barrowman normal force applied per nose and fin set, at each one's local velocity, so pitch damping and weathercocking emerge; drag from a Mach table |
| Environment | 1976 standard atmosphere, altitude-dependent gravity, layered wind |
| Roll | Canted fins drive roll; fin damping opposes it |
| Body shape | Transitions and boat-tails (Barrowman) |
| Earth rotation | Coriolis force, when `launch.latitude` is set |
| Under parachute | Point-mass path plus a damped pendulum swing |
| Sequence | Launch rail, burn, separation, delayed upper-stage ignition, apogee, drogue, main, landing |
| Uncertainty | Wind, rail angle, thrust, drag, mass and parachute size, sampled per run |

## Simplifications

- Flat Earth.
- The swing under a parachute does not change the flight path.
- Separation adds no push-off impulse, and there is no aerodynamic interaction between stages.
- Fins are identical around the body.
- Transonic and supersonic aerodynamics are rough. Barrowman is a subsonic method.
- The drag estimate (`"cd": "estimate"`) reads low, by up to half on the Notre Dame rocket. Use measured or
  published drag tables when you have them. The example rockets' tables are illustrative;
  their motors are real certified data.

Use it to learn and compare designs, not as a range safety analysis.

## Cross-check against RocketPy

Single-stage example, same inputs in both (RocketPy 1.14.0):

| Quantity | windward | RocketPy | Difference |
|---|---|---|---|
| Static margin on pad (cal) | 3.69 | 3.69 | 0.0 % |
| Rail exit speed (m/s) | 30.56 | 30.56 | 0.0 % |
| Max speed (m/s) | 284.8 | 285.7 | -0.3 % |
| Apogee above ground (m) | 3118 | 3168 | -1.6 % |
| Time to apogee (s) | 24.88 | 25.08 | -0.8 % |
| Landing east (m) | 1306 | 1327 | -1.6 % |
| Landing north (m) | -334 | -346 | +3.7 % (13 m) |

This checks the two codes against each other, not against a real flight. RocketPy is run
single-stage, so staging is only covered by this project's own tests.

## Define your own rocket

Copy a file in `rockets/`. Units are SI. Stages are listed top to bottom, and every
`position` or `dry_cg` is a distance aft from the top of that stage.

- `dry_mass`, `dry_cg`, `dry_inertia` (`[transverse, axial]`) include the empty motor case.
- `motor.thrust_curve` is `[[seconds, newtons], ...]` starting at time 0.
- `parachutes[].trigger` is `"apogee"` or an altitude above ground in metres.
- A motor can be `{"eng": "../motors/<file>.eng", "position": ...}` instead of a typed thrust curve.
- Optional: `fins.cant` (degrees), `transitions` (`position`, `length`, `fore_diameter`, `aft_diameter`),
  `ballast` (`mass`, `position`), `parachutes[].line_length`, and `launch.latitude` / `longitude`.
- `cd` can be `"estimate"` to work drag out from the shape.
- `stack_cd` is the drag table while stages are joined; each stage's `cd` applies when it flies alone.
- `wind` rows are `[altitude above ground, speed, direction the wind comes from]`.

## Layout

```
windward/atmosphere.py   atmosphere, gravity, wind
windward/rocket.py       motors, stages, mass properties, aerodynamic surfaces
windward/dynamics.py     equations of motion
windward/flight.py       event sequencing and staging
windward/montecarlo.py   dispersion runs
windward/plots.py        figures
windward/replay.py       3D replay data; replay.html is its page
tests/                 checks against analytic results and conservation laws
```
