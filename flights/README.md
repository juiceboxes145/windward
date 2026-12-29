# Real flight data

Copied or converted from [RocketPy](https://github.com/RocketPy-Team/RocketPy) (MIT, see `ROCKETPY_LICENSE`):

| Flight | Log | Rocket file | Credit |
|---|---|---|---|
| Notre Dame 2020, Three Oaks, Michigan | `ndrt_2020.csv` | `rockets/ndrt_2020.json` | Notre Dame Rocketry Team, shared with RocketPy by Brooke Mumma |
| Bella Lui, Kaltbrunn, Switzerland | `bella_lui.csv` | `rockets/bella_lui.json` | EPFL Rocket Team, shared with RocketPy by Antoine Scardigli |

Rocket dimensions and masses come from RocketPy's acceptance tests. Winds are the ERA5
reanalysis (Copernicus/ECMWF) for the launch hour. The teams gave RocketPy permission to
use their logs; ask before reusing them elsewhere.

The motor files for these two flights (`motors/`) also come from RocketPy. The others
come from [ThrustCurve.org](https://www.thrustcurve.org).
