"""Motor data: read RASP .eng files and download them from ThrustCurve.org."""

import base64
import json
import urllib.request
from pathlib import Path

API = "https://www.thrustcurve.org/api/v1/"


def read_eng(path):
    """Parse a RASP .eng file into thrust curve, propellant mass and size (SI units)."""
    lines = [ln.strip() for ln in Path(path).read_text(encoding="utf-8", errors="replace").splitlines()]
    lines = [ln for ln in lines if ln and not ln.startswith(";")]
    if len(lines) < 2:
        raise ValueError(f"{path}: not a .eng file")
    header = lines[0].split()
    curve = [[0.0, 0.0]]
    for line in lines[1:]:
        parts = line.split()
        if len(parts) != 2:
            break
        t, force = float(parts[0]), float(parts[1])
        if t <= 0.0:
            curve[0][1] = force
            continue
        curve.append([t, force])
        if force == 0.0:
            break                       # end of the first motor in the file
    return {"name": header[0], "diameter": float(header[1]) / 1000.0,
            "length": float(header[2]) / 1000.0, "propellant_mass": float(header[4]),
            "total_mass": float(header[5]), "thrust_curve": curve}


def _post(endpoint, body):
    request = urllib.request.Request(
        API + endpoint, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "User-Agent": "windward"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def search(name, manufacturer=None, limit=20):
    query = {"commonName": name, "maxResults": limit}
    if manufacturer:
        query["manufacturer"] = manufacturer
    return _post("search.json", query).get("results", [])


def download(motor, folder):
    """Save the RASP file for one search result. Certification data is preferred."""
    files = _post("download.json", {"motorIds": [motor["motorId"]], "format": "RASP"})
    results = files.get("results", [])
    if not results:
        raise LookupError(f"ThrustCurve has no .eng file for {motor['designation']}")
    order = {"cert": 0, "mfr": 1, "user": 2}
    best = min(results, key=lambda r: order.get(r.get("source"), 3))
    name = f"{motor['manufacturerAbbrev']}_{motor['designation']}".replace("/", "-").replace(" ", "_")
    path = Path(folder) / f"{name}.eng"
    path.parent.mkdir(parents=True, exist_ok=True)
    text = base64.b64decode(best["data"]).decode("utf-8", errors="replace")
    path.write_text(f"; Source: {motor.get('source_url', 'thrustcurve.org')}\n{text}", encoding="utf-8")
    return path
