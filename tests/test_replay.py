"""Checks that the 3D replay shows what the simulation computed."""

import json
import re
from pathlib import Path

import numpy as np
import pytest

from windward import replay
from windward.flight import simulate
from windward.rocket import load

ROCKETS = Path(__file__).resolve().parents[1] / "rockets"


@pytest.fixture(scope="module", params=["single_stage", "two_stage"])
def flight(request):
    rocket, launch = load(ROCKETS / f"{request.param}.json")
    return rocket, launch, simulate(rocket, launch)


def test_thinned_track_stays_on_the_simulated_path(flight):
    data = replay.payload(*flight)
    for body, shown in zip(flight[2], data["bodies"]):
        s = shown["samples"]
        assert np.all(np.diff(s["t"]) >= 0)
        apart = body["t"] > body.events.get("separation", (-1.0,))[0] + 0.1
        for axis in "xyz":
            drawn = np.interp(body["t"][apart], s["t"], s[axis])
            assert np.abs(drawn - body[axis][apart]).max() < 0.5


def test_nose_vector_is_unit_length_throughout(flight):
    for body in flight[2]:
        length = np.sqrt(body["nx"] ** 2 + body["ny"] ** 2 + body["nz"] ** 2)
        assert length == pytest.approx(1.0)


def test_two_stage_milestones_are_in_order():
    rocket, launch = load(ROCKETS / "two_stage.json")
    events = replay.payload(rocket, launch, simulate(rocket, launch))["events"]
    labels = [e["label"] for e in events if e["body"] == 0]
    assert labels == ["Liftoff", "Off the rail", "Booster burnout", "Booster separates",
                      "Sustainer ignition", "Sustainer burnout", "Sustainer apogee",
                      "Drogue opens", "Main opens", "Sustainer lands"]


def test_page_is_self_contained(flight, tmp_path):
    page = replay.write(*flight, tmp_path / "replay.html").read_text(encoding="utf-8")
    assert "__FLIGHT__" not in page and "__TITLE__" not in page
    assert not re.search(r'(src|href)\s*=|https?://', page)
    embedded = re.search(r'id="flight">(.*?)</script>', page, re.S).group(1)
    assert json.loads(embedded)["name"] == flight[0].name
