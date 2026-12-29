"""Command line: python -m windward <command> ..."""

import argparse
import csv
import json
import webbrowser
from dataclasses import replace
from pathlib import Path

from . import compare, forecast, montecarlo, motors, optimize, plots, replay
from .flight import CHANNELS, simulate
from .rocket import load


def fly(rocket, launch, out):
    bodies = simulate(rocket, launch)
    summary = {b.name: b.summary() for b in bodies}
    for body in bodies:
        print(f"\n{body.name}")
        for name, (t, position) in sorted(body.events.items(), key=lambda e: e[1][0]):
            print(f"  t={t:7.2f} s  alt={position[2]:8.1f} m  {name}")
        for key, value in summary[body.name].items():
            print(f"  {key:22s} {value:10.2f}")
        file_name = body.name.lower().replace("+", "_").replace(" ", "_")
        with open(out / f"{file_name}.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(CHANNELS)
            writer.writerows(zip(*(body[k] for k in CHANNELS)))
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plots.time_histories(bodies, rocket.name, out / "time_histories.png")
    plots.trajectory(bodies, rocket.name, out / "trajectory.png")


def view(rocket, launch, out, open_browser):
    path = replay.write(rocket, launch, simulate(rocket, launch), out / "replay.html")
    if open_browser:
        webbrowser.open(path.resolve().as_uri())


def disperse(rocket, launch, out, runs, seed, workers):
    results = montecarlo.run(rocket, launch, runs=runs, seed=seed, workers=workers)
    stats = {name: montecarlo.statistics(rows) for name, rows in results.items()}
    for name, values in stats.items():
        print(f"\n{name}")
        for key, value in values.items():
            print(f"  {key:22s} {value:10.1f}")
    (out / "dispersion.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    plots.dispersion(results, rocket.name, out / "dispersion.png")


def compare_flight(rocket, launch, out, log):
    body = simulate(rocket, launch)[0]
    t, z = compare.read_log(log)
    stats = compare.compare(body, t, z)
    for key, value in stats.items():
        print(f"  {key:28s} {value:10.2f}")
    (out / "comparison.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    compare.plot(body, t, z, rocket.name, out / "comparison.png")


def run_optimize(args):
    data = json.loads(args.rocket.read_text(encoding="utf-8"))
    variables = {}
    for item in args.vary:
        name, _, bounds = item.partition("=")
        low, high = (float(v) for v in bounds.split(":"))
        variables[name] = (low, high)
    design, values, apogee, margin = optimize.optimize(
        data, args.rocket.parent, variables, args.apogee, args.min_margin, args.iterations, args.seed)
    for name, value in values.items():
        print(f"  {name:32s} {value:10.4f}")
    print(f"  {'apogee [m]':32s} {apogee:10.1f}   (target {args.apogee:.0f})")
    print(f"  {'smallest static margin [cal]':32s} {margin:10.2f}   (at least {args.min_margin})")
    if margin < args.min_margin - 0.01:
        print("  No design in these ranges met the stability margin; widen the ranges.")
    # saved beside the original so that relative motor paths keep working
    path = args.rocket.with_name(f"{args.rocket.stem}_optimized.json")
    path.write_text(json.dumps(design, indent=2), encoding="utf-8")
    print(f"\nDesign written to {path}")


def get_motor(args):
    found = motors.search(args.name, args.manufacturer)
    if not found:
        raise SystemExit(f"no motor called {args.name} on ThrustCurve.org")
    if len(found) > 1:
        print(f"{'designation':22s} {'maker':12s} {'mm':>4s} {'Ns':>8s}")
        for m in found:
            print(f"{m['designation']:22s} {m['manufacturerAbbrev']:12s} "
                  f"{m['diameter']:4.0f} {m.get('totImpulseNs', 0):8.0f}")
        exact = [m for m in found if m["designation"] == args.name]
        if len(exact) != 1:
            print("\nRun again with one designation from this list to download it.")
            return
        found = exact
    path = motors.download(found[0], args.folder)
    print(f'Saved {path}\nUse it in a rocket file as "motor": {{"eng": "../{path.as_posix()}", "position": ...}}')


def main(argv=None):
    parser = argparse.ArgumentParser(prog="windward", description="6-DOF rocket flight simulator")
    commands = parser.add_subparsers(dest="command", required=True)

    def rocket_command(name, help_text):
        p = commands.add_parser(name, help=help_text)
        p.add_argument("rocket", type=Path, help="rocket JSON file")
        p.add_argument("--out", type=Path, help="output folder (default outputs/<file name>)")
        p.add_argument("--forecast", metavar="TIME",
                       help="use forecast winds for this UTC time, e.g. 2027-01-05T15:00")
        return p

    rocket_command("fly", "simulate one flight")
    p = rocket_command("view", "3D replay in the browser")
    p.add_argument("--no-open", action="store_true", help="write the replay without opening it")
    p = rocket_command("disperse", "Monte Carlo landing spread")
    p.add_argument("--runs", type=int, default=200)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--workers", type=int)
    p = rocket_command("compare", "compare with an altimeter log")
    p.add_argument("log", type=Path, help="CSV with time_s and altitude_m columns")

    p = commands.add_parser("optimize", help="tune a design for a target apogee")
    p.add_argument("rocket", type=Path)
    p.add_argument("--apogee", type=float, required=True, help="target, metres above ground")
    p.add_argument("--vary", action="append", required=True, metavar="PATH=LOW:HIGH",
                   help="e.g. stages.0.ballast.mass=0:2 (repeatable)")
    p.add_argument("--min-margin", type=float, default=1.5, help="calibres")
    p.add_argument("--iterations", type=int, default=20)
    p.add_argument("--seed", type=int, default=1)

    p = commands.add_parser("motor", help="download a motor from ThrustCurve.org")
    p.add_argument("name", help="common name such as M1670, or a full designation")
    p.add_argument("--manufacturer")
    p.add_argument("--folder", type=Path, default=Path("motors"))

    args = parser.parse_args(argv)
    if args.command == "motor":
        return get_motor(args)
    if args.command == "optimize":
        return run_optimize(args)

    rocket, launch = load(args.rocket)
    if args.forecast:
        launch = replace(launch, wind=forecast.wind(launch, args.forecast))
    out = args.out or Path("outputs") / args.rocket.stem
    out.mkdir(parents=True, exist_ok=True)
    print(rocket.name)
    if args.command == "fly":
        fly(rocket, launch, out)
    elif args.command == "view":
        view(rocket, launch, out, not args.no_open)
    elif args.command == "compare":
        compare_flight(rocket, launch, out, args.log)
    else:
        disperse(rocket, launch, out, args.runs, args.seed, args.workers)
    print(f"\nResults written to {out}")


if __name__ == "__main__":
    main()
