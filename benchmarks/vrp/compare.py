#!/usr/bin/env python3
"""MPEE's solver and PyVRP side by side on the same problems and time.

    pip install pyvrp==0.14.1 && cargo build --release -p brooom
    python3 benchmarks/vrp/compare.py --brooom target/release/brooom --seconds 10 r1 r2
    python3 benchmarks/vrp/compare.py --brooom target/release/brooom --seconds 60 1000x4

What to solve: families of Solomon's 100-stop problems (c1 c2 r1 r2 rc1 rc2),
or NxS for S made-up problems with N stops. PyVRP uses one thread; MPEE is run
both with one and with all the machine has. Neither program's own figures are
used: every plan is checked against the rules, and its cost added up, here.
"""
import argparse
import importlib.metadata
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "crates/brooom/benchmarks"
sys.path.insert(0, str(BENCH))
from gen_solomon_like import make_instance  # noqa: E402


def cost(problem, routes):
    """Travel time of a plan, or why it isn't one."""
    travel = problem["matrices"]["car"]["durations"]
    jobs = {j["id"]: j for j in problem["jobs"]}
    vehicle = problem["vehicles"][0]
    served = [i for r in routes for i in r]
    if sorted(served) != sorted(jobs):
        return f"serves {len(set(served))} of {len(jobs)}"
    if len(routes) > len(problem["vehicles"]):
        return "too many routes"
    total, (opens, closes) = 0, vehicle["time_window"]
    for route in routes:
        if sum(jobs[i]["delivery"][0] for i in route) > vehicle["capacity"][0]:
            return "overloaded"
        now, at = opens, vehicle["start_index"]
        for i in route:
            j = jobs[i]
            step = travel[at][j["location_index"]]
            first, last = (j.get("time_windows") or [vehicle["time_window"]])[0]
            total, now, at = total + step, max(now + step, first), j["location_index"]
            if now > last:
                return "late"
            now += j.get("service", 0)
        step = travel[at][vehicle["end_index"]]
        total += step
        if now + step > closes:
            return "late home"
    return total


def brooom(program, file, seconds, threads, flat):
    env = dict(os.environ, **({"RAYON_NUM_THREADS": str(threads)} if threads else {}))
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "out.json"
        subprocess.run([program, "-i", file, "-o", out, "-l", str(seconds), *(["-m", "4", "--decompose", "1"] if flat else ["-m", "16"])], env=env, check=True, capture_output=True)
        plan = json.loads(out.read_text())
    return [[s["job_id"] for s in r["steps"] if s["type"] == "job"] for r in plan["routes"]], time.monotonic() - start


def pyvrp(problem, seconds):
    from pyvrp import Model
    from pyvrp.stop import MaxRuntime

    travel = problem["matrices"]["car"]["durations"]
    vehicle, jobs = problem["vehicles"][0], problem["jobs"]
    early, late = vehicle["time_window"]
    m = Model()
    home = m.add_location(0, 0)
    depot = m.add_depot(home, tw_early=early, tw_late=late)
    m.add_vehicle_type(len(problem["vehicles"]), capacity=vehicle["capacity"], start_depot=depot, end_depot=depot, tw_early=early, tw_late=late)
    places = [(vehicle["start_index"], home)]
    for j in jobs:
        first, last = (j.get("time_windows") or [[early, late]])[0]
        there = m.add_location(0, 0)
        m.add_client(there, delivery=j["delivery"], service_duration=j.get("service", 0), tw_early=first, tw_late=last)
        places.append((j["location_index"], there))
    for i, a in places:
        for k, b in places:
            if a is not b:
                m.add_edge(a, b, distance=travel[i][k], duration=travel[i][k])
    start = time.monotonic()
    best = m.solve(stop=MaxRuntime(seconds), display=False).best
    # Clients are numbered in the order they were added.
    return [[jobs[v.idx]["id"] for v in r.schedule() if v.is_client()] for r in best.routes()], time.monotonic() - start


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", nargs="+")
    p.add_argument("--brooom", required=True)
    p.add_argument("--seconds", type=int, default=10)
    p.add_argument("--flat", action="store_true", help="MPEE as from Python: large problems in one piece, not in clusters")
    a = p.parse_args()

    problems = []
    for w in a.what:
        if "x" in w:
            n, seeds = map(int, w.split("x"))
            problems += [(f"{n}, no. {s}", make_instance(n, seed=s)) for s in range(1, seeds + 1)]
        else:
            files = sorted((BENCH / "instances_solomon").glob(f"{w}[0-9][0-9].json"))
            assert files, f"no problems called {w}"
            problems += [(f.stem, json.loads(f.read_text())) for f in files]

    print(f"### {' '.join(a.what)}, {a.seconds} s each{', MPEE as from Python' if a.flat else ''}\n")
    print(f"PyVRP {importlib.metadata.version('pyvrp')}, {platform.system()} {platform.machine()}, {os.cpu_count()} processors. "
          "Travel time of the plan; per cent is against PyVRP's, below 0 is better.\n")
    print("| Problem | PyVRP | MPEE, one thread | MPEE, all threads |\n|---|--:|--:|--:|", flush=True)
    gaps, times = [[], []], [[], [], []]
    for name, problem in problems:
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump(problem, f)
            f.flush()
            runs = [pyvrp(problem, a.seconds), *(brooom(a.brooom, f.name, a.seconds, t, a.flat) for t in (1, 0))]
        base, *ours = [cost(problem, routes) for routes, _ in runs]
        for t, (_, secs) in zip(times, runs):
            t.append(secs)
        cells = []
        for g, c in zip(gaps, ours):
            if isinstance(c, str) or isinstance(base, str):
                cells.append(str(c))
            else:
                g.append(100 * (c - base) / base)
                cells.append(f"{c} ({g[-1]:+.2f} %)")
        print(f"| {name} | {base} | {' | '.join(cells)} |", flush=True)
    print()
    for who, g in zip(("one thread", "all threads"), gaps):
        if g:
            better, worse = sum(x < 0 for x in g), sum(x > 0 for x in g)
            print(f"- MPEE, {who}: {statistics.mean(g):+.2f} % on average, from {min(g):+.2f} to {max(g):+.2f}; "
                  f"better in {better}, equal in {len(g) - better - worse}, worse in {worse} of {len(g)}"
                  + (f"; {len(problems) - len(g)} without a valid plan from both" if len(g) < len(problems) else ""))
    longest = [f"{max(t):.1f}" for t in times]
    print(f"- The longest run took {longest[0]} s with PyVRP, {longest[1]} s and {longest[2]} s with MPEE")
    print()


if __name__ == "__main__":
    main()
