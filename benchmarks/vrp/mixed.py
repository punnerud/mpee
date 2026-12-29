#!/usr/bin/env python3
"""Lorries and vans in one plan, MPEE's solver and PyVRP side by side.

    pip install pyvrp==0.14.1 && cargo build --release -p brooom
    python3 benchmarks/vrp/mixed.py --brooom target/release/brooom --seconds 10 50x3 100x3

NxS is S made-up problems with N stops. A lorry holds three times as much as a
van, takes other roads that are 0 to 60 % longer, and can't get to every tenth
stop. Every other problem has time windows. Every plan is checked against each
vehicle's own table here, and its cost added up; neither program's own figures
are used. PyVRP uses one thread; MPEE is run both with one and with all.
"""
import argparse
import json
import os
import random
import statistics
import subprocess
import tempfile
from pathlib import Path

NO_WAY = 100_000_000
DAY = 28_800


def problem(n, seed):
    rnd = random.Random(1000 * n + seed)
    at = [(5000, 5000)] + [(rnd.randint(0, 10_000), rnd.randint(0, 10_000)) for _ in range(n)]
    shut = {i for i in range(1, n + 1) if rnd.random() < 0.1}
    van = [[round(((a - c) ** 2 + (b - d) ** 2) ** 0.5 / 10) for c, d in at] for a, b in at]
    lorry = [
        [0 if i == j else NO_WAY if i in shut or j in shut else round(t * rnd.uniform(1, 1.6)) for j, t in enumerate(row)]
        for i, row in enumerate(van)
    ]
    # The shortest way, also where that is by another place.
    for k in range(n + 1):
        for row in lorry:
            for j in range(n + 1):
                if row[k] + lorry[k][j] < row[j]:
                    row[j] = row[k] + lorry[k][j]
    jobs = []
    for i in range(1, n + 1):
        job = {"id": i, "location_index": i, "service": 300, "delivery": [rnd.randint(1, 9)]}
        if seed % 2 == 0:
            opens = rnd.randint(1000, DAY - 9000)
            job["time_windows"] = [[opens, opens + 7200]]
        jobs.append(job)
    # Room for a third more than there is to bring, in either kind.
    load = sum(j["delivery"][0] for j in jobs)
    kinds = [("lorry", 90, load * 2 // 3 // 90 + 1), ("van", 30, load * 2 // 3 // 30 + 1)]
    vehicles = []
    for profile, room, count in kinds:
        for _ in range(count):
            vehicles.append({"id": len(vehicles) + 1, "profile": profile, "capacity": [room], "start_index": 0,
                             "end_index": 0, "time_window": [0, DAY]})
    return {"vehicles": vehicles, "jobs": jobs, "matrices": {"van": {"durations": van}, "lorry": {"durations": lorry}}}


def cost(p, routes):
    """Travel time of a plan, given as (vehicle's id, stops), or why it isn't one."""
    jobs = {j["id"]: j for j in p["jobs"]}
    fleet = {v["id"]: v for v in p["vehicles"]}
    if sorted(i for _, r in routes for i in r) != sorted(jobs):
        return f"serves {len({i for _, r in routes for i in r})} of {len(jobs)}"
    if len({v for v, _ in routes}) < len(routes):
        return "a vehicle used twice"
    total = 0
    for v, route in routes:
        travel = p["matrices"][fleet[v]["profile"]]["durations"]
        if sum(jobs[i]["delivery"][0] for i in route) > fleet[v]["capacity"][0]:
            return "overloaded"
        now = at = 0
        for i in [*route, 0]:
            if travel[at][i] >= NO_WAY:
                return "no road"
            total += travel[at][i]
            now += travel[at][i]
            at = i
            if i:
                first, last = jobs[i].get("time_windows", [[0, DAY]])[0]
                now = max(now, first)
                if now > last:
                    return "late"
                now += 300
        if now > DAY:
            return "late home"
    return total


def brooom(program, p, seconds, threads):
    env = dict(os.environ, **({"RAYON_NUM_THREADS": str(threads)} if threads else {}))
    with tempfile.TemporaryDirectory() as tmp:
        file, out = Path(tmp) / "in.json", Path(tmp) / "out.json"
        file.write_text(json.dumps(p))
        subprocess.run([program, "-i", file, "-o", out, "-l", str(seconds), "-m", "16"], env=env, check=True, capture_output=True)
        plan = json.loads(out.read_text())
    return [(r["vehicle"], [s["job_id"] for s in r["steps"] if s["type"] == "job"]) for r in plan["routes"]]


def pyvrp(p, seconds):
    from pyvrp import Model
    from pyvrp.stop import MaxRuntime

    m = Model()
    places = [m.add_location(0, 0) for _ in range(len(p["jobs"]) + 1)]
    depot = m.add_depot(places[0], tw_early=0, tw_late=DAY)
    kinds = []
    for profile, table in p["matrices"].items():
        own = [v for v in p["vehicles"] if v["profile"] == profile]
        kind = m.add_profile()
        m.add_vehicle_type(len(own), capacity=own[0]["capacity"], start_depot=depot, end_depot=depot,
                           tw_early=0, tw_late=DAY, profile=kind)
        kinds.append([v["id"] for v in own])
        for i, a in enumerate(places):
            for j, b in enumerate(places):
                if i != j and table["durations"][i][j] < NO_WAY:
                    t = table["durations"][i][j]
                    m.add_edge(a, b, distance=t, duration=t, profile=kind)
    for j in p["jobs"]:
        first, last = j.get("time_windows", [[0, DAY]])[0]
        m.add_client(places[j["id"]], delivery=j["delivery"], service_duration=300, tw_early=first, tw_late=last)
    best = m.solve(stop=MaxRuntime(seconds), display=False).best
    return [(kinds[r.vehicle_type()].pop(), [p["jobs"][v.idx]["id"] for v in r.schedule() if v.is_client()]) for r in best.routes()]


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("what", nargs="+")
    a.add_argument("--brooom", required=True)
    a.add_argument("--seconds", type=int, default=10)
    a = a.parse_args()
    print(f"### Lorries and vans, {a.seconds} s each\n\n| Problem | PyVRP | MPEE, one thread | MPEE, all threads |\n|---|--:|--:|--:|")
    gaps = [[], []]
    for n, seeds in (map(int, w.split("x")) for w in a.what):
        for seed in range(1, seeds + 1):
            p = problem(n, seed)
            base = cost(p, pyvrp(p, a.seconds))
            cells = []
            for g, threads in zip(gaps, (1, 0)):
                c = cost(p, brooom(a.brooom, p, a.seconds, threads))
                if isinstance(c, str) or isinstance(base, str):
                    cells.append(str(c))
                else:
                    g.append(100 * (c - base) / base)
                    cells.append(f"{c} ({g[-1]:+.2f} %)")
            print(f"| {n}, no. {seed} | {base} | {' | '.join(cells)} |", flush=True)
    print()
    for who, g in zip(("one thread", "all threads"), gaps):
        if g:
            print(f"- MPEE, {who}: {statistics.mean(g):+.2f} % on average, from {min(g):+.2f} to {max(g):+.2f}, in {len(g)}")


if __name__ == "__main__":
    main()
