#!/usr/bin/env python3
"""brooom against CP-SAT where feasibility is hard to come by.

Every problem is cut round a hidden plan: windows of a given width round the
time each stop is reached in it, every vehicle exactly full, and half of the
stops in need of a skill. With --shipments, half of the stops are instead
places where something is picked up and later delivered by the same vehicle,
which is never fuller than in the hidden plan. So a plan that serves everyone
exists; the question is who finds one that breaks no rule, how fast, and at
what cost.

    pip install ortools
    python3 compare.py path/to/brooom [seconds] [--shipments]
"""
import json, math, os, random, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
DEPOT = [10.75, 59.91]


def secs(a, b):
    """At least what both programs count for the way from a to b."""
    p, q = math.radians(a[1]), math.radians(b[1])
    h = math.sin((q - p) / 2) ** 2 + math.cos(p) * math.cos(q) * math.sin(math.radians(b[0] - a[0]) / 2) ** 2
    return 2 * 6371000 * math.asin(math.sqrt(h)) * 1.3 / 13.9 + 2


def with_shipments(vehicles, stops, width, seed):
    r = random.Random(f"shipments {vehicles} {stops} {width} {seed}")
    jobs, shipments, cars = [], [], []
    for v in range(vehicles):
        n = stops // vehicles
        # Two stops for each shipment, in a random order, the rest are jobs.
        order = [("job", None)] * (n - n // 4 * 2) + [("ship", k) for k in range(n // 4)] * 2
        r.shuffle(order)
        t, at, pairs, amounts = 0.0, DEPOT, {}, {}
        change, start = [], 0
        for kind, k in order:
            to = [round(r.uniform(10.5, 11), 5), round(r.uniform(59.8, 60), 5)]
            t += secs(at, to)
            before = r.random() * width
            stop = {"location": to, "service": 120, "time_windows": [[max(0, int(t - before)), int(t - before + width) + 1]]}
            t, at = t + 120, to
            if kind == "job":
                amount = r.randint(1, 9)
                jobs.append({**stop, "delivery": [amount]})
                start += amount
                change.append(-amount)
            elif k not in pairs:
                pairs[k], amounts[k] = stop, r.randint(1, 9)
                change.append(amounts[k])
            else:
                shipments.append({"amount": [amounts[k]], "pickup": pairs[k], "delivery": stop})
                change.append(-amounts[k])
        load = most = start
        for c in change:
            load += c
            most = max(most, load)
        cars.append({"id": v + 1, "start": DEPOT, "end": DEPOT, "capacity": [most]})
    r.shuffle(jobs)
    r.shuffle(shipments)
    for i, job in enumerate(jobs):
        job["id"] = i + 1
    for i, s in enumerate(shipments):
        s["pickup"]["id"], s["delivery"]["id"] = 1001 + 2 * i, 1002 + 2 * i
    return {"vehicles": cars, "jobs": jobs, "shipments": shipments}


def problem(vehicles, stops, width, seed):
    r = random.Random(f"{vehicles} {stops} {width} {seed}")
    jobs, cars = [], []
    for v in range(vehicles):
        t, at, load = 0.0, DEPOT, 0
        for _ in range(stops // vehicles):
            to = [round(r.uniform(10.5, 11), 5), round(r.uniform(59.8, 60), 5)]
            t += secs(at, to)
            before = r.random() * width
            amount = r.randint(1, 9)
            job = {"location": to, "service": 120, "delivery": [amount],
                   "time_windows": [[max(0, int(t - before)), int(t - before + width) + 1]]}
            if r.random() < 0.5:
                job["skills"] = [v % 2 + 1]
            jobs.append(job)
            t, at, load = t + 120, to, load + amount
        cars.append({"id": v + 1, "start": DEPOT, "end": DEPOT, "capacity": [load], "skills": [v % 2 + 1]})
    r.shuffle(jobs)
    for i, job in enumerate(jobs):
        job["id"] = i + 1
    return {"vehicles": cars, "jobs": jobs}


def check(file, routes):
    """No trust in either program: does the plan keep the rules? `routes` has
    the vehicle's number and the places in order, numbered as both programs do:
    the depot, the jobs, and the two ends of each shipment."""
    p = json.load(open(file))
    ends = [s[e] for s in p.get("shipments", []) for e in ("pickup", "delivery")]
    number = [DEPOT] + [j["location"] for j in p["jobs"] + ends]
    routes = [(v, [number[i] for i in places]) for v, places in routes]
    stops = {}
    for j in p["jobs"]:
        stops[tuple(j["location"])] = (j, -j["delivery"][0], None)
    for k, s in enumerate(p.get("shipments", [])):
        stops[tuple(s["pickup"]["location"])] = (s["pickup"], s["amount"][0], k)
        stops[tuple(s["delivery"]["location"])] = (s["delivery"], -s["amount"][0], k)
    cars = {v["id"]: v for v in p["vehicles"]}
    seen = [tuple(at) for _, places in routes for at in places]
    assert len(set(seen)) == len(seen) == len(stops), "everyone once"
    assert len({v for v, _ in routes}) == len(routes), "a vehicle used twice"
    for v, places in routes:
        car, at, t, aboard = cars[v], DEPOT, 0.0, set()
        load = sum(-stops[tuple(x)][1] for x in places if stops[tuple(x)][2] is None)
        assert load <= car["capacity"][0], "too full from the depot"
        for x in places:
            stop, change, ship = stops[tuple(x)]
            # `secs` is the longest it can take: allow for that.
            t = max(t + secs(at, x) - 3, stop["time_windows"][0][0])
            assert t <= stop["time_windows"][0][1], "late"
            assert set(stop.get("skills", [])) <= set(car.get("skills", [])), "skills"
            load += change
            assert load <= car["capacity"][0], "too full on the way"
            if ship is not None:
                assert (change < 0) == (ship in aboard), "delivery before pickup"
                aboard ^= {ship}
            t, at = t + stop["service"], x
        assert not aboard, "not delivered"


def brooom(program, file, limit):
    began = time.time()
    out = subprocess.run([program, "-i", file, "-l", str(limit)], capture_output=True, text=True, check=True)
    plan = json.loads(out.stdout)
    s = plan["summary"]
    broken = s["unassigned"] or s.get("time_warp") or s.get("overload") or s.get("overtime")
    took = time.time() - began
    if not broken:
        check(file, [(r["vehicle"], [x["location_index"] for x in r["steps"] if x["type"] not in ("start", "end")]) for r in plan["routes"]])
    return (None if broken else s["duration"]), took


def cpsat(file, limit, work):
    model = subprocess.run([sys.executable, f"{HERE}/export_cpsat.py", file], capture_output=True, text=True, check=True).stdout
    script = f"{work}/model.py"
    with open(script, "w") as f:
        f.write(model)
    began = time.time()
    env = dict(os.environ, CPSAT_WS_DIR=work, CPSAT_TIME_LIMIT_S=str(limit))
    out = subprocess.run([sys.executable, script], capture_output=True, text=True, env=env).stdout
    cost = [float(line.split(":")[1]) for line in out.splitlines() if line.strip().startswith("objective")]
    took = time.time() - began
    if cost:
        with open(f"{work}/solution_ws.json") as f:
            routes = json.load(f)["routes"]
        check(file, [(r["vehicle"], [s["location_index"] for s in r["steps"]]) for r in routes])
    return (cost[0] if cost else None), took


def main():
    make = with_shipments if "--shipments" in sys.argv else problem
    args = [a for a in sys.argv[1:] if a != "--shipments"]
    program, limit = args[0], float(args[1]) if len(args) > 1 else 10
    n = 4
    print("| Vehicles | Stops | Windows | brooom: solved | time | CP-SAT: solved | time | brooom's cost against CP-SAT's |")
    print("|--:|--:|--:|--:|--:|--:|--:|--:|")
    with tempfile.TemporaryDirectory() as work:
        for vehicles, stops in ((1, 10), (1, 40), (2, 20), (4, 20), (4, 40)):
            for width in (60, 1800, 7200):
                a, b = [], []
                for seed in range(n):
                    file = f"{work}/problem.json"
                    with open(file, "w") as f:
                        json.dump(make(vehicles, stops, width, seed), f)
                    a.append(brooom(program, file, limit))
                    b.append(cpsat(file, limit, work))
                both = [x[0] / y[0] - 1 for x, y in zip(a, b) if x[0] and y[0]]
                mean = lambda r: sum(t for _, t in r) / n
                solved = lambda r: f"{sum(c is not None for c, _ in r)} of {n}"
                diff = f"{sum(both) / len(both) * 100:+.1f} %" if both else "–"
                print(f"| {vehicles} | {stops} | {width // 60} min | {solved(a)} | {mean(a):.1f} s | {solved(b)} | {mean(b):.1f} s | {diff} |", flush=True)


if __name__ == "__main__":
    main()
