#!/usr/bin/env python3
"""brooom against CP-SAT where feasibility is hard to come by.

Every problem is cut round a hidden plan: windows of a given width round the
time each stop is reached in it, every vehicle exactly full, and half of the
stops in need of a skill. So a plan that serves everyone exists; the question
is who finds one that breaks no rule, how fast, and at what cost.

    pip install ortools
    python3 compare.py path/to/brooom [seconds]
"""
import json, math, os, random, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
DEPOT = [10.75, 59.91]


def secs(a, b):
    """At least what both programs count for the way from a to b."""
    p, q = math.radians(a[1]), math.radians(b[1])
    h = math.sin((q - p) / 2) ** 2 + math.cos(p) * math.cos(q) * math.sin(math.radians(b[0] - a[0]) / 2) ** 2
    return 2 * 6371000 * math.asin(math.sqrt(h)) * 1.3 / 13.9 + 2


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


def brooom(program, file, limit):
    began = time.time()
    out = subprocess.run([program, "-i", file, "-l", str(limit)], capture_output=True, text=True, check=True)
    s = json.loads(out.stdout)["summary"]
    broken = s["unassigned"] or s.get("time_warp") or s.get("overload") or s.get("overtime")
    return (None if broken else s["duration"]), time.time() - began


def cpsat(file, limit, work):
    model = subprocess.run([sys.executable, f"{HERE}/export_cpsat.py", file], capture_output=True, text=True, check=True).stdout
    script = f"{work}/model.py"
    with open(script, "w") as f:
        f.write(model)
    began = time.time()
    env = dict(os.environ, CPSAT_WS_DIR=work, CPSAT_TIME_LIMIT_S=str(limit))
    out = subprocess.run([sys.executable, script], capture_output=True, text=True, env=env).stdout
    cost = [float(line.split(":")[1]) for line in out.splitlines() if line.strip().startswith("objective")]
    return (cost[0] if cost else None), time.time() - began


def main():
    program, limit = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 10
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
                        json.dump(problem(vehicles, stops, width, seed), f)
                    a.append(brooom(program, file, limit))
                    b.append(cpsat(file, limit, work))
                both = [x[0] / y[0] - 1 for x, y in zip(a, b) if x[0] and y[0]]
                mean = lambda r: sum(t for _, t in r) / n
                solved = lambda r: f"{sum(c is not None for c, _ in r)} of {n}"
                diff = f"{sum(both) / len(both) * 100:+.1f} %" if both else "–"
                print(f"| {vehicles} | {stops} | {width // 60} min | {solved(a)} | {mean(a):.1f} s | {solved(b)} | {mean(b):.1f} s | {diff} |", flush=True)


if __name__ == "__main__":
    main()
