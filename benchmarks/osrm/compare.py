#!/usr/bin/env python3
"""MPEE and OSRM side by side: the same map, the same requests, one machine.

    python3 compare.py region.osm.pbf --osrm DIR --profile DIR/car.lua --mpee DIR --work DIR

`--osrm` and `--mpee` are where each one's osrm-extract, osrm-contract and
osrm-routed are; prebuilt ones of OSRM come with `npm install
@project-osrm/osrm`, in lib/binding_napi_v8. Needs only Python. Prints Markdown.

Places are drawn at random (`--seed`) over the map and kept where OSRM finds a
road within 100 m. Requests go one at a time over one connection, the two
servers taking turns, so that whatever else the machine does hits both alike.
"""

import argparse
import http.client
import json
import math
import os
import platform
import random
import shutil
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path


def run(cmd, log):
    """Run to the end: wall seconds, processor seconds, peak MB."""
    start = time.time()
    with open(log, "w") as out:
        child = subprocess.Popen(cmd, stdout=out, stderr=out)
        _, status, use = os.wait4(child.pid, 0)
    if status:
        sys.exit(f"failed: {' '.join(map(str, cmd))}\n" + Path(log).read_text()[-2000:])
    unit = 1 if sys.platform == "darwin" else 1024
    return time.time() - start, use.ru_utime + use.ru_stime, use.ru_maxrss * unit / 1e6


def cpu_seconds(pid):
    if Path("/proc/self/stat").exists():
        f = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")
    t = subprocess.run(["ps", "-o", "time=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    total = 0.0
    for part in t.replace("-", ":").split(":"):
        total = total * 60 + float(part)
    return total


class Server:
    def __init__(self, name, bins, data, work, port):
        self.name, self.port = name, port
        self.log = open(work / f"{name}-routed.log", "w")
        cmd = [bins / "osrm-routed", "-i", "127.0.0.1", "-p", str(port), "--max-table-size", "100000", data]
        self.child = subprocess.Popen(cmd, stdout=self.log, stderr=self.log)
        for _ in range(600):
            try:
                self.http = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
                self.http.connect()
                return
            except OSError:
                if self.child.poll() is not None:
                    break
                time.sleep(0.1)
        sys.exit(f"{name} did not start, see {self.log.name}")

    def ask(self, path):
        """The answer and what it took in seconds."""
        for again in (True, False):
            start = time.perf_counter()
            try:
                self.http.request("GET", path)
                # Linux puts off acknowledging the head of an answer for 40 ms,
                # and OSRM waits for that before it sends the rest. That says
                # nothing about either program, so acknowledge at once.
                if hasattr(socket, "TCP_QUICKACK"):
                    self.http.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_QUICKACK, 1)
                body = self.http.getresponse().read()
                return json.loads(body), time.perf_counter() - start
            except (http.client.HTTPException, ConnectionError):
                if not again:
                    raise
                self.http.close()


def places(server, bbox, n, draw):
    found = []
    tries = 0
    while len(found) < n:
        tries += 1
        if tries > 200 * n + 1000:
            sys.exit("hardly any roads there: is --bbox right?")
        lon, lat = draw.uniform(bbox[0], bbox[2]), draw.uniform(bbox[1], bbox[3])
        got, _ = server.ask(f"/nearest/v1/driving/{lon:.6f},{lat:.6f}")
        if got["code"] == "Ok" and got["waypoints"][0]["distance"] < 100:
            found.append((lon, lat))
    return found


def requests(some, draw, rounds):
    """`(name, [paths])` for every kind of request."""
    at = lambda ps: ";".join(f"{x:.6f},{y:.6f}" for x, y in ps)
    pick = lambda k: draw.sample(some, k)
    def close(k):
        x, y = draw.choice(some)
        return sorted(some, key=lambda p: math.hypot((p[0] - x) * math.cos(math.radians(y)), p[1] - y))[:k]
    kinds = [
        ("`nearest`", 10, lambda: f"/nearest/v1/driving/{at(pick(1))}"),
        ("`route`, no geometry", 10, lambda: f"/route/v1/driving/{at(pick(2))}?overview=false"),
        ("`route`, default", 10, lambda: f"/route/v1/driving/{at(pick(2))}"),
        ("`route`, steps and full geometry", 10,
         lambda: f"/route/v1/driving/{at(pick(2))}?steps=true&annotations=true&overview=full"),
        ("`route`, 3 alternatives", 10, lambda: f"/route/v1/driving/{at(pick(2))}?alternatives=3"),
        ("`route`, 10 stops far apart", 5, lambda: f"/route/v1/driving/{at(pick(10))}?overview=false"),
        ("`route`, 10 stops near each other", 5, lambda: f"/route/v1/driving/{at(close(10))}?overview=false"),
        ("`trip`, 9 places", 5, lambda: f"/trip/v1/driving/{at(pick(9))}?overview=false"),
        ("`table` 10 × 10", 5, lambda: f"/table/v1/driving/{at(pick(10))}?annotations=duration,distance"),
        ("`table` 100 × 100", 2, lambda: f"/table/v1/driving/{at(pick(100))}?annotations=duration,distance"),
    ]
    return [(name, [make() for _ in range(rounds * share)]) for name, share, make in kinds]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("map", type=Path, help=".osm.pbf")
    p.add_argument("--osrm", type=Path, required=True)
    p.add_argument("--profile", type=Path, required=True, help="OSRM's car.lua")
    p.add_argument("--mpee", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True, help="where the maps are made (kept, and used again)")
    p.add_argument("--bbox", required=True, help="lon,lat,lon,lat to draw places from")
    p.add_argument("--rounds", type=int, default=30, help="how much of everything (default 30)")
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    draw = random.Random(a.seed)
    made, data = {}, {}
    for name, bins in (("osrm", a.osrm), ("mpee", a.mpee)):
        d = a.work / name
        d.mkdir(parents=True, exist_ok=True)
        data[name] = d / "map.osrm"
        done = d / "made.json"
        if not done.exists():
            shutil.copy(a.map, d / "map.osm.pbf")
            profile = a.profile if name == "osrm" else "car.lua"
            only = ["--exclude", ""] if name == "mpee" else []
            took = [run([bins / "osrm-extract", "-p", profile, d / "map.osm.pbf"], d / "extract.log"),
                    run([bins / "osrm-contract", *only, d / "map.osrm"], d / "contract.log")]
            (d / "map.osm.pbf").unlink()
            size = sum(f.stat().st_size for f in d.glob("map.osrm*")) / 1e6
            done.write_text(json.dumps([sum(t[0] for t in took), sum(t[1] for t in took), max(t[2] for t in took), size]))
        made[name] = json.loads(done.read_text())
    servers = [Server("osrm", a.osrm, data["osrm"], a.work, 5611), Server("mpee", a.mpee, data["mpee"], a.work, 5612)]
    try:
        report(a, draw, made, servers)
    finally:
        for s in servers:
            s.child.terminate()


def report(a, draw, made, servers):
    osrm, mpee = servers
    some = places(osrm, [float(x) for x in a.bbox.split(",")], 500, draw)
    print(f"Map: `{a.map.name}`, {a.map.stat().st_size / 1e6:.0f} MB. Machine: {platform.system()} "
          f"{platform.machine()}, {os.cpu_count()} processors, load {os.getloadavg()[0]:.1f}.\n")
    print("| Making the map | OSRM | MPEE |\n|---|--:|--:|")
    for i, (what, unit) in enumerate([("Time", "s"), ("Processor time", "s"), ("Most memory", "MB"), ("On disk", "MB")]):
        print(f"| {what} | {made['osrm'][i]:.0f} {unit} | {made['mpee'][i]:.0f} {unit} |")
    print("\n| Request | OSRM, ms | MPEE, ms | OSRM, CPU ms | MPEE, CPU ms |\n|---|--:|--:|--:|--:|")
    answers = {}
    for name, paths in requests(some, draw, a.rounds):
        took, cpu = ([], []), [0.0, 0.0]
        # Warm up, then in blocks by turns: processor time is counted coarsely.
        for s in servers:
            s.ask(paths[0])
        block = max(1, len(paths) // 5)
        for at in range(0, len(paths), block):
            for i in ((0, 1) if at // block % 2 == 0 else (1, 0)):
                before = cpu_seconds(servers[i].child.pid)
                for path in paths[at:at + block]:
                    got, secs = servers[i].ask(path)
                    took[i].append(secs)
                    answers.setdefault(name, ([], []))[i].append(got)
                cpu[i] += cpu_seconds(servers[i].child.pid) - before
        ms = [statistics.median(t) * 1000 for t in took]
        per = [1000 * c / len(paths) for c in cpu]
        print(f"| {name} | {ms[0]:.2f} | {ms[1]:.2f} | {per[0]:.2f} | {per[1]:.2f} |")
    pairs = list(zip(*answers["`route`, default"]))
    both = [(x["routes"][0], y["routes"][0]) for x, y in pairs if x["code"] == y["code"] == "Ok"]
    near = lambda key, within: sum(abs(x[key] - y[key]) <= within * max(x[key], 1) for x, y in both)
    print(f"\nOf {len(pairs)} routes both found {len(both)}. Durations agree within 10 % for {near('duration', .1)}, "
          f"lengths within 5 % for {near('distance', .05)}. The two estimate speeds a little differently, "
          "so the fastest way need not be the same.")


if __name__ == "__main__":
    main()
