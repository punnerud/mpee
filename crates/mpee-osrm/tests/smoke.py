"""End-to-end check of the osrm-* tools on a real map.

    python3 smoke.py <directory of the binaries> <map.osm.pbf>

The map must cover Monaco. Only needs Python itself.
"""

import gzip
import json
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

BIN, PBF = (Path(p).resolve() for p in sys.argv[1:3])
A, B, C = "7.41337,43.72956", "7.41546,43.73077", "7.41862,43.73216"


def tool(name, *args):
    subprocess.run([BIN / f"osrm-{name}", *map(str, args)], check=True, stdout=subprocess.DEVNULL)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        pbf = Path(tmp) / "map.osm.pbf"
        shutil.copy(PBF, pbf)
        osrm = Path(tmp) / "map.osrm"
        # As in OSRM's instructions, for both of its algorithms.
        tool("extract", "-p", "/opt/car.lua", pbf)
        tool("partition", osrm)
        tool("customize", osrm)
        tool("contract", osrm)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        args = ["--algorithm", "mld", "-i", "127.0.0.1", "-p", str(port), "--live", "2", str(osrm)]
        server = subprocess.Popen([BIN / "osrm-routed", *args])
        try:
            check(f"http://127.0.0.1:{port}")
        finally:
            server.kill()
            server.wait()


def check(base):
    def ask(path, body=None, headers={}):
        request = urllib.request.Request(base + path, body, headers)
        try:
            r = urllib.request.urlopen(request, timeout=30)
        except urllib.error.HTTPError as e:
            r = e
        return r.status, r.headers, r.read()

    def ok(path, body=None):
        status, _, answer = ask(path, body)
        answer = json.loads(answer)
        assert status == 200 and answer.get("code") in ("Ok", 0), (path, status, answer)
        return answer

    for _ in range(100):
        try:
            ok(f"/nearest/v1/driving/{A}")
            break
        except urllib.error.URLError:
            time.sleep(0.1)

    route = ok(f"/route/v1/driving/{A};{B};{C}?steps=true&annotations=true&geometries=geojson")["routes"][0]
    assert len(route["legs"]) == 2 and 300 < route["distance"] < 2000
    assert route["legs"][0]["steps"][0]["maneuver"]["type"] == "depart"
    assert route["legs"][0]["steps"][-1]["maneuver"]["type"] == "arrive"
    table = ok(f"/table/v1/driving/{A};{B};{C}?annotations=duration,distance")
    legs = [leg["duration"] for leg in route["legs"]]
    assert abs(table["durations"][0][1] - legs[0]) < 0.2, (table, legs)
    assert table["durations"] == ok("/table/v1/driving", f"{A};{B};{C}".encode())["durations"]
    assert len(ok(f"/match/v1/driving/{A};{B};{C}")["tracepoints"]) == 3
    assert len(ok(f"/trip/v1/driving/{A};{B};{C}")["trips"][0]["legs"]) == 3
    # Waypoints are a set, but the ends must be in it.
    assert len(ok(f"/route/v1/driving/{A};{B};{C}?waypoints=0;2;1;2")["routes"][0]["legs"]) == 2
    status, _, answer = ask(f"/route/v1/driving/{A};{B};{C}?waypoints=2;0")
    assert status == 400 and json.loads(answer)["code"] == "InvalidValue"

    status, headers, answer = ask(f"/route/v1/driving/{A};{B}.flatbuffers")
    assert status == 200 and headers["Content-Type"].startswith("application/x-flatbuffers") and len(answer) > 100
    status, headers, _ = ask("/tile/v1/car/tile(8528,5975,14).mvt")
    assert status == 200 and headers["Content-Type"] == "application/x-protobuf"
    path = f"/route/v1/driving/{A};{C}?steps=true"
    _, headers, answer = ask(path, headers={"Accept-Encoding": "gzip"})
    assert headers["Content-Encoding"] == "gzip" and json.loads(gzip.decompress(answer))["code"] == "Ok"

    # Beyond OSRM.
    assert ok(f"/isochrone/v1/driving/{A}?contours=60,120")["features"]
    assert ok(f"/reverse/v1/driving/{A}")["street"]
    assert ok("/geocode/v1/driving/Boulevard%20Charles%20III")["results"]
    places = [[float(x) for x in p.split(",")] for p in (A, B, C)]
    problem = {
        "vehicles": [{"id": 1, "start": places[0], "end": places[0]}],
        "jobs": [{"id": i, "location": p} for i, p in enumerate(places[1:])],
    }
    plan = ok("/optimize/v1/driving?time_limit=0.2", json.dumps(problem).encode())
    assert len(plan["routes"]) == 1 and not plan["unassigned"]

    # A vehicle that takes three times as long: the next hierarchy knows, though
    # there may be a way around.
    before = sum(legs)
    trace = f"{A},0;{B},{3 * legs[0]:.0f};{C},{3 * before:.0f}"
    assert ok(f"/live/v1/report/driving/{trace}")["edges_updated"] > 10
    for _ in range(100):
        if ok("/live/v1/status/driving")["applied_edges"]:
            break
        time.sleep(0.2)
    time.sleep(0.2)
    after = ok(f"/table/v1/driving/{A};{B};{C}")["durations"]
    assert after[0][1] > 1.1 * legs[0], (after, legs)
    print("ok")


main()
