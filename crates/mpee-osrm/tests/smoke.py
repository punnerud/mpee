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
import urllib.parse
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
        speeds = Path(tmp) / "speeds.csv"
        feed = Path(tmp) / "feed.xml"
        feed.write_text(datex(""))
        kinds = ["--vehicles", str(pbf), "--vehicle", "cart=top_speed:10", "--max-vehicles", "3"]
        live = [*kinds, "--live", "2", "--live-speeds", str(speeds), "--live-from", str(feed)]
        args = ["--algorithm", "mld", "-i", "127.0.0.1", "-p", str(port), *live, str(osrm)]
        server = subprocess.Popen([BIN / "osrm-routed", *args])
        try:
            check(f"http://127.0.0.1:{port}", speeds, feed)
        finally:
            server.kill()
            server.wait()


def datex(records):
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return f'<d:c xmlns:d="x"><d:publicationTime>{now}</d:publicationTime>{records}</d:c>'


def check(base, speeds, feed):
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
    assert len(route["legs"]) == 2 and 300 < route["distance"] < 5000
    assert route["legs"][0]["steps"][0]["maneuver"]["type"] == "depart"
    assert route["legs"][0]["steps"][-1]["maneuver"]["type"] == "arrive"
    table = ok(f"/table/v1/driving/{A};{B};{C}?annotations=duration,distance")
    # On the way it doesn't turn round in the road, which a table knows nothing of.
    legs = [table["durations"][0][1], table["durations"][1][2]]
    assert route["duration"] > sum(legs) - 0.2, (route["duration"], legs)
    free = ok(f"/route/v1/driving/{A};{B};{C}?continue_straight=false")["routes"][0]
    assert abs(free["duration"] - sum(legs)) < 0.3, (free["duration"], legs)
    assert table["durations"] == ok("/table/v1/driving", f"{A};{B};{C}".encode())["durations"]
    # Along a route, so that it can be matched whatever the map looks like today.
    way = ok(f"/route/v1/driving/{A};{C}?annotations=duration&overview=full&geometries=geojson")["routes"][0]
    line, spent = way["geometry"]["coordinates"], way["legs"][0]["annotation"]["duration"]
    fixes = [(f"{x:.6f},{y:.6f}", sum(spent[:i])) for i, (x, y) in enumerate(line)][:-1:5]
    match = ok("/match/v1/driving/" + ";".join(at for at, _ in fixes))
    assert match["matchings"] and len(match["tracepoints"]) == len(fixes)
    assert len(ok(f"/trip/v1/driving/{A};{B};{C}")["trips"][0]["legs"]) == 3
    # Waypoints are a set, but the ends must be in it.
    assert len(ok(f"/route/v1/driving/{A};{B};{C}?waypoints=0;2;1;2")["routes"][0]["legs"]) == 2
    status, _, answer = ask(f"/route/v1/driving/{A};{B};{C}?waypoints=2;0")
    assert status == 400 and json.loads(answer)["code"] == "InvalidValue"

    status, headers, answer = ask(f"/route/v1/driving/{A};{B}.flatbuffers")
    assert status == 200 and headers["Content-Type"].startswith("application/x-flatbuffers") and len(answer) > 100
    status, _, answer = ask(f"/matrix/v1/driving/{A};{B};{C}?annotations=distance")
    assert status == 200 and answer[:4] == b"MTZU"
    status, headers, _ = ask("/tile/v1/car/tile(8528,5975,14).mvt")
    assert status == 200 and headers["Content-Type"] == "application/x-protobuf"
    path = f"/route/v1/driving/{A};{C}?steps=true"
    _, headers, answer = ask(path, headers={"Accept-Encoding": "gzip"})
    assert headers["Content-Encoding"] == "gzip" and json.loads(gzip.decompress(answer))["code"] == "Ok"

    # Beyond OSRM.
    assert ok(f"/isochrone/v1/driving/{A}?contours=60,120")["features"]
    assert ok(f"/reverse/v1/driving/{C}")["street"]
    assert ok("/geocode/v1/driving/Boulevard%20Charles%20III")["results"]
    places = [[float(x) for x in p.split(",")] for p in (A, B, C)]
    problem = {
        "vehicles": [{"id": 1, "start": places[0], "end": places[0]}],
        "jobs": [{"id": i, "location": p} for i, p in enumerate(places[1:])],
    }
    plan = ok("/optimize/v1/driving?time_limit=0.2", json.dumps(problem).encode())
    assert len(plan["routes"]) == 1 and not plan["unassigned"]

    # Vehicles described in the request, each with a map of its own.
    def slow(vehicle, path=f"/table/v1/driving/{A};{B};{C}?"):
        return ok(f"{path}vehicle={urllib.parse.quote(vehicle)}")

    cart = slow("top_speed:10")["durations"]
    assert cart == slow("cart")["durations"], "the same said in two ways"
    assert all(x > 1.5 * y for p, q in zip(cart, table["durations"]) for x, y in zip(p, q) if y), (cart, table)
    assert ok(f"/table/v1/driving/{A};{B};{C}")["durations"] == table["durations"], "others are left alone"
    road = ok(f"/route/v1/driving/{A};{C}?overview=full&geometries=geojson")["routes"][0]["geometry"]["coordinates"]
    x, y = road[len(road) // 2]
    area = " ".join(f"{x + dx:.6f} {y + dy:.6f}" for dx, dy in ((-2e-4, -2e-4), (2e-4, -2e-4), (2e-4, 2e-4), (-2e-4, 2e-4)))
    around = slow(f"avoid:{area}", f"/route/v1/driving/{A};{C}?overview=full&geometries=geojson&")["routes"][0]
    assert not any(abs(p[0] - x) < 2e-4 and abs(p[1] - y) < 2e-4 for p in around["geometry"]["coordinates"])
    for vehicle, code in (("wheels:4", "InvalidValue"), ("cat", "InvalidValue")):
        status, _, answer = ask(f"/route/v1/driving/{A};{B}?vehicle={vehicle}")
        assert status == 400 and json.loads(answer)["code"] == code, answer
    # In one plan, by its own times each.
    problem["vehicles"] = [
        {"id": 1, "start": places[0], "end": places[0], "max_tasks": 1, "profile": "cart"},
        {"id": 2, "start": places[0], "end": places[0], "max_tasks": 1, "profile": "car"},
    ]
    plan = ok("/optimize/v1/driving?time_limit=0.2", json.dumps(problem).encode())
    assert len(plan["routes"]) == 2 and not plan["unassigned"], plan
    for r in plan["routes"]:
        stop = next(s["location_index"] for s in r["steps"] if s["type"] == "job")
        times = cart if r["vehicle"] == 1 else table["durations"]
        assert abs(r["duration"] - times[0][stop] - times[stop][0]) < 2, (plan, times)
    slow("top_speed:20")
    status, _, answer = ask(f"/route/v1/driving/{A};{B}?vehicle=top_speed:30")
    assert json.loads(answer)["code"] == "TooBig", answer

    # A vehicle that takes three times as long: the next hierarchy knows, though
    # there may be a way around.
    trace = ";".join(f"{at},{3 * t:.1f}" for at, t in fixes)
    assert ok(f"/live/v1/report/driving/{trace}")["edges_updated"] > 10
    before = table["durations"][0][2]
    for _ in range(100):
        if ok("/live/v1/status/driving")["applied_edges"]:
            break
        time.sleep(0.2)
    time.sleep(0.2)
    after = ok(f"/table/v1/driving/{A};{B};{C}")["durations"]
    assert after[0][2] > 1.1 * before, (after, before)

    # Speeds from elsewhere: a crawl on every road of this route, until the
    # file says otherwise.
    def seconds():
        return ok(f"/route/v1/driving/{A};{C}?annotations=nodes,duration&overview=full&geometries=geojson")["routes"][0]

    def wait_for(what):
        for _ in range(100):
            if what(seconds()["duration"]):
                return
            time.sleep(0.2)
        raise AssertionError(seconds()["duration"])

    free = seconds()
    nodes = free["legs"][0]["annotation"]["nodes"]
    speeds.write_text("".join(f"{a},{b},2\n" for a, b in zip(nodes, nodes[1:])))
    wait_for(lambda now: now > 1.1 * free["duration"])
    speeds.write_text("")
    wait_for(lambda now: now < 1.05 * free["duration"])

    # The same from a road authority: three times as long, then closed, then
    # closed until yesterday.
    def put(records):
        new = feed.with_suffix(".new")
        new.write_text(datex(records))
        new.replace(feed)

    free = seconds()
    line, annotation = free["geometry"]["coordinates"], free["legs"][0]["annotation"]
    nodes, spent = annotation["nodes"], annotation["duration"]
    middle = line[len(line) // 4 : 3 * len(line) // 4]
    where = "<d:posList>" + " ".join(f"{y} {x}" for x, y in middle) + "</d:posList>"
    took = 3 * sum(spent[len(line) // 4 : 3 * len(line) // 4 - 1])
    put(
        f'<d:measurementSite id="1">{where}</d:measurementSite><d:measurementSiteReference id="1"/>'
        f"<d:travelTime><d:duration>{took}</d:duration></d:travelTime>"
    )
    wait_for(lambda now: now > 1.05 * free["duration"])
    assert ok("/live/v1/status/driving")["feeds"]["travel_times"] == 1

    def closed(until):
        return (
            f"<d:situationRecord>{where}<d:overallStartTime>2020-01-01T00:00:00Z</d:overallStartTime>"
            f"<d:overallEndTime>{until}</d:overallEndTime><d:roadOrCarriagewayOrLaneManagementType>roadClosed"
            "</d:roadOrCarriagewayOrLaneManagementType></d:situationRecord>"
        )

    def closures(n):
        for _ in range(100):
            feeds = ok("/live/v1/status/driving")["feeds"]
            if feeds["closures"] == n and not feeds["travel_times"]:
                return
            time.sleep(0.2)
        raise AssertionError(feeds)

    put(closed("2099-01-01T00:00:00Z"))
    closures(1)
    shut = {(a, b) for a, b in zip(nodes[len(nodes) // 3 :], nodes[len(nodes) // 3 + 1 : 2 * len(nodes) // 3])}
    for _ in range(100):
        now = seconds()["legs"][0]["annotation"]["nodes"]
        if not shut & set(zip(now, now[1:])):
            break
        time.sleep(0.2)
    else:
        raise AssertionError("still drives on a closed road")
    put(closed("2020-01-02T00:00:00Z"))
    closures(0)
    wait_for(lambda now: now < 1.05 * free["duration"])
    print("ok")


main()
