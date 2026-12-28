"""The `osrm` module on a real map: python osrm_smoke.py <monaco.osrm>"""

import json
import subprocess
import sys

from mpee import Router, osrm

A, B, C = (7.41337, 43.72956), (7.41546, 43.73077), (7.41862, 43.73216)


def main(path):
    engine = osrm.OSRM(path)
    route = engine.Route(osrm.RouteParameters(coordinates=[A, B, C], steps=True))
    assert route["code"] == "Ok" and len(route["routes"][0]["legs"]) == 2
    table = engine.Table(osrm.TableParameters(coordinates=[A, B, C]))
    assert len(table["durations"]) == 3 and table["durations"][0][1] > 0
    assert engine.Nearest(osrm.NearestParameters(coordinates=[C]))["waypoints"][0]["name"]
    table = engine.Table(osrm.TableParameters(coordinates=[A, B, C]))["durations"]
    packed = engine.Matrix([A, B, C])
    assert len(packed) == 3 and all(
        abs(packed[i, j] - table[i][j]) < 0.6 and packed[i][j] == packed[i, j] for i in range(3) for j in range(3))
    assert osrm.CompressedMatrix(packed._matrix.data)[0].tolist() == packed[0].tolist()
    line = engine.Route(osrm.RouteParameters(coordinates=[A, C], geometries="geojson", overview="full"))
    trace = line["routes"][0]["geometry"]["coordinates"][::5]
    assert engine.Match(osrm.MatchParameters(coordinates=trace))["matchings"]
    assert engine.Trip(osrm.TripParameters(coordinates=[A, B, C]))["trips"]
    assert engine.Query("/route/v1/driving/7.41337,43.72956;7.41862,43.73216")["code"] == "Ok"
    try:
        engine.Route(osrm.RouteParameters(coordinates=[A]))
        raise AssertionError("one place is no route")
    except RuntimeError as e:
        assert str(e) == "Invalid Route Parameters"
    # Beyond OSRM.
    plan = engine.Optimize(
        {"vehicles": [{"id": 1, "start": A, "end": A}], "jobs": [{"id": 1, "location": B}, {"id": 2, "location": C}]},
        time_limit=0.2,
    )
    assert len(plan["routes"]) == 1 and not plan["unassigned"]
    # What is fetched is brought by the same vehicle, later.
    pair = {"amount": [1], "pickup": {"id": 1, "location": C}, "delivery": {"id": 2, "location": B}}
    heavy = {"amount": [9], "pickup": {"id": 3, "location": B}, "delivery": {"id": 4, "location": C}}
    van = {"id": 1, "start": A, "end": A, "capacity": [1]}
    problem = {"vehicles": [van], "jobs": [], "shipments": [pair, heavy]}
    plan = Router(path + ".pp", path + ".ch").solve(json.dumps(problem), time_limit_s=0.2)
    assert [(s["type"], s["job_id"]) for s in plan["routes"][0]["stops"]] == [("pickup", 1), ("delivery", 2)]
    assert plan["unassigned_shipments"] == [{"pickup_id": 3, "delivery_id": 4}]
    assert engine.Isochrone(A, contours=[60])["features"]
    help_text = subprocess.run(["mpee", "osrm-routed", "--help"], capture_output=True, text=True, check=True).stdout
    assert "--max-table-size" in help_text
    # A map joined with itself is that map.
    both = path + ".both"
    subprocess.run(["mpee", "join", "-q", both, path, path], check=True)
    assert Router.join([path, path], both, progress=False)["nodes"] > 0
    joined = osrm.OSRM(both).Table(osrm.TableParameters(coordinates=[A, B, C]))["durations"]
    assert all(abs(x - y) < 0.11 for p, q in zip(joined, table) for x, y in zip(p, q))
    print("ok")


main(sys.argv[1])
