"""`mpee.solve` with travel times from elsewhere; the services are stand-ins here."""

import json
import math
import subprocess
import sys
import tempfile
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer

import mpee

asked = []


def way(a, b):
    return 100 + math.dist(a, b) * 10000


class Stand(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def answer(self, what, code=200):
        body = json.dumps(what).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # OSRM
        path, query = self.path.split("?")
        at = [tuple(map(float, p.split(","))) for p in path.split("/")[-1].split(";")]
        q = dict(kv.split("=") for kv in query.split("&"))
        to = [int(i) for i in q["destinations"].split(";")] if "destinations" in q else range(len(at))
        fr = [int(i) for i in q["sources"].split(";")] if "sources" in q else range(len(at))
        rows = [[None if at[j][0] > 50 and i != j else way(at[i], at[j]) * (i != j) for j in to] for i in fr]
        self.answer({"code": "Ok", "durations": rows, "distances": rows})

    def do_POST(self):  # Google
        ask = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        asked.append(ask)
        if self.headers["X-Goog-Api-Key"] != "secret":
            return self.answer({"error": {"message": "API key not valid"}}, 403)
        at = lambda w: [w["waypoint"]["location"]["latLng"][k] for k in ("longitude", "latitude")]
        o = at(ask["origins"][0])
        self.answer([{"destinationIndex": k, "status": {}, "condition": "ROUTE_EXISTS",
                      "duration": f"{way(o, at(d)):.0f}s", "distanceMeters": 1000}
                     for k, d in enumerate(ask["destinations"])])


def problem(n):
    at = [[10 + (i * 7 % 50) / 100, 59 + (i * 13 % 50) / 100] for i in range(n)]
    return {"vehicles": [{"id": 1, "start": [10, 59], "end": [10, 59]}, {"id": 2, "start": [10, 59], "end": [10, 59]}],
            "jobs": [{"id": i + 1, "location": p} for i, p in enumerate(at[1:])]}


def fails(what, kind, *args, **kw):
    try:
        mpee.solve(*args, **kw)
    except kind as e:
        assert what in str(e), e
    else:
        raise AssertionError(f"should have failed: {what}")


def main():
    server = HTTPServer(("127.0.0.1", 0), Stand)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    few, many = problem(6), problem(50)

    calls = []

    def f(origin, destinations):
        calls.append(len(destinations))
        return [way(origin, d) for d in destinations]

    plan = mpee.solve(few, f, time_limit=0.3)
    assert not plan["unassigned"] and plan["pairs_asked"] == sum(calls) == 30
    plan = mpee.solve(json.dumps(many), lambda o, d: (f(o, d), [1000.0] * len(d)), time_limit=0.3)
    assert not plan["unassigned"] and plan["pairs_asked"] < 50 * 49, plan["pairs_asked"]
    assert mpee.solve(many, f, all_pairs=True, time_limit=0.3)["pairs_asked"] == 50 * 49

    # No road is no short cut.
    far = problem(6)
    far["jobs"].append({"id": 99, "location": [60, 59]})
    plans = [mpee.solve(far, "osrm", url=url, time_limit=0.3), mpee.solve(far, "osrm", url=url, all_pairs=False, time_limit=0.3),
             mpee.solve(far, lambda o, d: [None if p[0] > 50 else way(o, p) for p in d], time_limit=0.3)]
    for plan in plans:
        assert [u["id"] for u in plan["unassigned"]] == [99], plan["unassigned"]

    morning = datetime(2030, 1, 7, 7, tzinfo=timezone.utc)
    plan = mpee.solve(few, "google", key="secret", url=url, departure=morning, time_limit=0.3)
    assert not plan["unassigned"] and asked[0]["departureTime"] == "2030-01-07T07:00:00Z"
    fails("API key not valid", RuntimeError, few, "google", key="wrong", url=url)
    fails("needs a key", ValueError, few, "google")
    fails("2 answers", ValueError, few, lambda o, d: [1, 2])
    fails("mine", KeyError, few, lambda o, d: {}["mine"])
    fails("no matrix", RuntimeError, few)

    two = json.loads(json.dumps(few))
    two["vehicles"] = [dict(two["vehicles"][0], id=i, profile=p) for i, p in ((1, "lorry"), (2, "van"))]
    fails("different profiles", RuntimeError, two, f)
    assert not mpee.solve(two, "osrm", url=f"{url},lorry={url}", time_limit=0.3)["unassigned"]

    own = {"vehicles": [{"id": 1, "start_index": 0, "end_index": 0}], "jobs": [{"id": 1, "location_index": 1}],
           "matrices": {"car": {"durations": [[0, 5], [7, 0]]}}}
    assert mpee.solve(own, time_limit=0.2)["summary"]["duration"] == 12
    with tempfile.NamedTemporaryFile("w", suffix=".json") as file:
        json.dump(few, file)
        file.flush()
        out = subprocess.run([sys.executable, "-m", "mpee", "solve", file.name, "--times", "osrm", "--url", url, "--time", "0.3"],
                             capture_output=True, text=True, check=True).stdout
    assert not json.loads(out)["unassigned"]
    print("ok")


if __name__ == "__main__":
    main()
