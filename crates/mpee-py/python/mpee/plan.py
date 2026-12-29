"""Planning without a map of your own: travel times from anywhere."""

import json
from datetime import datetime, timezone

from ._mpee import solve_with


def solve(problem, times=None, *, key=None, url=None, profile="driving",
          departure=None, all_pairs=None, time_limit=10.0):
    """Plan routes for vehicles: a VROOM problem in, a VROOM solution out.

    ``problem`` is a dict or JSON, with places as ``[lon, lat]``. ``times`` says
    where the travel times come from:

    * ``"google"``: Google's Routes API, with traffic, now or at ``departure``
      (a datetime or RFC 3339). Needs ``key``. Google charges for every pair
      asked for, and doesn't allow travel times to be kept.
    * ``"osrm"``: the OSRM server at ``url``. Vehicles with a ``profile`` of their
      own can have another: ``"http://a:5000,lorry=http://b:5000"``.
    * a function ``f(origin, destinations)`` that returns the seconds to each
      destination, or a pair of lists: seconds and metres. ``None`` where there
      is no road. Any other API goes here.
    * ``None``: the problem has its own ``matrices``.

    With more than 32 places only the pairs the solver mostly needs are asked
    for, and the rest are estimated from them; ``all_pairs=True`` asks for them
    all, as is done from ``"osrm"`` unless told otherwise. ``pairs_asked`` in the
    answer tells how many it was.
    """
    if isinstance(times, str) and times not in ("google", "osrm"):
        raise ValueError(f"times: 'google', 'osrm' or a function, not {times!r}")
    if times is not None and not isinstance(times, str) and not callable(times):
        raise TypeError("times: 'google', 'osrm' or a function")
    if times == "google" and not key:
        raise ValueError("Google needs a key")
    if times == "osrm" and not url:
        raise ValueError("url: the address of the OSRM server")
    if departure is not None and times != "google":
        raise ValueError("departure: only with Google")
    if isinstance(departure, datetime):
        # Without a zone it is the local time here.
        departure = departure.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if not isinstance(problem, (str, bytes)):
        problem = json.dumps(problem)
    elif isinstance(problem, bytes):
        problem = problem.decode()
    if all_pairs is None:
        all_pairs = times == "osrm"
    plan, asked = solve_with(problem, times, key, url, profile, departure, all_pairs, time_limit)
    plan = json.loads(plan)
    plan["pairs_asked"] = asked
    return plan
