"""OSRM's Python package on MPEE's engine.

Change ``import osrm`` to ``from mpee import osrm`` and the rest stays::

    from mpee import osrm

    engine = osrm.OSRM("map.osrm")
    params = osrm.RouteParameters(coordinates=[(7.41337, 43.72956), (7.41546, 43.73077)])
    engine.Route(params)["routes"][0]["duration"]

Results are plain dicts and lists (``osrm.Object`` and ``osrm.Array`` are names
for those). On top of OSRM's services an engine has ``Optimize``,
``Isochrone``, ``Geocode``, ``Reverse``, and ``Query`` for anything the HTTP
API can be asked.

Maps are made as with OSRM: ``python -m mpee.osrm extract map.osm.pbf``, then
``contract map.osrm``; ``routed map.osrm`` serves it over HTTP.
"""

import json as _json
import sys as _sys
from array import array as _array
from urllib.parse import quote as _quote

from . import _mpee

Object = dict
Array = list

__all__ = [
    "OSRM", "EngineConfig", "Bearing", "Coordinate", "RouteParameters", "NearestParameters",
    "TableParameters", "TileParameters", "TripParameters", "MatchParameters", "Array", "Object",
]


def _choice(what, valid, value):
    if not isinstance(value, str):
        raise TypeError("%s must be a string" % what)
    if value == "":
        return valid[0]
    for v in valid:
        if v.lower() == value.lower():
            return v
    raise ValueError("Invalid %s: '%s'. Valid: %s" % (what, value, ", ".join("'%s'" % v for v in valid)))


def _number(value, kind=(int, float)):
    if isinstance(value, bool) or not isinstance(value, kind):
        raise TypeError("expected a number, got %r" % (value,))
    return value


def _list(value):
    if isinstance(value, (str, bytes)):
        raise TypeError("expected a list, got %r" % (value,))
    return list(value)


class Coordinate:
    """Longitude and latitude in degrees, kept to six decimals like OSRM's."""

    __slots__ = ("_lon", "_lat")

    def __init__(self, coordinate=(0.0, 0.0)):
        if isinstance(coordinate, Coordinate):
            self._lon, self._lat = coordinate._lon, coordinate._lat
            return
        lon, lat = coordinate
        self.lon, self.lat = lon, lat

    lon = property(lambda s: s._lon / 1e6, lambda s, v: setattr(s, "_lon", round(_number(v) * 1e6)))
    lat = property(lambda s: s._lat / 1e6, lambda s, v: setattr(s, "_lat", round(_number(v) * 1e6)))

    def IsValid(self):
        return abs(self._lon) <= 180000000 and abs(self._lat) <= 90000000

    def __iter__(self):
        return iter((self.lon, self.lat))

    def __eq__(self, other):
        return isinstance(other, Coordinate) and (self._lon, self._lat) == (other._lon, other._lat)

    def __hash__(self):
        return hash((self._lon, self._lat))

    def __repr__(self):
        return "(%d,%d)" % (self._lon, self._lat)


class Bearing:
    """Direction of travel and tolerance, in degrees."""

    __slots__ = ("bearing", "range")

    def __init__(self, pair=(0, 0)):
        if isinstance(pair, Bearing):
            pair = (pair.bearing, pair.range)
        bearing, range_ = pair
        self.bearing, self.range = _number(bearing, int), _number(range_, int)

    def IsValid(self):
        return 0 <= self.bearing <= 360 and 0 <= self.range <= 180

    def __eq__(self, other):
        return isinstance(other, Bearing) and (self.bearing, self.range) == (other.bearing, other.range)

    def __hash__(self):
        return hash((self.bearing, self.range))

    def __repr__(self):
        return "Bearing((%d, %d))" % (self.bearing, self.range)


def _converted(name, convert):
    """An attribute whose values are checked when set."""
    field = "_" + name

    def put(self, value):
        setattr(self, field, convert(value))

    return property(lambda self: getattr(self, field), put)


def _each(convert):
    """A list where None stands for "nothing given for this one"."""
    return lambda values: [None if v is None else convert(v) for v in _list(values)]


def _index(v):
    if _number(v, int) < 0:
        raise TypeError("expected an index, got %r" % (v,))
    return v


_flag = bool


class _Parameters:
    _least = 1

    coordinates = _converted("coordinates", lambda v: [Coordinate(c) for c in _list(v)])
    hints = _converted("hints", _each(str))
    radiuses = _converted("radiuses", _each(_number))
    bearings = _converted("bearings", _each(Bearing))
    approaches = _converted(
        "approaches", _each(lambda v: _choice("Approach", ("unrestricted", "curb", "opposite"), v))
    )
    exclude = _converted("exclude", lambda v: [str(x) for x in _list(v)])
    snapping = _converted("snapping", lambda v: _choice("Snapping", ("default", "any"), v))
    generate_hints = _converted("generate_hints", _flag)
    skip_waypoints = _converted("skip_waypoints", _flag)

    def __init__(self, coordinates=(), hints=(), radiuses=(), bearings=(), approaches=(),
                 generate_hints=True, exclude=(), snapping=""):
        self.coordinates = coordinates
        self.hints = hints
        self.radiuses = radiuses
        self.bearings = bearings
        self.approaches = approaches
        self.generate_hints = generate_hints
        self.exclude = exclude
        self.snapping = snapping
        self.skip_waypoints = False

    def IsValid(self):
        n = len(self._coordinates)
        return (
            n >= self._least
            and all(len(v) in (0, n) for v in (self._hints, self._radiuses, self._bearings, self._approaches))
            and all(c.IsValid() for c in self._coordinates)
            and all(b is None or b.IsValid() for b in self._bearings)
            and all(r is None or r >= 0 for r in self._radiuses)
        )

    def _options(self):
        def each(values, text):
            return ";".join("" if v is None else text(v) for v in values)

        o = []
        if self._hints:
            o.append(("hints", each(self._hints, str)))
        if self._radiuses:
            o.append(("radiuses", each(self._radiuses, lambda r: "unlimited" if r == float("inf") else repr(r))))
        if self._bearings:
            o.append(("bearings", each(self._bearings, lambda b: "%d,%d" % (b.bearing, b.range))))
        if self._approaches:
            o.append(("approaches", each(self._approaches, str)))
        if self._exclude:
            o.append(("exclude", ",".join(self._exclude)))
        if self._snapping != "default":
            o.append(("snapping", self._snapping))
        if not self._generate_hints:
            o.append(("generate_hints", "false"))
        if self._skip_waypoints:
            o.append(("skip_waypoints", "true"))
        return o

    def _url(self, service):
        places = ";".join("%.6f,%.6f" % (c.lon, c.lat) for c in self._coordinates)
        options = "&".join("%s=%s" % (k, _quote(v, safe=";,=-_.")) for k, v in self._options())
        return "/%s/v1/driving/%s%s" % (service, places, "?" + options if options else "")


def _bool(v):
    return "true" if v else "false"


class NearestParameters(_Parameters):
    number_of_results = _converted("number_of_results", lambda v: _number(v, int))

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.number_of_results = 1

    def IsValid(self):
        return super().IsValid() and len(self._coordinates) == 1 and self._number_of_results >= 1

    def _options(self):
        return super()._options() + [("number", str(self._number_of_results))]


_ANNOTATIONS = ("none", "duration", "nodes", "distance", "weight", "datasources", "speed", "all")


class RouteParameters(_Parameters):
    _least = 2

    steps = _converted("steps", _flag)
    alternatives = _converted("alternatives", _flag)
    number_of_alternatives = _converted("number_of_alternatives", _index)
    annotations = _converted("annotations", lambda v: [_choice("Annotations", _ANNOTATIONS, x) for x in _list(v)])
    annotations_type = annotations
    geometries = _converted("geometries", lambda v: _choice("Geometries", ("polyline", "polyline6", "geojson"), v))
    overview = _converted("overview", lambda v: _choice("Overview", ("simplified", "full", "false"), v))
    continue_straight = _converted("continue_straight", lambda v: v if v is None else bool(v))
    waypoints = _converted("waypoints", lambda v: [_index(x) for x in _list(v)])

    def __init__(self, steps=False, number_of_alternatives=0, annotations=(), geometries="", overview="",
                 continue_straight=None, waypoints=(), *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.steps = steps
        self.number_of_alternatives = number_of_alternatives
        self.alternatives = number_of_alternatives > 0
        self.annotations = annotations
        self.geometries = geometries
        self.overview = overview
        self.continue_straight = continue_straight
        self.waypoints = waypoints

    def IsValid(self):
        return super().IsValid() and all(w < len(self._coordinates) for w in self._waypoints)

    def _options(self):
        o = super()._options()
        o += [("steps", _bool(self._steps)), ("geometries", self._geometries), ("overview", self._overview)]
        alternatives = self._number_of_alternatives or int(self._alternatives)
        if alternatives:
            o.append(("alternatives", str(alternatives)))
        wanted = [a for a in self._annotations if a != "none"]
        if wanted:
            o.append(("annotations", "true" if "all" in wanted else ",".join(wanted)))
        if self._continue_straight is not None:
            o.append(("continue_straight", _bool(self._continue_straight)))
        if self._waypoints:
            o.append(("waypoints", ";".join(map(str, self._waypoints))))
        return o


class TableParameters(_Parameters):
    _least = 2

    sources = _converted("sources", lambda v: [_index(x) for x in _list(v)])
    destinations = _converted("destinations", lambda v: [_index(x) for x in _list(v)])
    annotations = _converted(
        "annotations",
        lambda v: [_choice("Annotations", ("duration", "distance", "none", "all"), x) for x in _list(v)],
    )
    fallback_speed = _converted("fallback_speed", lambda v: v if v is None else _number(v))
    fallback_coordinate_type = _converted(
        "fallback_coordinate_type", lambda v: _choice("FallbackCoordinateType", ("input", "snapped"), v)
    )
    scale_factor = _converted("scale_factor", _number)

    def __init__(self, sources=(), destinations=(), annotations=(), fallback_speed=None,
                 fallback_coordinate_type="", scale_factor=1.0, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.sources = sources
        self.destinations = destinations
        self.annotations = annotations
        self.fallback_speed = fallback_speed
        self.fallback_coordinate_type = fallback_coordinate_type
        self.scale_factor = scale_factor

    def IsValid(self):
        n = len(self._coordinates)
        return (
            super().IsValid()
            and all(i < n for i in self._sources + self._destinations)
            and (self._fallback_speed is None or self._fallback_speed > 0)
            and self._scale_factor > 0
        )

    def _options(self):
        o = super()._options()
        for name, chosen in (("sources", self._sources), ("destinations", self._destinations)):
            if chosen:
                o.append((name, ";".join(map(str, chosen))))
        wanted = [a for a in self._annotations if a != "none"] or ["duration"]
        o.append(("annotations", "duration,distance" if "all" in wanted else ",".join(wanted)))
        if self._fallback_speed is not None:
            o.append(("fallback_speed", repr(self._fallback_speed)))
            o.append(("fallback_coordinate", self._fallback_coordinate_type))
        if self._scale_factor != 1:
            o.append(("scale_factor", repr(self._scale_factor)))
        return o


class TripParameters(RouteParameters):
    source = _converted("source", lambda v: _choice("SourceType", ("any", "first"), v))
    destination = _converted("destination", lambda v: _choice("DestinationType", ("any", "last"), v))
    roundtrip = _converted("roundtrip", _flag)

    def __init__(self, source="", destination="", roundtrip=True, steps=False, alternatives=0, *args, **kwargs):
        super().__init__(steps, alternatives, *args, **kwargs)
        self.source = source
        self.destination = destination
        self.roundtrip = roundtrip

    def _options(self):
        o = [x for x in super()._options() if x[0] not in ("alternatives", "waypoints", "continue_straight")]
        return o + [
            ("roundtrip", _bool(self._roundtrip)), ("source", self._source), ("destination", self._destination)
        ]


class MatchParameters(RouteParameters):
    timestamps = _converted("timestamps", lambda v: [_index(x) for x in _list(v)])
    gaps = _converted("gaps", lambda v: _choice("GapsType", ("split", "ignore"), v))
    tidy = _converted("tidy", _flag)

    def __init__(self, timestamps=(), gaps="", tidy=False, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.timestamps = timestamps
        self.gaps = gaps
        self.tidy = tidy

    def IsValid(self):
        return super().IsValid() and len(self._timestamps) in (0, len(self._coordinates))

    def _options(self):
        o = [x for x in super()._options() if x[0] not in ("alternatives", "continue_straight")]
        if self._timestamps:
            o.append(("timestamps", ";".join(map(str, self._timestamps))))
        return o + [("gaps", self._gaps), ("tidy", _bool(self._tidy))]


class TileParameters:
    def __init__(self, x=0, y=None, z=None):
        if y is None and z is None and not isinstance(x, int):
            coordinate = _list(x)
            if len(coordinate) != 3:
                raise RuntimeError("Parameter must be an array [x, y, z]")
            x, y, z = coordinate
        self.x, self.y, self.z = _index(x), _index(y or 0), _index(z or 0)

    def IsValid(self):
        return 12 <= self.z < 20 and self.x < 1 << self.z and self.y < 1 << self.z


class EngineConfig:
    """Everything ``OSRM`` takes by keyword."""

    _defaults = {
        "storage_config": "",
        "max_locations_trip": -1,
        "max_locations_viaroute": -1,
        "max_locations_distance_table": -1,
        "max_locations_map_matching": -1,
        "max_radius_map_matching": -1.0,
        "max_results_nearest": -1,
        "default_radius": -1.0,
        "max_alternatives": 3,
        "use_shared_memory": True,
        "memory_file": "",
        "use_mmap": True,
        "algorithm": "CH",
        "verbosity": "",
        "dataset_name": "",
        # Not OSRM's. The .osm.pbf the map was made from: lets requests describe
        # their vehicle, and makes a map for each kind the first time.
        "vehicles": "",
        "vehicle_names": {},
        "max_vehicles": 8,
    }

    def __init__(self, **kwargs):
        self.__dict__.update(self._defaults)
        for name, value in kwargs.items():
            setattr(self, name, value)

    def __setattr__(self, name, value):
        if name not in self._defaults:
            raise ValueError(name)
        kind = type(self._defaults[name])
        if name == "default_radius" and isinstance(value, str):
            if value.lower() != "unlimited":
                raise RuntimeError("default_radius must be a float value or 'unlimited'")
            value = -1.0
        if kind is float and isinstance(value, int) and not isinstance(value, bool):
            value = float(value)
        if type(value) is not kind:
            raise RuntimeError("Invalid type passed for argument: " + name)
        if name == "algorithm":
            value = _choice("Algorithm", ("CH", "MLD"), value)
        self.__dict__[name] = value


class OSRM:
    """A map to ask. ``OSRM("map.osrm")``, or by keyword (see ``EngineConfig``);
    without a path, the map ``osrm-datastore`` has loaded.

    May be shared between threads: queries run without holding the GIL.
    """

    def __init__(self, storage_config=None, **kwargs):
        wrong = "Config Parameters are Invalid"
        if isinstance(storage_config, EngineConfig):
            config = storage_config
        elif storage_config is None:
            config = EngineConfig(**kwargs)
        elif isinstance(storage_config, str):
            if not kwargs:
                wrong = "Required files are missing"
            config = EngineConfig(storage_config=storage_config, **kwargs)
        else:
            raise TypeError("storage_config must be a path")
        path = config.storage_config
        if not path:
            if not config.use_shared_memory:
                raise RuntimeError(wrong)
            path = _mpee.osrm_dataset(config.dataset_name)
        try:
            self._engine = _mpee.OsrmEngine(
                path,
                config.max_locations_viaroute,
                config.max_locations_trip,
                config.max_locations_distance_table,
                config.max_locations_map_matching,
                config.max_results_nearest,
                config.max_alternatives,
                config.max_radius_map_matching,
                config.default_radius,
                config.vehicles,
                ["%s=%s" % v for v in config.vehicle_names.items()],
                config.max_vehicles,
            )
        except FileNotFoundError as e:
            raise RuntimeError(wrong) from e

    def _ask(self, service, params, kind):
        if not isinstance(params, kind):
            raise TypeError("expected %s" % kind.__name__)
        if not params.IsValid():
            raise RuntimeError("Invalid %s Parameters" % service.capitalize())
        return self.Query(params._url(service))

    def Route(self, route_params):
        """The fastest route through places in the order given."""
        return self._ask("route", route_params, RouteParameters)

    def Table(self, table_params):
        """Durations and distances between all pairs of places."""
        return self._ask("table", table_params, TableParameters)

    def Nearest(self, nearest_params):
        """The roads closest to a place."""
        return self._ask("nearest", nearest_params, NearestParameters)

    def Match(self, match_params):
        """The most plausible way a GPS trace was driven."""
        return self._ask("match", match_params, MatchParameters)

    def Trip(self, trip_params):
        """A short round trip through places, in an order of its choice."""
        return self._ask("trip", trip_params, TripParameters)

    def Tile(self, tile_params):
        """A vector tile with the roads and their speeds, as bytes."""
        if not isinstance(tile_params, TileParameters):
            raise TypeError("expected TileParameters")
        if not tile_params.IsValid():
            raise RuntimeError("Invalid Tile Parameters")
        p = tile_params
        return self._engine.query("/tile/v1/driving/tile(%d,%d,%d).mvt" % (p.x, p.y, p.z))[1]

    # Beyond OSRM.

    def Query(self, url):
        """Answer a request as ``osrm-routed`` would: ``/route/v1/driving/…?steps=true``."""
        return self._result(*self._engine.query(url))

    def Optimize(self, problem, time_limit=10.0):
        """Plan routes for vehicles: a VROOM problem (dict or JSON text) in, its
        solution out. Takes no longer than ``time_limit`` seconds."""
        text = problem if isinstance(problem, str) else _json.dumps(problem)
        return self._result(*self._engine.optimize(text, time_limit))

    def Matrix(self, coordinates, metric="duration"):
        """All places against all, as a :class:`CompressedMatrix`: whole seconds,
        or metres with ``metric="distance"``. It never exists uncompressed."""
        if metric not in ("duration", "distance"):
            raise ValueError("metric: duration or distance")
        at = ";".join("%.6f,%.6f" % (c.lon, c.lat) for c in map(Coordinate, coordinates))
        status, body = self._engine.query("/matrix/v1/driving/%s?annotations=%s" % (at, metric))
        return CompressedMatrix(body) if status == 200 else self._result(status, body)

    def Isochrone(self, coordinate, contours=(300, 600, 900), metric="duration"):
        """GeoJSON of what can be reached within some seconds, or metres with
        ``metric="distance"``."""
        c = Coordinate(coordinate)
        limits = ",".join(map(str, contours))
        return self.Query("/isochrone/v1/driving/%.6f,%.6f?contours=%s&metric=%s" % (c.lon, c.lat, limits, metric))

    def Geocode(self, text, near=None):
        """Where an address or street is; ``near`` picks among several."""
        c = near and Coordinate(near)
        extra = "?near=%.6f,%.6f" % (c.lon, c.lat) if c else ""
        return self.Query("/geocode/v1/driving/%s%s" % (_quote(text, safe=""), extra))

    def Reverse(self, coordinate):
        """The street, and address if known, at a place."""
        c = Coordinate(coordinate)
        return self.Query("/reverse/v1/driving/%.6f,%.6f" % (c.lon, c.lat))

    @staticmethod
    def _result(status, body):
        result = _json.loads(body)
        if status != 200:
            raise RuntimeError("%s - %s" % (result["code"], result.get("message", "")))
        return result


class CompressedMatrix:
    """A square table that stays compressed, without loss, in memory and in its
    ``.mtz`` file; rows are unpacked as they are read. ``matrix[i]`` is a row
    (``array`` of 32-bit integers, also for ``numpy.frombuffer``), ``matrix[i, j]``
    one cell. ``UNREACHABLE`` where there is no way."""

    UNREACHABLE = 1000000000

    def __init__(self, data):
        self._matrix = _mpee.PackedMatrix(data)

    @classmethod
    def open(cls, path):
        with open(path, "rb") as f:
            return cls(f.read())

    def save(self, path):
        """Write the file, as for ``brooom --matrix-mtz``."""
        with open(path, "wb") as f:
            f.write(self._matrix.data)

    @property
    def nbytes(self):
        """Its size compressed."""
        return len(self._matrix.data)

    def __len__(self):
        return self._matrix.n

    def __getitem__(self, at):
        n = len(self)
        if isinstance(at, tuple):
            i, j = (k + n if k < 0 else k for k in at)
            if not (0 <= i < n and 0 <= j < n):
                raise IndexError("cell out of range")
            return self._matrix.cell(i, j)
        i = at + n if at < 0 else at
        if not 0 <= i < n:
            raise IndexError("row out of range")
        return _array("i", self._matrix.row(i))


TOOLS = ("extract", "partition", "customize", "contract", "datastore", "routed", "matrix")


def tool(name, args):
    """Run ``osrm-<name>`` with command-line arguments; returns its exit code."""
    import signal

    # The tools run outside Python, which would sit on Ctrl-C until they end.
    old = signal.signal(signal.SIGINT, signal.SIG_DFL)
    try:
        return _mpee.osrm_tool("osrm-" + name, [str(a) for a in args])
    finally:
        signal.signal(signal.SIGINT, old)


if __name__ == "__main__":
    if len(_sys.argv) < 2 or _sys.argv[1] not in TOOLS:
        print("Usage: python -m mpee.osrm <command> [args...]\nCommands: " + ", ".join(TOOLS))
        _sys.exit(1)
    _sys.exit(tool(_sys.argv[1], _sys.argv[2:]))
