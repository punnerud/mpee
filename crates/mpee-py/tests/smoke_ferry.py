"""Røyktest av Python-pakken mot den syntetiske fjorden (dijeng/tests/fixtures).

Kjør etter `maturin develop --release` (eller med et installert hjul):

    python tests/smoke_ferry.py

Bygger kartet med docs/profiles/taxi.profile i en midlertidig mappe og sjekker
route (med start_heading_deg/end_heading_deg), route_many, route_alternatives,
table, suggest, ferries, info, has_ferries og solve med sendinger. Ingen nettverk: socket.connect er stengt for alt annet enn localhost.
"""
import json
import pathlib
import shutil
import socket
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
PBF = ROOT / 'crates/dijeng/tests/fixtures/fjord.osm.pbf'
PROFILE = ROOT / 'docs/profiles/taxi.profile'
N, S = 61.060, 61.000
FERRY_A, FERRY_B, FERRY_E, FERRY_F = 9001, 9002, 9005, 9007
LOCAL = {'localhost', '127.0.0.1', '::1', ''}


def block_network():
    original = socket.socket.connect

    def connect(self, address, *args, **kwargs):
        if isinstance(address, tuple) and str(address[0]) not in LOCAL:
            raise ConnectionRefusedError(f'Nettverk er stengt i testen ({address[0]}).')
        return original(self, address, *args, **kwargs)

    socket.socket.connect = connect


block_network()
import mpee  # noqa: E402  (etter at nettverket er stengt)


class FjordSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = pathlib.Path(tempfile.mkdtemp(prefix='mpee-smoke-'))
        pbf = cls.tmp / PBF.name
        shutil.copy(PBF, pbf)
        cls.built = mpee.Router.build(str(pbf), str(PROFILE), progress=False, force=True)
        cls.r = mpee.Router(cls.built['pp_path'], cls.built['ch_path'])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_version_and_build(self):
        self.assertEqual(mpee.__version__, '0.5.1')
        # A, B, E (delt i to veier) og den umerkede bilferja F med kaibit (explicit_or_classified).
        self.assertEqual(self.built['ferries'], 6)
        self.assertTrue(pathlib.Path(self.built['ferry_path']).is_file())
        self.assertTrue(pathlib.Path(self.built['meta_path']).is_file())

    def test_route_with_ferry(self):
        d = self.r.route(N, 7.12, S, 7.08, geometry=True)
        self.assertEqual(len(d['ferry_legs']), 1)
        leg = d['ferry_legs'][0]
        self.assertEqual((leg['way_id'], leg['name'], leg['ref']), (FERRY_A, 'Nordvik–Sørvik', 'A1'))
        self.assertAlmostEqual(leg['crossing_s'], 900.0, delta=0.5)
        self.assertAlmostEqual(leg['from']['lat'], N, places=4)
        self.assertAlmostEqual(leg['to']['lat'], S, places=4)
        self.assertAlmostEqual(d['duration_s'], leg['drive_before_s'] + 900.0 + d['drive_after_s'], delta=0.5)
        self.assertAlmostEqual(d['weight_s'], d['duration_s'] + 600.0, delta=1.0)
        self.assertGreater(len(d['geometry']), 4)
        json.dumps(d)  # alt kan serialiseres

    def test_headings_without_geometry(self):
        d = self.r.route(N, 7.12, S, 7.08)
        self.assertNotIn('geometry', d)
        self.assertAlmostEqual(d['start_heading_deg'], 270.0, delta=2.0)  # vestover mot kaia
        self.assertAlmostEqual(d['end_heading_deg'], 270.0, delta=2.0)
        back = self.r.route(S, 7.08, N, 7.12)
        self.assertAlmostEqual(back['start_heading_deg'], 90.0, delta=2.0)
        same = self.r.route(N, 7.12, N, 7.12)
        self.assertIsNone(same['start_heading_deg'])
        self.assertIsNone(same['end_heading_deg'])

    def test_hinted_untagged_ferry_but_not_passenger_boat(self):
        d = self.r.route(N, 7.28, 61.030, 7.41)
        self.assertEqual([l['way_id'] for l in d['ferry_legs']], [FERRY_F])
        self.assertAlmostEqual(d['ferry_legs'][0]['crossing_s'], 480.0, delta=0.5)
        h = self.r.route(N, 7.22, 61.035, 7.225)  # Holmen har bare passasjerbåt
        self.assertEqual(h['ferry_legs'], [])
        self.assertGreater(h['destination_snapped'][0], N - 1e-4)

    def test_route_alternatives(self):
        alts = self.r.route_alternatives(N, 7.14, S, 7.14, alts=3, max_stretch=0.5)
        self.assertGreaterEqual(len(alts), 2)
        self.assertEqual([l['way_id'] for l in alts[0]['ferry_legs']], [FERRY_A])
        self.assertIn([FERRY_E], [[l['way_id'] for l in a['ferry_legs']] for a in alts[1:]])
        self.assertEqual(alts[0]['weight_s'], self.r.route(N, 7.14, S, 7.14)['weight_s'])
        self.assertIn('start_heading_deg', alts[1])
        self.assertTrue(all('geometry' in a for a in self.r.route_alternatives(N, 7.14, S, 7.14, geometry=True)))
        with self.assertRaises(ValueError):
            self.r.route_alternatives(N, 7.14, S, 7.14, max_share=2.0)

    def test_route_many(self):
        out = self.r.route_many([(N, 7.12, S, 7.08), (N, 7.28, S, 7.28), (N, 7.10, N, 7.20)])
        self.assertEqual(len(out), 3)
        self.assertEqual([[l['way_id'] for l in o['ferry_legs']] for o in out], [[FERRY_A], [FERRY_B], []])
        single = self.r.route(N, 7.28, S, 7.28)
        self.assertEqual(out[1]['duration_s'], single['duration_s'])

    def test_table(self):
        pts = [(N, 7.12), (S, 7.08), (N, 7.20)]
        old = self.r.table(pts)
        self.assertEqual(old['n'], 3)
        self.assertEqual(len(old['durations_s']), 9)
        self.assertEqual(self.r.table(points=pts)['durations_s'], old['durations_s'])
        self.assertEqual(self.r.table(pts, 300)['durations_s'], old['durations_s'])
        rect = self.r.table(pts[:1], [pts[1], pts[2]])
        self.assertEqual((rect['n_sources'], rect['n_destinations']), (1, 2))
        self.assertNotIn('n', rect)
        self.assertEqual(rect['durations_s'], [old['durations_s'][1], old['durations_s'][2]])
        # Tabellen gir vekten (med ferjeventing), som weight_s i route().
        self.assertAlmostEqual(rect['durations_s'][0], self.r.route(N, 7.12, S, 7.08)['weight_s'], delta=1.0)

    def test_suggest_ferries_info(self):
        self.assertIn('Nordvegen', self.r.suggest('nord', 5))
        self.assertNotIn('Nordvik–Sørvik', self.r.suggest('nordvik', 5))  # ferjenavn er ikke gater
        self.assertTrue(self.r.has_ferries())
        fs = {f['way_id']: f for f in self.r.ferries()}
        self.assertEqual(sorted(fs), [FERRY_A, FERRY_B, 9005, 9006, FERRY_F, 9008])
        self.assertEqual(fs[FERRY_B]['name'], 'Austferja')
        self.assertAlmostEqual(fs[FERRY_A]['crossing_s'], 900.0, delta=0.5)
        info = self.r.info()
        self.assertEqual(info['version'], '0.5.1')
        self.assertEqual(info['meta']['mpee_version'], '0.5.1')
        self.assertTrue(info['has_ferries'] and info['has_routing'] and info['has_names'])
        self.assertEqual(info['meta']['profile'], 'taxi')
        self.assertEqual(info['meta']['schema'], 1)

    def test_snap_never_into_fjord(self):
        lat, _ = self.r.snap(61.030, 7.10)
        self.assertTrue(lat <= S + 1e-4 or lat >= N - 1e-4, lat)

    def test_solve_with_shipments(self):
        problem = {
            'vehicles': [{'id': 1, 'start': [7.12, N], 'end': [7.12, N], 'capacity': [4]}],
            'jobs': [{'id': 10, 'location': [7.20, N], 'delivery': [1]}],
            'shipments': [
                {'amount': [1], 'pickup': {'id': 100, 'location': [7.15, N]},
                 'delivery': {'id': 101, 'location': [7.08, S]}},
                {'amount': [1], 'pickup': {'id': 200, 'location': [7.25, S]},
                 'delivery': {'id': 201, 'location': [7.02, N]}},
            ],
        }
        out = self.r.solve(json.dumps(problem), time_limit_s=1.0)
        self.assertEqual(out['unassigned'], [])
        self.assertEqual(out['unassigned_shipments'], [])
        stops = out['routes'][0]['stops']
        order = {s['job_id']: s['order'] for s in stops}
        self.assertEqual(sorted(order), [10, 100, 101, 200, 201])
        self.assertLess(order[100], order[101])
        self.assertLess(order[200], order[201])
        kinds = {s['job_id']: (s['type'], s.get('shipment_index')) for s in stops}
        self.assertEqual(kinds[10], ('job', None))
        self.assertEqual(kinds[100], ('pickup', 0))
        self.assertEqual(kinds[201], ('delivery', 1))
        self.assertGreater(out['total_duration_s'], 0)

    def test_plain_car_router_unchanged(self):
        tmp = pathlib.Path(tempfile.mkdtemp(prefix='mpee-smoke-car-'))
        try:
            pbf = tmp / PBF.name
            shutil.copy(PBF, pbf)
            b = mpee.Router.build(str(pbf), 'car', progress=False, force=True)
            self.assertEqual(b['ferries'], 0)
            car = mpee.Router(b['pp_path'], b['ch_path'])
            self.assertFalse(car.has_ferries())
            self.assertEqual(car.ferries(), [])
            d = car.route(N, 7.10, N, 7.20)
            self.assertEqual(d['ferry_legs'], [])
            self.assertEqual(d['duration_s'], d['weight_s'])
            self.assertEqual(d['duration_s'], d['drive_after_s'])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    sys.exit(unittest.main(verbosity=2))
