"""Røyktest av ventesteder i Python-pakken mot det syntetiske tettstedet (dijeng/tests/fixtures/tettsted.osm).

Kjør etter `maturin develop --release` (eller med et installert hjul):

    python tests/smoke_spots.py

Bygger kartet med docs/profiles/taxi.profile i en midlertidig mappe og sjekker wait_spot, wait_spots, spots_near,
has_spots, info, build_spots, access_s/pull_in og roadside_spots (0.5.3), junction_spots (0.5.4) og at et kart uten `.spots`
fortsatt virker.
Ingen nettverk.
"""
import pathlib
import shutil
import socket
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
PBF = ROOT / 'crates/dijeng/tests/fixtures/tettsted.osm.pbf'
PROFILE = ROOT / 'docs/profiles/taxi.profile'
RING = (60.0018, 10.0056)        # øst på ringen i enden av Radarveien
MAIN = (60.00002, 10.0075)       # Hovedveien (tertiary)
TUNNEL = (60.0000, 10.0175)      # motortrafikkvei i tunnel
DEAD_END = (59.9988, 10.002)     # Blindveien, snuplass i enden
MOUTH = (60.0002, 10.005)        # Radarveien, 22 m inn fra krysset med Hovedveien


def _no_network(*args, **kwargs):
    raise ConnectionRefusedError('Nettverk er stengt i testen.')


socket.socket.connect = _no_network
import mpee  # noqa: E402


class Spots(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = pathlib.Path(tempfile.mkdtemp(prefix='mpee-spots-'))
        shutil.copy(PBF, cls.tmp / 'tettsted.osm.pbf')
        cls.built = mpee.Router.build(str(cls.tmp / 'tettsted.osm.pbf'), profile=str(PROFILE), progress=False, force=True)
        cls.r = mpee.Router(cls.built['pp_path'], cls.built['ch_path'])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_build_and_info(self):
        self.assertTrue(pathlib.Path(self.built['spots_path']).is_file())
        self.assertTrue(self.r.has_spots())
        info = self.r.info()
        self.assertEqual(info['version'], '0.5.4')
        self.assertTrue(info['has_spots'])
        self.assertGreaterEqual(info['spots'], 5)

    def test_ring_is_good_place_to_wait(self):
        w = self.r.wait_spot(*RING)
        self.assertEqual((w['highway'], w['name'], w['ring'], w['is_through_road'], w['stop_ok']),
                         ('residential', 'Radarveien', True, False, True))
        self.assertLess(w['loop_s'], 40)
        self.assertLess(w['snap_m'], 5)
        self.assertEqual(w['spot']['kind'], 'loop_road')
        self.assertTrue(w['has_spots'])

    def test_through_road_tunnel_and_turning_circle(self):
        main, tunnel, dead = self.r.wait_spots([MAIN, TUNNEL, DEAD_END], max_loop_s=60)
        self.assertEqual(main['highway'], 'tertiary')
        self.assertTrue(main['is_through_road'])
        self.assertIsNone(main['loop_s'])
        self.assertEqual(tunnel['highway'], 'trunk')
        self.assertTrue(tunnel['tunnel'])
        self.assertFalse(tunnel['stop_ok'])
        self.assertLess(dead['loop_s'], 30)
        self.assertEqual(dead['spot']['kind'], 'turning_circle')
        with self.assertRaises(ValueError):
            self.r.wait_spot(*MAIN, max_loop_s=-1)

    def test_spots_near(self):
        found = self.r.spots_near(60.0, 10.005, 300)
        kinds = {s['kind'] for s in found}
        self.assertTrue({'taxi', 'parking', 'bus_bay', 'loop_road'} <= kinds, kinds)
        self.assertEqual([s['distance_m'] for s in found], sorted(s['distance_m'] for s in found))
        taxi = self.r.spots_near(60.0, 10.005, 300, kinds=['taxi'])
        self.assertEqual([(t['name'], t['capacity'], t['osm_type'], t['access']) for t in taxi], [('Taxi Sentrum', 4, 'node', 'public')])
        with self.assertRaises(ValueError):
            self.r.spots_near(60.0, 10.005, 300, kinds=['nope'])

    def test_access_and_roadside(self):
        ring, mouth, main = self.r.wait_spots([RING, MOUTH, MAIN])
        self.assertGreater(ring['access_s'], 30)
        self.assertGreater(ring['junction_m'], 180)
        self.assertIsNone(ring['through_m'])
        self.assertEqual((ring['pull_in'], ring['pull_in_kind']), (False, None))
        self.assertLess(mouth['access_s'], 8)
        self.assertAlmostEqual(mouth['junction_m'], 22, delta=2)
        self.assertEqual((mouth['through_highway'], mouth['through_name'], mouth['pull_in_kind']), ('tertiary', 'Hovedveien', 'street_parking'))
        self.assertEqual((main['access_s'], main['junction_m'], main['through_m'], main['pull_in']), (0, 0, 0, False))
        self.assertEqual(tuple(round(x, 4) for x in main['junction']), (60.0, 10.0075))
        found = self.r.roadside_spots(60.0008, 10.005, 150)
        self.assertEqual([(x['kind'], round(x['distance_m'])) for x in found], [('side_street_mouth', 69), ('taxi', 114)])
        m = found[0]
        self.assertEqual((m['name'], m['highway'], m['pull_in_kind']), ('Radarveien', 'residential', 'street_parking'))
        self.assertLess(min(m['heading_deg'], 360 - m['heading_deg']), 1)
        self.assertEqual(round(m['junction_m']), 20)
        self.assertEqual(len(self.r.roadside_spots(60.0, 10.005, 300)), 5)
        with self.assertRaises(ValueError):
            self.r.roadside_spots(60.0, 10.005, 5000)

    def test_junction_spots(self):
        found = self.r.junction_spots(60.002, 9.998, 150)
        self.assertEqual([tuple(round(v, 4) for v in x['junction_point']) for x in found], [(60.002, 9.9985), (60.002, 9.997)])
        a = found[0]
        self.assertEqual((a['kind'], a['junction_degree'], a['arm_name'], a['streets']), ('junction', 4, 'Kryssveien', ['Kryssveien', 'Tverrveien']))
        self.assertAlmostEqual(a['arm_m'], 10, delta=0.1)
        self.assertAlmostEqual(a['heading_deg'], 90, delta=1)
        self.assertIsNone(a['road_heading_deg'])
        self.assertLess(a['access_s'], found[1]['access_s'])
        self.assertTrue(a['stop_ok'] and not a['is_through_road'])
        self.assertAlmostEqual(self.r.junction_spots(60.002, 9.998, 150, arm_m=20)[1]['arm_m'], 20, delta=0.1)
        ring = self.r.junction_spots(60.0015, 10.005, 100)
        self.assertEqual([(x['name'], x['junction_degree'], round(x['heading_deg'])) for x in ring], [('Radarveien', 3, 180)])
        self.assertNotIn('junction_point', self.r.roadside_spots(60.0008, 10.005, 150)[0])
        self.assertEqual(self.r.junction_spots(60.004, 10.005, 150), [])
        for bad in ({'radius_m': 5000}, {'arm_m': 5}, {'arm_m': 31}):
            with self.assertRaises(ValueError):
                self.r.junction_spots(60.002, 9.998, **bad)

    def test_rebuild_sidecar_and_old_map(self):
        spots = pathlib.Path(self.built['spots_path'])
        before = spots.read_bytes()
        res = mpee.Router.build_spots(str(self.tmp / 'tettsted.osm.pbf'), self.built['pp_path'], profile=str(PROFILE))
        self.assertEqual(spots.read_bytes(), before)
        self.assertEqual(res['per_kind']['taxi'], 1)
        self.assertEqual(res['edges'], res['edges_tagged'])
        spots.rename(spots.with_suffix('.bak'))
        try:
            old = mpee.Router(self.built['pp_path'], self.built['ch_path'])
            self.assertFalse(old.has_spots())
            self.assertEqual(old.spots_near(60.0, 10.005, 300), [])
            self.assertEqual(old.roadside_spots(60.0, 10.005, 300), [])
            self.assertEqual(old.junction_spots(60.002, 9.998, 150), [])
            w = old.wait_spot(*RING)
            self.assertIsNone(w['highway'])
            self.assertFalse(w['has_spots'])
            self.assertLess(w['loop_s'], 40)
        finally:
            spots.with_suffix('.bak').rename(spots)


if __name__ == '__main__':
    unittest.main()
