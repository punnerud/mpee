"""Røyktest av gangprofilen og snap_street (0.5.5) i Python-pakken mot det syntetiske gangnettet
(dijeng/tests/fixtures/gangnett.osm).

Kjør etter `maturin develop --release` (eller med et installert hjul):

    python tests/smoke_foot.py

Bygger kartet med profile='foot' i en midlertidig mappe og sjekker at table() gir gangavstand 1×N i meter og sekunder
(inf når et punkt ikke nås), at den private hagestien ikke er en snarvei, og at snap_street finner gata som er spurt
etter. Ingen nettverk.
"""
import math
import pathlib
import shutil
import socket
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
PBF = ROOT / 'crates/dijeng/tests/fixtures/gangnett.osm.pbf'
R30, N30 = (60.0000, 10.0030), (60.0006, 10.0030)   # Radarveien 30 og huset rett bak, i Naboveien


def _no_network(*args, **kwargs):
    raise ConnectionRefusedError('Nettverk er stengt i testen.')


socket.socket.connect = _no_network
import mpee  # noqa: E402


class Foot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = pathlib.Path(tempfile.mkdtemp(prefix='mpee-foot-'))
        shutil.copy(PBF, cls.tmp / 'gangnett.osm.pbf')
        cls.res = mpee.Router.build(str(cls.tmp / 'gangnett.osm.pbf'), profile='foot', progress=True, force=True)
        cls.r = mpee.Router(cls.res['pp_path'], cls.res['ch_path'])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_version_and_files(self):
        self.assertEqual(mpee.__version__, '0.5.5')
        self.assertTrue(self.res['pp_path'].endswith('gangnett.osm.pbf.foot.pp'))
        self.assertEqual(self.r.info()['meta']['profile'], 'foot')
        self.assertTrue(self.r.has_names())

    def test_table_one_to_many_walks_around_the_private_garden(self):
        t = self.r.table([R30], [N30, (60.0006, 10.0000), (60.0000, 10.0010)])
        self.assertEqual((t['n_sources'], t['n_destinations']), (1, 3))
        metres, seconds = t['distances_m'], t['durations_s']
        self.assertTrue(170 < metres[0] < 190, metres)              # via Trappa, ikke 67 m gjennom hagen
        self.assertTrue(105 < metres[2] < 118, metres)               # langs Radarveien
        self.assertAlmostEqual(seconds[2], metres[2] / (5 / 3.6), delta=2)   # 5 km/t
        self.assertTrue(all(math.isfinite(v) for v in metres))

    def test_distances_from_matches_the_table(self):
        targets = [N30, (60.0006, 10.0000), (60.0000, 10.0010), (70.0, 25.0)]
        local = self.r.distances_from(*R30, targets, max_m=3000)
        table = self.r.table([R30], targets)['distances_m']
        for hit, metres in zip(local[:3], table[:3]):
            self.assertAlmostEqual(hit[0], metres, delta=0.5)
            self.assertLess(hit[2], 1)                                       # målene ligger på noder
        self.assertIsNone(local[3])                                          # luftlinjen til grafen regnes med: over max_m
        short = self.r.distances_from(*R30, targets, max_m=150)
        self.assertEqual([h is not None for h in short], [False, False, True, False])
        off = self.r.distances_from(60.00005, 10.0040, [(60.0, 10.0030)])[0]     # 5,6 m fra gata + 55,6 m langs den
        self.assertAlmostEqual(off[0], 61.2, delta=1)

    def test_snap_street(self):
        mid = (60.0003, 10.0025)
        lat, lon, d = self.r.snap_street(*mid, 'naboveien')
        self.assertAlmostEqual(lat, 60.0006, places=5)
        self.assertAlmostEqual(lon, 10.0025, places=5)
        self.assertAlmostEqual(d, 33.4, delta=1)
        self.assertAlmostEqual(self.r.snap_street(*mid, ' Radarveien ', max_m=80.0)[0], 60.0, places=5)
        self.assertIsNone(self.r.snap_street(*mid, 'Vestveien'))              # 139 m unna
        self.assertIsNotNone(self.r.snap_street(*mid, 'Vestveien', max_m=200))
        self.assertIsNone(self.r.snap_street(*mid, 'Radar'))                  # ingen delstreng-treff
        self.assertIsNone(self.r.snap_street(*mid, 'Plassen'))                # area=yes er ikke i gangnettet
        lat, lon, d = self.r.snap_street(60.0003, 10.0026, 'Naboveien', node=True)   # nærmeste node på gata: 10.003
        self.assertEqual((round(lat, 5), round(lon, 5)), (60.0006, 10.003))
        self.assertAlmostEqual(d, 40.1, delta=1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
