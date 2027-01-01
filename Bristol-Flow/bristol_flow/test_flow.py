import unittest
from dataclasses import replace
from pathlib import Path
import hashlib
import json
import csv
import numpy as np

from medium import Medium, Config
from run import accuracy, classification, stream_seed
from preflow import lock, partition
from tasks import xor, moons


class TestLocalFlow(unittest.TestCase):
    def setUp(self):
        self.cfg = Config(boards=7, depth=4, capacity=200)
        self.x, self.y, self.q, _ = xor(35)

    def model(self, **kw):
        return Medium(2, 2, 454, replace(self.cfg, **kw))

    def train(self, m, tags=True):
        m.expose(self.x, self.y if tags else None, np.random.default_rng(9))
        return m

    def test_tags_cannot_change_internal_routes(self):
        a, b, c = self.train(self.model()), self.model(), self.train(self.model(), False)
        b.expose(self.x, 1-self.y, np.random.default_rng(9))
        for k in ('u','last','center'):
            np.testing.assert_array_equal(getattr(a,k), getattr(b,k))
            np.testing.assert_array_equal(getattr(a,k), getattr(c,k))
        np.testing.assert_allclose(a.tags, b.tags[..., ::-1])
        self.assertFalse(c.tags.any())
        self.assertFalse(np.allclose(a.u, a.initial))

    def test_probe_pure_and_repeatable(self):
        m = self.train(self.model())
        before = {k:v.copy() for k,v in vars(m).items() if isinstance(v,np.ndarray)}
        t = m.time
        p, loc = m.probe(self.q, 992, paths=True)
        self.assertEqual(m.time, t)
        for k,v in before.items():
            np.testing.assert_array_equal(v, getattr(m,k))
        self.assertEqual(loc.shape, (len(self.q), self.cfg.boards, 2))
        self.assertTrue(((loc>=0) & (loc<m.nleaf)).all())
        np.testing.assert_allclose(p.sum(axis=1), 1.)
        np.testing.assert_array_equal(p, m.probe(self.q, 992))
        self.assertFalse(np.array_equal(loc, m.probe(self.q, 993, paths=True)[1]))

    def test_locality_and_resource(self):
        m = self.model()
        m.expose(self.x[:1], self.y[:1], np.random.default_rng(101))
        hit = m.last > 0
        self.assertTrue(np.all(hit.sum(axis=1) <= 2*m.cfg.depth - 1))
        self.assertTrue(np.all(hit.sum(axis=1) >= m.cfg.depth))
        np.testing.assert_array_equal(m.u[~hit], m.initial[~hit])
        np.testing.assert_array_equal(m.center[~hit], 0)
        np.testing.assert_allclose(m.tags.sum(axis=(1,2)), 1.)
        m = self.train(self.model(capacity=2.))
        self.assertTrue(np.all(m.tags.sum(axis=2) <= 2.+1.e-12))
        np.testing.assert_allclose(np.linalg.norm(m.u, axis=2), 1.)

    def test_no_noise_no_repulsion_identical_travellers(self):
        m = self.train(self.model(noise=0., crowd=0.))
        _, loc = m.probe(self.q, 144, paths=True)
        np.testing.assert_array_equal(loc[:,:,0], loc[:,:,1])
        np.testing.assert_allclose(m.tags.sum(axis=(1,2)), len(self.x))

    def test_static_reset_and_erase(self):
        f = self.train(self.model(plastic=False))
        m = self.train(self.model())
        self.assertFalse(f.center.any())
        tags = m.tags.copy()
        m.reset_interior()
        np.testing.assert_array_equal(m.tags, tags)
        np.testing.assert_array_equal(m.probe(self.q, paths=True)[1], f.probe(self.q, paths=True)[1])
        m.clear_tags()
        np.testing.assert_allclose(m.probe(self.q), .5)
        np.testing.assert_allclose(self.train(self.model(bind=False)).probe(self.q), .5)

    def test_lock_keeps_paths_and_prevents_drift(self):
        m = self.train(self.model(recovery=.03, initial_bias=.2), False)
        _, loc = m.probe(self.q, 113, paths=True)
        lock(m)
        saved = m.u.copy(), m.center.copy()
        self.train(m)
        np.testing.assert_array_equal(loc, m.probe(self.q, 113, paths=True)[1])
        np.testing.assert_array_equal(saved[0], m.u)
        np.testing.assert_array_equal(saved[1], m.center)
        self.assertTrue(m.tags.any())

    def test_chunking_does_not_change_stream(self):
        a, b = self.train(self.model()), self.model()
        rng = np.random.default_rng(9)
        for seg in [slice(None,21), slice(21,None)]:
            b.expose(self.x[seg], self.y[seg], rng)
        np.testing.assert_array_equal(a.tags, b.tags)
        np.testing.assert_array_equal(a.u, b.u)

    def test_anchor_isolation(self):
        X, y, test, _ = moons(stream_seed(101,'moons',0))
        mask = partition(y, 2, 10)
        np.testing.assert_array_equal(np.bincount(y[mask]), [10,10])
        self.assertTrue(set(map(tuple,X[mask])).isdisjoint(map(tuple,X[~mask])))
        self.assertTrue(set(map(tuple,X)).isdisjoint(map(tuple,test)))

    def test_bad_data(self):
        for x, tags in [([[np.nan, 2.]], [0]), ([[0.,1.]],[-1]), ([[1.,1.]],[2]),
                        ([[0.,1.]], [1.5]), ([[0.,1.,2.]], [1])]:
            with self.assertRaises(ValueError):
                self.model().expose(x, tags, np.random.default_rng(1))
        with self.assertRaises(ValueError):
            Config(prior=0.)

    def test_tie_rule(self):
        self.assertAlmostEqual(accuracy(np.ones((11,3)), np.zeros(11,int)),1/3)

    def test_reproduce_one_seed(self):
        rows = classification("xor", 101)
        index = {v['model']:v for v in rows}
        self.assertEqual(index['flow']['xor_clean'],1.)
        self.assertEqual(index['fixed']['xor_clean'],1.)
        self.assertEqual(index['unbound']['acc'],.5)
        self.assertAlmostEqual(index['flow']['path_bits'],index['shuffled']['path_bits'])
        path = Path(__file__).parent/'results'/'class_raw.csv'
        if path.is_file():
            with path.open(encoding='utf-8') as f:
                for row in csv.DictReader(f):
                    if row['seed']=='101' and row['task']=='xor':
                        self.assertAlmostEqual(index[row['model']]['acc'],float(row['acc']))


class TestsOfIncludedResults(unittest.TestCase):
    def test_manifests_and_raw_rows(self):
        base = Path(__file__).parent
        if not (base/'results'/'manifest.json').exists():
            self.skipTest("packaged runs absent")
        for subdir, counts in [('',{'class':60,'stream':20,'chain':3}),('pre',{'pre':18}),
                               ('replication',{'rep':30})]:
            root = base/'results'/subdir
            info = json.loads((root/'manifest.json').read_text(encoding='utf-8'))
            for fn, digest in info['source_sha256'].items():
                # Normalise CRLF for Git clients configured with autocrlf.
                self.assertEqual(hashlib.sha256((base/fn).read_bytes().replace(b'\r\n',b'\n')).hexdigest(), digest)
            for prefix,n in counts.items():
                with (root/(prefix+'_raw.csv')).open(encoding='utf-8') as f:
                    data = list(csv.DictReader(f))
                keys = {(r.get('task'),r['seed'],r['model'],r.get('stage'),r.get('mode')) for r in data}
                self.assertEqual(len(keys),len(data))
                self.assertEqual(len(data),len(info['seeds'])*n)


if __name__ == '__main__':
    unittest.main()
