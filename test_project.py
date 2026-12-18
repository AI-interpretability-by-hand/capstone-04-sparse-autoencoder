"""Independent checks for the reference implementation or a student submission."""
import unittest
import numpy as np
from numpy.testing import assert_allclose
try:
    import solution as lab
except ModuleNotFoundError as exc:
    if exc.name != "solution":
        raise
    import starter as lab


class Checks(unittest.TestCase):
    def test_data(self):
        x = lab.load()
        self.assertTrue(np.isfinite(x).all())
        assert_allclose(x, lab.generate(), rtol=1.e-9, atol=1.e-10)

    def test_gradient(self):
        rng = np.random.default_rng(101)
        x = rng.normal(size=(6,3))
        params=[rng.normal(size=s) for s in [(3,4),(4,),(4,3)]]
        lam, eps = .035, 1.e-6
        _, grads = lab.objective(x,*params,lam)
        for p,g in zip(params,grads):
            for index in np.ndindex(p.shape):
                original = p[index]
                p[index]=original+eps
                plus=lab.objective(x,*params,lam)[0]
                p[index]=original-eps
                minus=lab.objective(x,*params,lam)[0]
                p[index]=original
                self.assertAlmostEqual((plus-minus)/(2*eps),g[index],places=5)

    def test_dead_units(self):
        x = np.eye(5)
        m = lab.metrics(x,np.zeros((5,8)),np.zeros(8),lab.atoms())
        self.assertEqual(m["coverage"],0)
        self.assertEqual(m["dead"],8)
        self.assertAlmostEqual(m["relative_mse"],1.)

    def test_training(self):
        rows=lab.load()
        train, test = rows[rows[:,0]==0,1:], rows[rows[:,0]==1,1:]
        dense = lab.train(train,0.,7)
        sparse = lab.train(train,.12,7)
        for E,b,D in [dense,sparse]:
            assert_allclose(np.linalg.norm(D,axis=1),1.,atol=1.e-8)
        a,c = [lab.metrics(test,*p) for p in (dense,sparse)]
        self.assertLess(c["relative_mse"], .08)
        self.assertLess(c["mean_l0"], a["mean_l0"])
        self.assertGreater(c["coverage"], a["coverage"])

    def test_first_step(self):
        x=lab.load()[:20,1:]
        E,b,D=lab.train(x,.1,7,steps=0)
        _,grads=lab.objective(x,E,b,D,.1)
        target=[p-.012*g/(abs(g)+1.e-8) for p,g in zip((E,b,D),grads)]
        target[-1]=lab.normalize(target[-1])
        for p,t in zip(lab.train(x,.1,7,steps=1),target):
            assert_allclose(p,t,atol=1.e-9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
