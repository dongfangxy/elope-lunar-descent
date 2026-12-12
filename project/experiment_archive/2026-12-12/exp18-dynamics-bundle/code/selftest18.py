"""Synthetic regression checks for projection, metric scale and missing data."""
import unittest
import numpy as np
from scipy.integrate import cumulative_trapezoid
from data18 import rot
from solver import G, design, fit, project
from long_view import homography
from terrain import local_depth
from predict18 import solve, combine


class GeometryTest(unittest.TestCase):
    def setUp(self):
        self.t = np.linspace(0.,18.,120)
        self.R = np.stack([rot((.02*np.sin(u),.22-.005*u,.04*u)) for u in self.t])
        self.v = np.array([15.,-2.,20.]) + np.outer(self.t,[0.,0.,G])
        self.pos = cumulative_trapezoid(self.v,self.t,axis=0,initial=0)
        self.h = 950.-self.pos[:,2]

    def observations(self,s):
        rng = np.random.default_rng(20261212)
        tracks = []
        for j in range(120-s):
            p = rng.uniform(45.,155.,(24,2))
            H = homography(self.R[j],self.R[j+s],self.h[j],self.pos[j+s]-self.pos[j])
            q = np.column_stack((p,np.ones(len(p)))) @ H.T
            tracks.append(np.column_stack((np.full(len(p),j),p,q[:,:2]/q[:,2:3])))
        return np.vstack(tracks)

    def test_projection(self):
        for s in (1,2,3,6):
            p = self.observations(s)
            j,A,z = project(self.t,self.R,self.h,p,s)
            u = (self.v[j]+self.v[j+s])*.5
            np.testing.assert_allclose(np.einsum('nij,nj->ni',A,u),z,atol=1.e-11)
            dep = local_depth(self.t,self.R,self.h,p,self.v)
            np.testing.assert_allclose(dep,self.h[j],atol=1.e-10)

    def test_acceleration_and_altitude(self):
        D, free, H = design(self.t,self.R)
        a = np.r_[np.zeros(52),np.full(67,5.)]
        x = np.r_[self.v[0],950.,a]
        axis = (self.R[1:,:,2]+self.R[:-1,:,2])*.5
        u = self.v.copy()
        u[1:] -= np.cumsum(a[:,None]*axis*np.diff(self.t)[:,None],axis=0)
        np.testing.assert_allclose(D@x+free,u,atol=1.e-11)
        np.testing.assert_allclose(H@x-.5*G*self.t**2,950.-cumulative_trapezoid(
            u[:,2],self.t,initial=0),atol=1.e-10)

    def test_solution(self):
        p = self.observations(3)
        v = solve(self.t,self.R,self.h,p,self.v,3)
        self.assertLess(np.max(abs(v-self.v)),1.e-5)
        prior = self.v + [2.,-2.,3.]
        # Production first solves on a local plane. Directly feeding this biased
        # prior to terrain interpolation is the known failure case in README.
        direct = solve(self.t,self.R,self.h,p,prior,3)
        plane = solve(self.t,self.R,self.h,p,prior,3,.3,False)
        result = solve(self.t,self.R,self.h,p,plane,3)
        print('Direct and staged mean speed-vector errors (m/s):',
              *(np.mean(np.linalg.norm(w-self.v,axis=1)) for w in (direct, result)))
        self.assertLess(np.linalg.norm(result-self.v),np.linalg.norm(direct-self.v))
        self.assertLess(np.mean(np.linalg.norm(result-self.v,axis=1)),.1)

    def test_missing(self):
        p = np.empty((0,7))
        out = solve(self.t,self.R,self.h,p,self.v,3)
        np.testing.assert_array_equal(out,self.v)
        v,_ = fit(self.t,self.R,self.h,p,self.v,burn=1.,parallel=.5)
        self.assertTrue(np.isfinite(v).all())
        np.testing.assert_allclose(combine({2:self.v,3:self.v,6:self.v}),self.v)


if __name__ == '__main__':
    unittest.main()
