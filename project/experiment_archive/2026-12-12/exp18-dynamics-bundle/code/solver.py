"""Robust trajectory fit. No training labels or sequence identifiers enter the solver."""
import numpy as np
from scipy.integrate import cumulative_trapezoid
from data18 import unitz

G = 1.6229
F = 241.4
C = 99.5


def design(t, R):
    # Unknowns: initial velocity, initial height and interval thrust accelerations.
    dt = np.diff(t)
    n = len(t)
    D = np.zeros((n, 3, n + 3))
    D[:, :, :3] = np.eye(3)
    axis = .5 * (R[1:, :, 2] + R[:-1, :, 2])
    D[1:, :, 4:] = -np.tri(n-1)[:, None, :] * (dt[:, None] * axis).T
    vfree = np.outer(t, [0, 0, G])
    H = -cumulative_trapezoid(D[:, 2], t, axis=0, initial=0)
    H[:, 3] = 1
    return D, vfree, H


def project(t, R, h, points, stride=1, depth=None):
    # Cross multiply the camera projection at frame b to obtain linear constraints
    # on mean interval velocity, scaled to approximately pixel residuals.
    j = points[:, 0].astype(int)
    b = R[j+stride]
    q = unitz(points[:, 1:3], R[j])
    ray = np.column_stack((q, np.ones(len(q))))
    u = (points[:, 3:5] - C) / F
    A = b[:, :, :2].transpose(0, 2, 1) - u[:, :, None] * b[:, None, :, 2]
    scale = F / np.einsum('ni,ni->n', ray, b[:, :, 2])
    z = np.einsum('nij,nj->ni', A, ray) * scale[:, None]
    A *= (scale * (t[j+stride]-t[j]) / (h[j] if depth is None else depth))[:, None, None]
    return j, A, z


def fit(t, R, h, points, prior, tv=3., noise=.25, range_frac=.03, prior_std=12.,
        steps=32, burn=0., parallel=1., stride=1, slope=0., depth=None):
    D, vfree, H = design(t, R)
    def mean_interval(value):
        integral = cumulative_trapezoid(value, t, axis=0, initial=0.)
        span = (t[stride:] - t[:-stride]).reshape((-1,) + (1,)*(value.ndim-1))
        return (integral[stride:] - integral[:-stride]) / span
    L = mean_interval(D).reshape(-1, D.shape[-1])
    j, A, z = project(t, R, h, points, stride, depth)
    if parallel != 1.:
        # Terrain depth scales the translational flow, preserving its direction.
        u = z.copy()
        u /= np.maximum(1e-8, np.linalg.norm(u, axis=1, keepdims=True))
        T = np.eye(2) - (1.-parallel)*u[:, :, None]*u[:, None, :]
        A = T @ A
        z = np.einsum('nij,nj->ni', T, z)
    if slope:
        # Small terrain plane around the range beam. One slope vector per pair.
        ray_offset = unitz(points[:,1:3], R[j]) - R[j,:2,2]/R[j,2,2,None]
        extra = z[:,:,None] * ray_offset[:,None,:]
        A = np.concatenate((A, extra), axis=2)
    z -= np.einsum('nij,nj->ni', A[:,:,:3], mean_interval(vfree)[j])
    # Collapse per-point normal equations to 3x3 blocks for each interval.
    AA = np.einsum('nki,nkj->nij', A, A)
    Az = np.einsum('nki,nk->ni', A, z)
    indices, first = np.unique(j, return_index=True)
    assert np.all(np.diff(j) >= 0)
    base_weight = np.where((j == 0) | (j == len(t)-stride-1), .01, 1.)
    sig = np.hypot(4., h * range_frac)
    sv = prior_std * (h/1000)**.65
    P = np.vstack([H / sig[:, None], (D/sv[:, None, None]).reshape(-1, D.shape[-1])])
    y = np.r_[(h + .5 * G * t**2) / sig, ((prior-vfree)/sv[:, None]).ravel()]
    N = P.T @ P
    r = P.T @ y
    v = prior.copy()
    a = np.full(len(t)-1, 3.)
    dt = np.diff(t)
    dim = A.shape[2]
    slopes = np.zeros((len(t)-stride,dim-3))
    for k in range(steps):
        vec = np.column_stack((mean_interval(v-vfree), slopes))
        e = np.einsum('nij,nj->ni', A, vec[j]) - z
        # Progressive downweighting of large mismatches.
        scale = noise * max(1., 4./(k+1))
        w = base_weight / (1. + (e*e).sum(1)/scale**2)
        B = np.zeros((len(t)-stride, dim, dim))
        u = np.zeros((len(t)-stride, dim))
        if len(j):
            B[indices] = np.add.reduceat(AA*w[:, None, None], first, axis=0)
            u[indices] = np.add.reduceat(Az*w[:, None], first, axis=0)
        if slope:
            inv = np.linalg.inv(B[:,3:,3:] + np.eye(2)*(noise/slope)**2)
            cross = B[:,3:,:3]
            extra_rhs = u[:,3:]
            factor = B[:,:3,3:] @ inv
            B = B[:,:3,:3] - factor @ cross
            u = u[:,:3] - np.einsum('nij,nj->ni',factor,extra_rhs)
        BL = np.matmul(B, L.reshape(len(B), 3, -1)).reshape(L.shape)
        lhs = N + L.T @ BL / noise**2
        rhs = r + L.T @ u.ravel() / noise**2
        # Piecewise constant thrust with a small mass-loss drift during burns.
        drift = dt[:-1] * np.clip(a[:-1], 0, 7)**2 / 3049.
        change = np.diff(a) - drift
        reg = tv / np.hypot(change, max(.025, .5/(k+1)))
        ix = np.arange(4, len(lhs)-1)
        lhs[ix, ix] += reg
        lhs[ix+1, ix+1] += reg
        lhs[ix, ix+1] -= reg
        lhs[ix+1, ix] -= reg
        rhs[ix] -= reg*drift
        rhs[ix+1] += reg*drift
        # Soft bounds, permit mild overshoots at thrust switches.
        lim = np.clip(a, 0, 7.)
        penalty = np.where(lim != a, 20., 0.)
        lhs[4:, 4:] += np.diag(penalty)
        rhs[4:] += lim * penalty
        if burn and k >= 8:
            # Each burn shares a nominal thrust-to-initial-mass ratio. Eliminate
            # this scalar analytically, with robust relaxation around switches.
            mass = np.exp((np.cumsum(dt*lim) - .5*dt*lim) / 3049.)
            full = np.median((a/mass)[a > 4.]) if np.any(a > 4.) else 5.5
            gain = mass * (a > .5*full)
            sigma = max(.08, 1.5 * .78**(k-8))
            strength = burn / (sigma**2 + (a - gain*full)**2)
            coupling = strength*gain
            lhs[4:, 4:] += np.diag(strength) - np.outer(coupling, coupling)/(gain@coupling + 1e-12)
        x = np.linalg.solve(lhs, rhs)
        a = x[4:]
        v = D @ x + vfree
        if slope:
            slopes = np.einsum('nij,nj->ni',inv,extra_rhs-np.einsum('nij,nj->ni',cross,mean_interval(v-vfree)))
    return v, a
