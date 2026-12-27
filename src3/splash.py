"""Puddle splashes: thin sheets of water thrown up by each boot, tearing into threads and beads.
Water parcels are ejected from the boot outline and fly ballistically; every frame they are skinned into one liquid surface.
usage: splash.py f0 f1   -> cache/splash/f###.npz (vertices, triangles, screen-space-time velocity)"""
import numpy as np, sys, os, time
sys.path.insert(0, os.path.dirname(__file__))
import anim as A
from numba import njit
from skimage.measure import marching_cubes
OUT = os.path.join(os.path.dirname(__file__), '../cache/splash/'); g = 9.8; H = .0028
def noise1(rng, th, kmax, p=1.0):
    """smooth periodic noise around the boot, roughly -1..1"""
    k = np.arange(1, kmax+1); a = rng.normal(0, 1, kmax)/k**p; ph = rng.uniform(0, 6.283, kmax); y = lambda t: (a*np.sin(k*t[..., None]+ph)).sum(-1); q = y(np.linspace(0, 6.283, 720)); return (y(th)-q.mean())/(np.abs(q-q.mean()).max()+1e-9)
def outline(th, ax=.112, ay=.060, n=2.6):
    c, s = np.cos(th), np.sin(th); r = (np.abs(c/ax)**n+np.abs(s/ay)**n)**(-1/n); return r*c, r*s
def stomp(rng, t0, x, y, z, head, n, vmax, te, fwd, k, el=(34, 64), slide=None):
    """one boot hitting the water. returns birth, p0, v0, radius, floor"""
    th = rng.uniform(0, 2*np.pi, n); s = rng.random(n)**.85; ph = rng.uniform(0, 6.28)
    th = th+(.92*(1-s)**1.1+.18)*np.sin(k*th+ph+1.4*noise1(rng, th, 5))/k                                  # parcels gather into fingers near the rim
    N1, N2, N3 = noise1(rng, th, 7, .4), noise1(rng, th, 24, .5), noise1(rng, th, 9, .3)
    v = vmax*((1-s)**.85*(.70+.30*N1+.16*N2)+.13); e = np.radians(el[0]+(el[1]-el[0])*s+9*N3+5*noise1(rng, th+2.2*s, 16, .3))
    ox, oy = outline(th); c, q = np.cos(head), np.sin(head); nx, ny = np.cos(th)*.78, np.sin(th); l = np.hypot(nx, ny); nx, ny = nx/l, ny/l; f = .55+.45*np.cos(th)
    vx, vy = np.cos(e)*v*nx+fwd*f, np.cos(e)*v*ny; vz = np.sin(e)*v; fine = rng.random(n) < .10; sg = np.where(fine, .34, .022+.05*(1-s))*min(1.0, vmax/2.4)
    V = np.stack([vx*c-vy*q, vx*q+vy*c, vz], 1)+rng.normal(0, 1, (n, 3))*sg[:, None]; p = np.stack([x+.03*c+ox*c-oy*q, y+.03*q+ox*q+oy*c, np.full(n, z)], 1)
    r = .0025*(.70+.65*rng.random(n))*np.where(fine, .80, 1.0)*(1.0 if vmax > 1.9 else .86); return t0+te*s**1.15, p, V, r, np.full(n, z)
def parcels():
    rng = np.random.default_rng(21); P = []
    for q in A.STEPS:
        ft, a, b, x, y, z = q
        if a < 0: continue
        if abs(a-A.T_D1) < .05: P.append(stomp(rng, a, x, y, z, 0, 28000, 2.95, .062, .50, 17, (35, 65)))
        elif a >= A.T_D2-.01: P.append(stomp(rng, a, x, y, z, .3 if ft == 'L' else -.4, 32000, 3.25, .066, .75, 18, (35, 66)))
        elif abs(z-A.ZA) < .01 or abs(z-A.ZB) < .01:
            P.append(stomp(rng, a, x, y, z, 0, 9000, 1.75, .045, .40, 13, (30, 62)))
            if b < 90: P.append(stomp(rng, b-.03, x+.09, y, z, 0, 3200, 1.15, .05, -.55, 11, (35, 66)))                    # toe-off flick, thrown backwards
    # boots ploughing through the puddle after the second landing: two bow waves
    for ft, x, y in (('L', *A.STEPS[-2][3:5]), ('R', *A.STEPS[-1][3:5])):
        n = 15000; u = rng.random(n)**1.35; t = A.T_D2+.03+.30*u; sk = A.Tr([(0, 0), (1, 1)]); X = np.array([A.SKID(q) for q in np.linspace(A.T_D2, A.T_D2+.40, 81)]); X = np.interp(t, np.linspace(A.T_D2, A.T_D2+.40, 81), X); sp = np.interp(t, np.linspace(A.T_D2, A.T_D2+.395, 80), np.diff(np.append(X[:0], np.array([A.SKID(q) for q in np.linspace(A.T_D2, A.T_D2+.40, 81)])))/.005)
        a = rng.normal(0, .62, n); w = noise1(rng, a*2.2+9*u, 12, .3); e = np.radians(33+13*w+rng.normal(0, 4, n)); v = sp*(.92+.22*noise1(rng, a*3+17*u, 14, .3))+.15; ox, oy = outline(a)
        V = np.stack([np.cos(e)*np.cos(a)*v, np.cos(e)*np.sin(a)*v*1.05, np.sin(e)*v*.92], 1)+rng.normal(0, .045, (n, 3)); P.append((t, np.stack([x+.03+X+ox, y+oy, np.full(n, A.ZC)], 1), V, .0024*(.7+.7*rng.random(n)), np.full(n, A.ZC)))
    return [np.concatenate([p[i] for p in P]) for i in range(5)]
@njit(cache=True)
def splat(F, W, p, r, v, o, h):
    nx, ny, nz = F.shape
    for i in range(len(p)):
        R = 2.3*r[i]; a = [int(np.floor((p[i, k]-R-o[k])/h)) for k in range(3)]; b = [int(np.ceil((p[i, k]+R-o[k])/h)) for k in range(3)]
        for x in range(max(a[0], 0), min(b[0]+1, nx)):
            for y in range(max(a[1], 0), min(b[1]+1, ny)):
                for z in range(max(a[2], 0), min(b[2]+1, nz)):
                    d = ((o[0]+x*h-p[i, 0])**2+(o[1]+y*h-p[i, 1])**2+(o[2]+z*h-p[i, 2])**2)/(R*R)
                    if d < 1:
                        w = (1-d)**3; F[x, y, z] += w; W[x, y, z, 0] += w*v[i, 0]; W[x, y, z, 1] += w*v[i, 1]; W[x, y, z, 2] += w*v[i, 2]
def frame(f, Q):
    t = A.frame_t(f); tau = A.tau_of(t); rate = (A.tau_of(t+.01)-A.tau_of(max(t-.01, 0)))/(.01+min(t, .01)); T0, P0, V0, R0, Z0 = Q; a = tau-T0; k = (a > 0)&(a < 1.1); a, p, v, r, z = a[k], P0[k], V0[k], R0[k], Z0[k]; d = 1/(1+.35*a)
    X = p+v*(a*d)[:, None]; X[:, 2] -= .5*g*a*a; U = v*(d*d)[:, None]; U[:, 2] -= g*a; k = X[:, 2] > z-.010; X, U, r, a, z = X[k], U[k], r[k], a[k], z[k]
    if len(X) < 40: return None
    r = r*(1-.30*np.clip(a/.30, 0, 1)); out = []; lab = np.round(z, 2)
    for zz in np.unique(lab):
        m = lab == zz; lo, hi = X[m].min(0)-.02, X[m].max(0)+.02; lo[2] = max(lo[2], zz-.012); n = np.ceil((hi-lo)/H).astype(int)+1; F = np.zeros(n, np.float32); W = np.zeros((*n, 3), np.float32); splat(F, W, X[m], r[m], U[m].astype(np.float32), lo, H)
        if F.max() < .4: continue
        S = F.copy(); S[0] = S[-1] = 0; S[:, 0] = S[:, -1] = 0; S[:, :, 0] = S[:, :, -1] = 0; vv, ff, _, _ = marching_cubes(np.minimum(S, 2.0), .36); i = np.clip(np.round(vv).astype(int), 0, n-1); w = W[i[:, 0], i[:, 1], i[:, 2]]/np.maximum(F[i[:, 0], i[:, 1], i[:, 2]], 1e-6)[:, None]; out.append((vv*H+lo, ff[:, ::-1], w*rate))
    if not out: return None
    o = np.cumsum([0]+[len(q[0]) for q in out[:-1]]); return np.concatenate([q[0] for q in out]).astype(np.float32), np.concatenate([q[1]+b for q, b in zip(out, o)]).astype(np.int32), np.concatenate([q[2] for q in out]).astype(np.float32)
if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True); Q = parcels(); f0, f1 = int(sys.argv[1]), int(sys.argv[2]); st = int(sys.argv[3]) if len(sys.argv) > 3 else 1; t0 = time.time(); n = 0
    for f in range(f0, f1+1, st):
        p = OUT+f'f{f:03d}.npz'; r = frame(f, Q)
        if r is None:
            if os.path.exists(p): os.remove(p)
            continue
        np.savez(p, v=r[0], f=r[1], u=r[2]); n += 1
        if f % 6 == 0 or f1-f0 < 12: print(f, 'verts', len(r[0]), 'top', round(float((r[0][:, 2]).max()), 2), flush=True)
    print('frames', n, 'parcels', len(Q[0]), round(time.time()-t0, 1), 's')
