"""Everything that moves by itself, per shot: scarves, antennas, water, sparks.   usage: fx.py shot [scarf|ant|drops|splash|all] ...
Results go to cache3/<shot>/. Point caches and splash files are numbered by local frame (1 = first frame of the shot, 0 and n+1 are kept for motion blur)."""
import numpy as np, sys, os, struct, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import film as F, geo as Q, rig, anim as A
from act import *
from numba import njit
from skimage.measure import marching_cubes
OUT = Q.R_+'/cache3/'; g = 9.8
def taus(S): return np.array([S.tau((f-1)/F.FPS) for f in range(0, S.n+2)])
def pc2(path, P):
    with open(path, 'wb') as f: f.write(struct.pack('<12siiffi', b'POINTCACHE2\0', 1, P.shape[1], 0.0, 1.0, P.shape[0])); f.write(np.ascontiguousarray(P).astype('<f4').tobytes())
# ------------------------------------------------------------------ scarf cloth
NW, NL = 7, 40
FLOOR = np.array([(-10, .03, -5.2, 4.8, Q.ZA), (6, 12.12, -5.2, 4.8, Q.ZB), (17.15, 27.15, -5.2, 4.8, Q.ZC), (Q.CAT['x0'], Q.CAT['x1'], Q.CAT['y0'], Q.CAT['y1'], Q.CAT['z']), (Q.BEAM['x0'], Q.BEAM['x1'], -7.6, 7.6, Q.BEAM['z'])])
@njit(cache=True)
def sell(x, y, z, a, b, c, n):
    ax, ay, az = abs(x)/a+1e-6, abs(y)/b+1e-6, abs(z)/c+1e-6; s = ax**n+ay**n+az**n; f = s**(1/n); q = f**(1-n); gx, gy, gz = q*ax**(n-1)/a, q*ay**(n-1)/b, q*az**(n-1)/c; l = np.sqrt(gx*gx+gy*gy+gz*gz)+1e-9
    return (f-1)/l, np.sign(x)*gx/l, np.sign(y)*gy/l, np.sign(z)*gz/l
@njit(cache=True)
def step(P, Q_, pin, Pp, w, h, dt, Hm, Bm, wind, rest_l, rest_w, g, it, floor):
    n = P.shape[0]; V = (P-Q_)/dt; F_ = np.zeros_like(P); rho = .30
    for i in range(h-1):
        for j in range(w-1):
            a, b, c, d = i*w+j, i*w+j+1, (i+1)*w+j+1, (i+1)*w+j; e1 = P[c]-P[a]; e2 = P[d]-P[b]; N = np.array([e1[1]*e2[2]-e1[2]*e2[1], e1[2]*e2[0]-e1[0]*e2[2], e1[0]*e2[1]-e1[1]*e2[0]]); ar = np.sqrt((N**2).sum())+1e-12; N /= ar; ar *= .5
            vc = (V[a]+V[b]+V[c]+V[d])*.25-wind[i]; vn = (vc*N).sum(); f = -.5*1.2*ar*(1.9*abs(vn)*vn*N+.05*np.sqrt((vc**2).sum())*vc)*.25
            for k in (a, b, c, d): F_[k] += f
    m = rho*rest_l*rest_w; Q_[:] = P
    for i in range(n):
        if pin[i] == 0: ac = F_[i]/m; ac[2] -= g; P[i] = P[i]+V[i]*dt*.9985+ac*dt*dt
        else: P[i] = Pp[i]
    Hi, Bi = np.linalg.inv(Hm), np.linalg.inv(Bm); diag = np.sqrt(rest_l**2+rest_w**2)
    for q in range(it):
        for i in range(h):
            for j in range(w):
                a = i*w+j
                for di, dj, L, st in ((1, 0, rest_l, 1.), (0, 1, rest_w, 1.), (1, 1, diag, .5), (1, -1, diag, .5), (2, 0, 2*rest_l, .10), (0, 2, 2*rest_w, .45)):
                    ii, jj = i+di, j+dj
                    if ii >= h or jj < 0 or jj >= w: continue
                    b = ii*w+jj; wa, wb = 1.-pin[a], 1.-pin[b]
                    if wa+wb == 0: continue
                    d = P[b]-P[a]; l = np.sqrt((d**2).sum())+1e-9; c = (l-L)/l*st/(wa+wb); P[a] += d*c*wa; P[b] -= d*c*wb
        if q % 3 == 2:
            for i in range(n):
                if pin[i]: continue
                for k in range(4):
                    Mi, Mm = (Hi, Hm) if k == 0 else (Bi, Bm); p = Mi[:3, :3]@P[i]+Mi[:3, 3]
                    if k == 0: s, gx, gy, gz = sell(p[0], p[1], p[2]-.172, .171, .215, .155, 2.9)
                    elif k == 1: s, gx, gy, gz = sell(p[0], p[1], p[2]-.150, .126, .156, .146, 2.7)
                    elif k == 2: s, gx, gy, gz = sell(p[0]+.142, p[1], p[2]-.172, .056, .106, .092, 5.0)
                    else: s, gx, gy, gz = sell(p[0]+.02, abs(p[1])-.176, p[2]-.20, .055, .055, .075, 2.0); gy = gy*np.sign(p[1]+1e-9)
                    if s < .006:
                        N = Mm[:3, :3]@np.array([gx, gy, gz]); P[i] += N*(.006-s); u = P[i]-Q_[i]; un = (u*N).sum(); P[i] -= (u-un*N)*.12
                for k in range(floor.shape[0]):
                    if floor[k, 0] < P[i, 0] < floor[k, 1] and floor[k, 2] < P[i, 1] < floor[k, 3] and floor[k, 4]-.14 < P[i, 2] < floor[k, 4]+.006: P[i, 2] = floor[k, 4]+.006; P[i, 0] -= (P[i, 0]-Q_[i, 0])*.25; P[i, 1] -= (P[i, 1]-Q_[i, 1])*.25
SC = {('O', 1): (.56, .085, (-.098, .040, .318), (-.92, .38, .06), 3, np.radians(42)), ('O', 2): (.43, .080, (-.100, .012, .308), (-.90, -.40, .02), 11, np.radians(-48)),
      ('B', 1): (.50, .088, (-.098, -.040, .318), (-.92, -.38, .06), 5, np.radians(-42)), ('B', 2): (.40, .082, (-.100, -.012, .308), (-.90, .40, .02), 17, np.radians(48))}
def scarf(S, tag, k):
    length, width, anchor, od, seed, lean = SC[(tag, k)]; TAU = taus(S); perf = S.perf[tag]; rl, rw = length/(NL-1), width/(NW-1); an = np.array(anchor); od = unit(np.array(od)); sd = unit(np.cross(od, [0, 0, 1.])); up = np.cross(sd, od); sd = sd*np.cos(lean)+up*np.sin(lean); j = (np.arange(NW)-(NW-1)/2)*rw
    def pins(M): q = np.concatenate([an+od*(i*rl*.9)+sd[None]*(j*(.55+.14*i))[:, None]+np.cross(sd, od)[None]*(.006*np.cos(j/rw*2.2))[:, None] for i in range(3)]); return q@M[:3, :3].T+M[:3, 3]
    def mats(tau): X = rig.solve(perf(tau)); return X['_head'], X['_body']
    dt = 1/900; H, B = mats(TAU[0]); P = np.zeros((NL*NW, 3)); P[:3*NW] = pins(B)
    for i in range(3, NL): P[i*NW:(i+1)*NW] = P[(i-1)*NW:i*NW]+B[:3, :3]@(od*rl*np.array([1, 1, .3]))
    Q_ = P.copy(); pin = np.zeros(NL*NW); pin[:3*NW] = 1; Pp = P.copy(); rng = np.random.default_rng(seed+S.f0); ph = rng.uniform(0, 6.28, (6, 3)); fq = np.array([.9, 1.7, 2.9, 4.3, 6.1, 8.7]); am = np.array([.7, .6, .5, .42, .30, .2])*S.k.get('gust', 1.0); W0 = np.array(S.k.get('wind', (-.5, .35, .1)))
    def wind(tau):
        i = np.arange(NL)[:, None]; w = np.zeros((NL, 3))
        for q in range(6): w += am[q]*np.sin(2*np.pi*fq[q]*tau+ph[q][None]-i*.16*(1+.4*q))
        return w*np.array([.55, 1.0, .75])+W0
    ha, hb, hr = S.k.get('hush', {}).get(tag, (9e9, 9e9, 0.0))
    h = .004; V0 = (perf(TAU[0]+h)['root']-perf(TAU[0]-h)['root'])/(2*h) if S.k.get('rolling', np.linalg.norm(perf(TAU[0]+h)['root']-perf(TAU[0]-h)['root'])/(2*h) > .4) else np.zeros(3); V0 = np.clip(V0, -6, 6); Pp[:3*NW] = pins(B)      # settle in the air stream it would already feel
    for q in range(1100): step(P, Q_, pin, Pp, NW, NL, dt, H, B, wind(TAU[0]-1.3+q*dt)-V0, rl, rw, g, 14, FLOOR if np.linalg.norm(V0) < .4 else FLOOR[:0])
    Q_ = P-V0*dt; rec = [P.copy()]
    for a, b in zip(TAU[:-1], TAU[1:]):
        m = max(1, int(np.ceil((b-a)/.0105))); d = (b-a)/m
        for q in range(m):
            t0, t1 = a+d*q, a+d*(q+1); n = max(1, int(np.ceil((t1-t0)/dt))); H0, B0 = mats(t0); H1, B1 = mats(t1); e = (t1-t0)/n
            for r in range(n):
                u = (r+1)/n; Pp[:3*NW] = pins(B0*(1-u)+B1*u); step(P, Q_, pin, Pp, NW, NL, e, H0*(1-u)+H1*u, B0*(1-u)+B1*u, wind(t0+e*(r+1)), rl, rw, g, 14, FLOOR)
                if ha <= t0 < hb: Q_ = P-(P-Q_)*np.exp(-hr*e)          # heavier air for a moment, so that a tail does not end up on the head
        rec.append(P.copy())
    rec = np.array(rec); o = f'{OUT}{S.id}/scarf_{tag}{k}'; pc2(o+'.pc2', rec); q = np.arange(NL-1)[:, None]*NW+np.arange(NW-1)[None]; f = np.stack([q, q+1, q+NW+1, q+NW], -1).reshape(-1, 4); uv = np.stack([np.tile(np.arange(NW)/(NW-1), NL), np.repeat(np.arange(NL)/(NL-1), NW)], 1); np.savez(o+'.npz', v=rec[1], f=f, uv=uv[f].reshape(-1, 2)); L = np.linalg.norm(np.diff(rec.reshape(len(rec), NL, NW, 3)[:, :, 3], axis=1), axis=-1).sum(1); return f'{tag}{k} len {L.min():.2f}-{L.max():.2f} {np.isfinite(rec).all()}'
# ------------------------------------------------------------------ antennas
ANT = {'O': [((-.035, .112, .335), .105)], 'B': [((-.035, .112, .335), .074), ((-.035, -.112, .335), .074)]}
def antenna(S, tag):
    TAU = taus(S); perf = S.perf[tag]; dt = 1/2000; ks = np.arange(TAU[0]-.35, TAU[-1]+.03, .005); X = [rig.solve(perf(t))['_head'] for t in ks]; Rm = np.array([x[:3, :3] for x in X]); out = []
    for (o, L_) in ANT[tag]:
        base = np.array([(x@np.array([*o, 1]))[:3] for x in X]); acc = np.gradient(np.gradient(base, ks, axis=0), ks, axis=0); k = np.exp(-.5*(np.arange(-6, 7)/2.2)**2); k /= k.sum(); acc = np.stack([np.convolve(np.pad(acc[:, i], 6, mode='edge'), k, 'valid') for i in range(3)], 1); T = np.arange(ks[0], TAU[-1]+dt, dt); a = np.zeros(2); v = np.zeros(2); w0 = 2*np.pi*(5.2 if tag == 'O' else 6.6); z = .085; rec = np.zeros((len(T), 2)); idx = np.clip(((T-ks[0])/.005).astype(int), 0, len(ks)-2)
        for i in range(len(T)): l = Rm[idx[i]].T@(-acc[idx[i]]-np.array([0, 0, 9.8])); f = np.clip(np.array([l[0], l[1]])/.105*.62, -330, 330); v += (f-w0*w0*a-2*z*w0*v)*dt; a = np.clip(a+v*dt, -.95, .95); rec[i] = a
        out.append(np.array([rec[np.argmin(np.abs(T-t))] for t in TAU]))
    np.save(f'{OUT}{S.id}/ant_{tag}.npy', np.array(out)); return f'ant {tag} max {np.degrees(np.abs(np.array(out)).max()):.0f} deg'
# ------------------------------------------------------------------ water: which boot hits what, when, how hard
KIND = dict(step=(9000, 1.75, .045, .40, 13, (30, 62), .55), toe=(3200, 1.15, .05, -.55, 11, (35, 66), .25), push=(11000, 2.3, .05, -1.1, 13, (24, 58), .7), first=(16000, 2.7, .055, 1.0, 14, (30, 62), 1.0), land=(28000, 2.95, .062, .50, 17, (35, 65), 1.5), big=(32000, 3.25, .066, .75, 18, (35, 66), 2.0), hand=(7000, 1.7, .05, .2, 11, (30, 60), .5), knee=(26000, 2.9, .06, .9, 16, (32, 64), 1.5))
def water(S):
    """[(tau, x, y, z, heading, kind)]"""
    ev = list(S.k.get('water', [])); T = taus(S); lo, hi = T[0]-.9, T[-1]
    for tag, p in S.perf.items():
        for a, b, x, y, z, ft, c in getattr(p, 'steps', []):
            if c == -1: ev.append((a, x, y, z, 0, 'push')); continue
            if c == 1: ev.append((a, x, y, z, 0, 'first')); continue
            if abs(z-Q.ZA) > .01 and abs(z-Q.ZB) > .01 and abs(z-Q.ZC) > .01: continue
            if abs(c-A.T_D1) < .05: ev.append((a, x, y, z, 0, 'land'))
            elif c >= A.T_D2-.01: ev.append((a, x, y, z, .3 if y > S.perf[tag](a)['root'][1] else -.4, 'big'))
            else:
                ev.append((a, x, y, z, 0, 'step'))
                if b < 90: ev.append((b-.03, x+.09, y, z, 0, 'toe'))
    return sorted([e for e in ev if lo < e[0] < hi], key=lambda e: e[0])
def noise1(rng, th, kmax, p=1.0): k = np.arange(1, kmax+1); a = rng.normal(0, 1, kmax)/k**p; ph = rng.uniform(0, 6.283, kmax); y = lambda t: (a*np.sin(k*t[..., None]+ph)).sum(-1); q = y(np.linspace(0, 6.283, 720)); return (y(th)-q.mean())/(np.abs(q-q.mean()).max()+1e-9)
def outline(th, ax=.112, ay=.060, n=2.6): c, s = np.cos(th), np.sin(th); r = (np.abs(c/ax)**n+np.abs(s/ay)**n)**(-1/n); return r*c, r*s
def stomp(rng, t0, x, y, z, head, n, vmax, te, fwd, k, el):
    """one boot hitting the water: birth, p0, v0, radius, floor"""
    th = rng.uniform(0, 2*np.pi, n); s = rng.random(n)**.85; ph = rng.uniform(0, 6.28); th = th+(.92*(1-s)**1.1+.18)*np.sin(k*th+ph+1.4*noise1(rng, th, 5))/k; N1, N2, N3 = noise1(rng, th, 7, .4), noise1(rng, th, 24, .5), noise1(rng, th, 9, .3)
    v = vmax*((1-s)**.85*(.70+.30*N1+.16*N2)+.13); e = np.radians(el[0]+(el[1]-el[0])*s+9*N3+5*noise1(rng, th+2.2*s, 16, .3)); ox, oy = outline(th); c, q = np.cos(head), np.sin(head); nx, ny = np.cos(th)*.78, np.sin(th); l = np.hypot(nx, ny); nx, ny = nx/l, ny/l; f = .55+.45*np.cos(th)*np.sign(fwd)
    vx, vy = np.cos(e)*v*nx+fwd*f, np.cos(e)*v*ny; vz = np.sin(e)*v; fine = rng.random(n) < .10; sg = np.where(fine, .34, .022+.05*(1-s))*min(1.0, vmax/2.4); V = np.stack([vx*c-vy*q, vx*q+vy*c, vz], 1)+rng.normal(0, 1, (n, 3))*sg[:, None]; p = np.stack([x+.03*c+ox*c-oy*q, y+.03*q+ox*q+oy*c, np.full(n, z)], 1)
    r = .0025*(.70+.65*rng.random(n))*np.where(fine, .80, 1.0)*(1.0 if vmax > 1.9 else .86); return t0+te*s**1.15, p, V, r, np.full(n, z)
def plough(rng, pos, t0, t1, z, n, ax=.112, ay=.060, up=33):
    """something pushed through standing water: a bow wave"""
    T = np.linspace(t0, t1, 121); X = np.array([pos(q) for q in T]); U = np.gradient(X, T, axis=0); sp_ = np.linalg.norm(U[:, :2], axis=1); hd = np.arctan2(U[:, 1], U[:, 0]); w = np.clip(sp_, .05, None)**1.5; cw = np.cumsum(w); cw /= cw[-1]; t = np.interp(rng.random(n), cw, T); x, y, sp, h = [np.interp(t, T, q) for q in (X[:, 0], X[:, 1], sp_, np.unwrap(hd))]; u = (t-t0)/(t1-t0)
    a = rng.normal(0, .62, n); q = noise1(rng, a*2.2+9*u, 12, .3); e = np.radians(up+13*q+rng.normal(0, 4, n)); v = sp*(.92+.22*noise1(rng, a*3+17*u, 14, .3))+.15; ox, oy = outline(a, ax, ay); vx, vy = np.cos(e)*np.cos(a)*v, np.cos(e)*np.sin(a)*v*1.05; c, s = np.cos(h), np.sin(h)
    V = np.stack([vx*c-vy*s, vx*s+vy*c, np.sin(e)*v*.92], 1)+rng.normal(0, .045, (n, 3)); return t, np.stack([x+ox*c-oy*s, y+ox*s+oy*c, np.full(n, z)], 1), V, .0024*(.7+.7*rng.random(n)), np.full(n, z)
def parcels(S):
    rng = np.random.default_rng(21+S.f0); P = []
    for t, x, y, z, h, k in water(S): n, vm, te, fwd, kk, el, _ = KIND[k]; P.append(stomp(rng, t, x, y, z, h, n, vm, te, fwd, kk, el))
    for a in S.k.get('plough', []): P.append(plough(rng, *a))
    for tag, p in S.perf.items():
        if any(c >= A.T_D2-.01 and c < 90 for *_, c in getattr(p, 'steps', [])) and taus(S)[-1] > A.T_D2:
            for a, b, x, y, z, ft, c in p.steps:
                if c >= A.T_D2-.01: P.append(plough(rng, lambda q, x=x, y=y: (x+.03+float(A.SKID(q)), y), A.T_D2+.03, A.T_D2+.36, z, 15000))
    return [np.concatenate([p[i] for p in P]) for i in range(5)] if P else None
HV = .0028
@njit(cache=True)
def splat(F_, W, p, r, v, o, h):
    nx, ny, nz = F_.shape
    for i in range(len(p)):
        R = 2.3*r[i]; a = [int(np.floor((p[i, k]-R-o[k])/h)) for k in range(3)]; b = [int(np.ceil((p[i, k]+R-o[k])/h)) for k in range(3)]
        for x in range(max(a[0], 0), min(b[0]+1, nx)):
            for y in range(max(a[1], 0), min(b[1]+1, ny)):
                for z in range(max(a[2], 0), min(b[2]+1, nz)):
                    d = ((o[0]+x*h-p[i, 0])**2+(o[1]+y*h-p[i, 1])**2+(o[2]+z*h-p[i, 2])**2)/(R*R)
                    if d < 1: w = (1-d)**3; F_[x, y, z] += w; W[x, y, z, 0] += w*v[i, 0]; W[x, y, z, 1] += w*v[i, 1]; W[x, y, z, 2] += w*v[i, 2]
def surface(tau, rate, PQ, h=HV):
    """skin the flying parcels into liquid; returns vertices, triangles, velocity per screen second"""
    from scipy.ndimage import label
    T0, P0, V0, R0, Z0 = PQ; a = tau-T0; k = (a > 0)&(a < 1.1); a, p, v, r, z = a[k], P0[k], V0[k], R0[k], Z0[k]; d = 1/(1+.35*a); X = p+v*(a*d)[:, None]; X[:, 2] -= .5*g*a*a; U = v*(d*d)[:, None]; U[:, 2] -= g*a; k = X[:, 2] > z-.010; X, U, r, a, z = X[k], U[k], r[k], a[k], z[k]
    if len(X) < 40: return None
    r = r*(1-.30*np.clip(a/.30, 0, 1))*(h/HV if h > HV else 1); out = []; c = np.floor((X-X.min(0))/.10).astype(int); G = np.zeros(c.max(0)+3, bool); G[tuple((c+1).T)] = True; lab, m_ = label(G, np.ones((3, 3, 3))); L = lab[tuple((c+1).T)]      # separate splashes get their own small grids
    for q in range(1, m_+1):
        m = L == q
        if m.sum() < 6: continue
        lo, hi = X[m].min(0)-.02, X[m].max(0)+.02; lo[2] = max(lo[2], z[m].min()-.012); n = np.ceil((hi-lo)/h).astype(int)+1; F_ = np.zeros(n, np.float32); W = np.zeros((*n, 3), np.float32); splat(F_, W, X[m], r[m], U[m].astype(np.float32), lo, h)
        if F_.max() < .4: continue
        F2 = F_.copy(); F2[0] = F2[-1] = 0; F2[:, 0] = F2[:, -1] = 0; F2[:, :, 0] = F2[:, :, -1] = 0; vv, ff, _, _ = marching_cubes(np.minimum(F2, 2.0), .36); i = np.clip(np.round(vv).astype(int), 0, n-1); w = W[i[:, 0], i[:, 1], i[:, 2]]/np.maximum(F_[i[:, 0], i[:, 1], i[:, 2]], 1e-6)[:, None]; out.append((vv*h+lo, ff[:, ::-1], w*rate))
    if not out: return None
    o = np.cumsum([0]+[len(q[0]) for q in out[:-1]]); return np.concatenate([q[0] for q in out]).astype(np.float32), np.concatenate([q[1]+b for q, b in zip(out, o)]).astype(np.int32), np.concatenate([q[2] for q in out]).astype(np.float32)
def splash_frames(a):
    sid, fs = a; S = F.SHOTS[sid]; PQ = parcels(S); n = 0; os.makedirs(f'{OUT}{sid}/splash', exist_ok=True)
    for f in fs:
        p = f'{OUT}{sid}/splash/f{f:03d}.npz'; t = (f-1)/F.FPS; r = None if PQ is None else surface(S.tau(t), S.ramp.rate(t), PQ)
        if r is None:
            if os.path.exists(p): os.remove(p)
            continue
        np.savez(p, v=r[0], f=r[1], u=r[2]); n += 1
    return n
# ------------------------------------------------------------------ loose drops
def drops(S):
    rng = np.random.default_rng(8+S.f0); D = []; TAU = taus(S)
    def burst(t, c, n, vmin, vmax, el0, el1, z, fwd=(0, 0), ring=.075, rs=1.0, spread=.03):
        for _ in range(n): a = rng.uniform(0, 2*np.pi); e = np.radians(rng.uniform(el0, el1)); s = vmin+(vmax-vmin)*rng.random()**1.6; r = rs*(.0017+.0066*rng.random()**2.6); D.append((t+rng.random()**2*spread, (c[0]+np.cos(a)*ring*1.25+.03, c[1]+np.sin(a)*ring, z+.008), (np.cos(a)*np.cos(e)*s+fwd[0], np.sin(a)*np.cos(e)*s+fwd[1], np.sin(e)*s), r, z))
    for t, x, y, z, h, k in water(S):
        q = KIND[k][6]
        if q >= 1.4: burst(t, (x, y), int(150*q), .7, 3.3, 14, 67, z, (.6, 0), .10, 1.25, .06); burst(t+.01, (x, y), int(90*q), 1.5, 3.9, 22, 53, z, (.6, 0), .10, .75, .05)
        else: burst(t, (x, y), int(170*q), .4, 2.4, 14, 66, z, (np.sign(KIND[k][3])*.45, 0), .075, 1.0, .035)
    for tag, t0, t1, n in S.k.get('drip', []):           # shed by boots and body while airborne
        for _ in range(n):
            t = t0+(t1-t0)*rng.random()**1.4; ft = rng.choice(['boot.L', 'boot.R', 'boot.L', 'boot.R', '_body']); X, X2 = rig.solve(S.perf[tag](t)), rig.solve(S.perf[tag](t+.004)); o = np.array([rng.uniform(-.08, .12), rng.uniform(-.05, .05), -.075, 1]) if ft[0] == 'b' else np.array([rng.uniform(-.14, .14), rng.uniform(-.15, .15), rng.uniform(0, .25), 1]); p = (X[ft]@o)[:3]; v = ((X2[ft]@o)[:3]-p)/.004; D.append((t, tuple(p), tuple(v*.92+rng.normal(0, .18, 3)), .0014+.0046*rng.random()**2.4, -40))
    for (x0, x1, y0, y1, z, n) in S.k.get('beads', []):   # falling from wires overhead
        for _ in range(n): D.append((rng.uniform(TAU[0]-.7, TAU[-1]), (rng.uniform(x0, x1), rng.uniform(y0, y1), z+rng.uniform(-.3, .3)), (rng.normal(0, .05), rng.normal(0, .05), -rng.uniform(.2, 1.2)), .0016+.0034*rng.random()**2, -40))
    p = f'{OUT}{S.id}/drops'
    if not D:
        for e in ('.npz', '.pc2'):
            if os.path.exists(p+e): os.remove(p+e)
        return 'drops 0'
    import bmesh_free as bf
    sv, sf = bf.ico(1); n = len(D); nv = len(sv); P = np.zeros((len(TAU), n*nv, 3), np.float32)
    for i, (t0, p0, v, r, z) in enumerate(D):
        p0, v = np.array(p0), np.array(v); tt = TAU-t0; u = np.maximum(tt, 0); q = p0+v*u[:, None]*(1/(1+.10*u))[:, None]-np.array([0, 0, .5*g])*u[:, None]**2; vel = v-np.array([0, 0, g])*u[:, None]; sp = np.linalg.norm(vel, axis=1); hit = (q[:, 2] < z+.002)&(tt > .02); alive = (tt >= 0)&(~np.maximum.accumulate(hit)); last = np.where(alive)[0]
        for k in range(len(TAU)):
            if not alive[k]: kk = 0 if not len(last) else (last[0] if k < last[0] else last[-1]); P[k, i*nv:(i+1)*nv] = q[kk]+(0 if (len(last) and k > last[-1]) else sv*0) if len(last) else (0, 0, -60); continue
            d = vel[k]/max(sp[k], 1e-6); st = 1+min(.9, .16*sp[k])*(r > .0022)+.12*np.sin(tt[k]*60+i); s = sv*r; along = (s@d)[:, None]*d; P[k, i*nv:(i+1)*nv] = q[k]+(s-along)/np.sqrt(st)+along*st
    pc2(p+'.pc2', P); np.savez(p+'.npz', v=P[1], f=(np.arange(n)[:, None, None]*nv+sf[None]).reshape(-1, 3), n=n); return f'drops {n}'
# ------------------------------------------------------------------ puddle ripples, computed while rendering
ROOF = {'A': (-10, 0, Q.ZA), 'B': (6, 12.12, Q.ZB), 'C': (17.15, 27.15, Q.ZC)}
class Ripples:
    def __init__(s, S):
        rng = np.random.default_rng(5+S.f0); T = taus(S); s.ev = {k: [] for k in ROOF}
        for t, x, y, z, h, k in water(S):
            for r, (x0, x1, zz) in ROOF.items():
                if x0 <= x <= x1 and abs(z-zz) < .02: s.ev[r].append((t, x, y, KIND[k][6]*2.6, 1.0))
        for r, (x0, x1, zz) in ROOF.items():
            for _ in range(int(9*(T[-1]-T[0]+2))): s.ev[r].append((rng.uniform(T[0]-1.9, T[-1]), rng.uniform(x0+.3, min(x1, x0+9.7)-.3), rng.uniform(-4.2, 4.0), rng.uniform(.18, .5), .55))
        N = 1024; s.N, s.px = N, 10.0/N; s.yy, s.xx = np.mgrid[0:N, 0:N].astype(np.float32)
    def __call__(s, r, tau):
        N, px = s.N, s.px; h = np.zeros((N, N), np.float32); x0 = ROOF[r][0]
        for t, x, y, q, sc in s.ev[r]:
            a = tau-t
            if a < 0 or a > 1.9: continue
            R = .05+.62*a; i0, i1 = [int(np.clip((u-x0)/px, 0, N)) for u in (x-R-.35, x+R+.35)]; j0, j1 = [int(np.clip((u+5.2)/px, 0, N)) for u in (y-R-.35, y+R+.35)]
            if i1 <= i0 or j1 <= j0: continue
            d = np.hypot(x0+(s.xx[j0:j1, i0:i1]+.5)*px-x, -5.2+(s.yy[j0:j1, i0:i1]+.5)*px-y); lam = .055*sc+.030+.035*a; h[j0:j1, i0:i1] += np.sin(2*np.pi*(d-R)/lam)*np.exp(-((d-R*.78)/(.05+.20*a))**2)*np.exp(-a*2.4)/(1+2.2*d)*q*1.15
        return h
# ------------------------------------------------------------------ sparks: (tau0, pos or fn, dir, n, speed, spread, life, duration)
class Sparks:
    def __init__(s, S):
        rng = np.random.default_rng(70+S.f0); L = []; s.kr, s.kl, s.kh = S.k.get('spark', (1.0, 0.0, None))      # thinner, longer, less hot in a close-up
        for t0, pos, d, n, sp, spread, life, dur, col in S.k.get('sparks', []):
            for _ in range(n):
                t = t0+dur*rng.random()**(1.0 if dur > .1 else 2.0); p = np.asarray(pos(t) if callable(pos) else pos, float); v = unit(np.asarray(d, float)+rng.normal(0, spread, 3))*sp*(.35+.9*rng.random()**1.5); L.append((t, *(p+rng.normal(0, .006, 3)), *v, life*(.35+.9*rng.random()), rng.uniform(.6, 1.4), col))
        s.L = np.array(L, float).reshape(-1, 10)
    def __call__(s, tau, look=.010):
        """thin spindles along the path travelled during the shutter; returns vertices, triangles, heat, colour index"""
        if not len(s.L): return None
        a = tau-s.L[:, 0]; k = (a > 0)&(a < s.L[:, 7])
        if not k.any(): return None
        L, a = s.L[k], a[k][:, None]; dr = 1/(1+1.4*a); f = lambda b: L[:, 1:4]+L[:, 4:7]*b/(1+1.4*b)-np.array([0, 0, 4.2])*b*b; p, q = f(a), f(np.maximum(a-look-s.kl, 0)); d = p-q; l = np.linalg.norm(d, axis=1, keepdims=True); d = d/np.maximum(l, 1e-6); u = np.cross(d, [0.3, .5, .81]); u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-6); w = np.cross(d, u); r = .0022*s.kr*L[:, 8:9]*(1-.6*a/L[:, 7:8]); m = (p+q)/2; p = p+d*r*2; q = q-d*r*2
        V = np.stack([p, m+u*r, m-(u*.5-w*.866)*r, m-(u*.5+w*.866)*r, q], 1).reshape(-1, 3); T = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [4, 2, 1], [4, 3, 2], [4, 1, 3]]); T = (np.arange(len(L))[:, None, None]*5+T[None]).reshape(-1, 3); h = (1-(a/L[:, 7:8])**1.6)[:, 0]*(1.0 if s.kh is None else np.clip(s.kh*L[:, 8], 0, 1)); return V.astype(np.float32), T, np.repeat(h, 6).astype(np.float32), np.repeat(L[:, 9], 6).astype(np.float32)
def job(a):
    sid, what = a[0], a[1]; S = F.SHOTS[sid]; os.makedirs(OUT+sid, exist_ok=True); t = time.time()
    r = scarf(S, what[1], int(what[2])) if what[0] == 'scarf' else antenna(S, what[1]) if what[0] == 'ant' else drops(S) if what[0] == 'drops' else f'splash {splash_frames((sid, what[1]))}'; return f'{sid} {what[0]} {r} {time.time()-t:.0f}s'
def jobs(S, kinds):
    J = []; tags = [t for t in 'OB' if t in S.perf]
    if 'scarf' in kinds: J += [(S.id, ('scarf', t, k)) for t in tags for k in (1, 2)]
    if 'ant' in kinds: J += [(S.id, ('ant', t)) for t in tags]
    if 'drops' in kinds: J += [(S.id, ('drops',))]
    if 'splash' in kinds: fs = list(range(0, S.n+2)); J += [(S.id, ('splash', fs[i::4])) for i in range(4)]
    return J
if __name__ == '__main__':
    from multiprocessing import get_context
    ids = [a for a in sys.argv[1:] if a.startswith('sh')] or list(F.SHOTS); kinds = [a for a in sys.argv[1:] if a in ('scarf', 'ant', 'drops', 'splash')] or ['scarf', 'ant', 'drops', 'splash']; w = next((int(a) for a in sys.argv[1:] if a.isdigit()), 4); J = [j for i in ids for j in jobs(F.SHOTS[i], kinds)]; t = time.time()
    with get_context('spawn').Pool(w) as P:
        for r in P.imap_unordered(job, J): print(r, flush=True)
    print('all', round(time.time()-t), 's')
