"""The rope of lamps: its loaded shape while two robots ride it, and the falling chain once the clamp has let go. World metres."""
import numpy as np
from numba import njit
import geo as Q
HC = .32                                   # palm to rope centre along a hook
A0, A1 = Q.ZIP0, Q.ZIP1
def jolt(tau, tj):
    """first slip of the clamp: the whole rope drops a hand's width and rings"""
    s = tau-tj; return 0.0 if s < 0 else -.13*(1-np.exp(-s/.035))-.035*np.exp(-s/.16)*np.sin(2*np.pi*5.5*s)
def height(x, tau=0.0, tj=99.0):
    """height of the rope under a load at x"""
    u = (x-A0[0])/(A1[0]-A0[0]); return A0[2]+(A1[2]-A0[2])*u-(.55*4*u*(1-u))+jolt(tau, tj)*min(1.0, 3.2*u*(1-u)+.15)
def ride(tau, xs, tj=99.0, n=16):
    """polyline through the loaded points"""
    k = [A0]+[np.array([x, 0, height(x, tau, tj)]) for x in sorted(xs)]+[A1]; out = []
    for a, b in zip(k[:-1], k[1:]):
        u = np.linspace(0, 1, n, endpoint=False)[:, None]; L = np.linalg.norm(b-a); w = np.sin(np.pi*u); f = 1.0 if L > 1.2 else 0.0
        p = a+(b-a)*u; p[:, 2:] -= .011*L**1.5*4*u*(1-u); p[:, 1:2] += f*.016*w*np.sin(2*np.pi*(6.3*tau-u*1.5)); p[:, 2:] += f*.013*np.sin(2*np.pi*u)*np.sin(2*np.pi*7.1*tau); out.append(p)
    return np.concatenate(out+[A1[None]])
@njit(cache=True)
def _chain(P, V, n, dt, L, steps, every, hold, hx, floor, wy):
    out = np.zeros((steps//every+1, n, 3)); O = P-V*dt; out[0] = P; c = 1
    for s in range(1, steps+1):
        t = s*dt
        for i in range(n-1):
            v = (P[i]-O[i])*(1-1.6*dt); m = np.sqrt((v**2).sum())/dt
            if m > 9.0: v = v*(9.0/m)
            O[i] = P[i]; P[i] += v; P[i, 2] -= 9.8*dt*dt; P[i, 1] += (wy-P[i, 1])*5.0*dt*dt
        for q in range(60):
            for i in range(n-1):
                d = P[i+1]-P[i]; l = np.sqrt((d**2).sum())+1e-9; w0, w1 = 1.0, (1.0 if i+1 < n-1 else 0.0)
                for h in range(hold.shape[0]):
                    if t < hold[h, 1]:
                        if i == int(hold[h, 0]): w0 = 0.0
                        if i+1 == int(hold[h, 0]): w1 = 0.0
                if w0+w1 == 0: continue
                k = (l-L)/l/(w0+w1); P[i] += d*k*w0; P[i+1] -= d*k*w1
        for h in range(hold.shape[0]):
            if t < hold[h, 1]:
                i = int(hold[h, 0]); k = min(int(t*240), hx.shape[1]-1); P[i] = hx[h, k]
        for i in range(n):
            if floor[0] < P[i, 0] < floor[1] and P[i, 2] < floor[2]+.012 and P[i, 2] > floor[2]-.25: P[i, 2] = floor[2]+.012; O[i, 2] = P[i, 2]; P[i, 0] -= (P[i, 0]-O[i, 0])*.25; P[i, 1] -= (P[i, 1]-O[i, 1])*.25
            if P[i, 0] > 36.34 and P[i, 2] > -.2 and i < n-1: P[i, 0] = 36.34; O[i, 0] = P[i, 0]
            if P[i, 0] > floor[0]-.012 and P[i, 2] <= floor[2]-.25 and P[i, 0] < floor[0]+.35: P[i, 0] = floor[0]-.012; O[i, 0] = P[i, 0]
        if s % every == 0: out[c] = P; c += 1
    return out
_c = {}
def snap(ts, xs, loads, tj):
    """tell the chain how it tears: time, contact xs, [(path of each load afterwards, release time)]"""
    _c['s'] = (ts, xs, loads, tj); _c.pop('r', None)
def _sim():
    import hashlib, os
    ts, xs, loads, tj = _c['s']; P = ride(ts, xs, tj, 40); d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); n = 72; s = np.linspace(0, d[-1], n); P0 = np.stack([np.interp(s, d, P[:, i]) for i in range(3)], 1); L = d[-1]/(n-1)
    ix = [int(np.argmin(np.abs(P0[:, 0]-x))) for x in sorted(xs)]; T = np.arange(0, 1.0, 1/240); hx = np.array([[p(t) for t in T] for p, _ in loads], float); hold = np.array([[i, r] for i, (_, r) in zip(ix, loads)], float); V = np.zeros_like(P0); k = np.clip((P0[:, 0]-A0[0])/3.0, 0, 1)*np.clip((A1[0]-P0[:, 0])/3.0, 0, 1); V[:, 0] = 3.0*k; V[:3] = (2.2, .4, 1.2)
    f = f"{Q.R_}/cache3/rope_{hashlib.md5(P0.round(6).tobytes()+hx.round(6).tobytes()+hold.tobytes()+open(__file__, 'rb').read()).hexdigest()[:10]}.npy"
    if os.path.exists(f): _c['r'] = np.load(f); return
    _c['r'] = _chain(P0.copy(), V, n, 1/1200, L, 1200*5, 10, hold, hx, np.array([Q.CAT['x0'], Q.CAT['x1'], Q.CAT['z']]), 1.05); os.makedirs(os.path.dirname(f), exist_ok=True); np.save(f, _c['r'])
def fall(tau):
    """rope tau seconds after it tore; lamps are counted from the fixed end"""
    if 'r' not in _c: _sim()
    r = _c['r']; q = np.clip(tau*120, 0, len(r)-1.001); i = int(q); P = r[i]*(1-(q-i))+r[i+1]*(q-i); return P[::-1].copy()
