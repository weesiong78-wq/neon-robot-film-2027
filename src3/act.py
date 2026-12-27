"""Acting tools: whole-pose transforms, a keyframed performer, speed ramps and camera helpers. No Blender needed."""
import numpy as np
from rig import *
import anim as A
from anim import Tr, ss, s5
from scipy.spatial.transform import Rotation as Rn, Slerp
MIR = np.diag([1., -1., 1.]); v3 = lambda *a: np.array(a, float)
def slerp(a, b, u): return Slerp([0, 1], Rn.from_matrix(np.stack([a, b])))(np.clip(u, 0, 1)).as_matrix()
def rotm(P): return P['R'] if 'R' in P else euler(*P['rot'])[:3, :3]
def mirror(P):
    """same performance, other-handed"""
    Q = dict(P); Q['root'] = P['root']*[1, -1, 1]; Q['R'] = MIR@rotm(P)@MIR; h = P['head']; Q['head'] = (-h[0], h[1], -h[2]); o = {'L': 'R', 'R': 'L'}
    Q['foot'] = {s: (P['foot'][o[s]][0]*[1, -1, 1], MIR@P['foot'][o[s]][1]@MIR) for s in 'LR'}; Q['hand'] = {s: np.asarray(P['hand'][o[s]])*[1, -1, 1] for s in 'LR'}
    for k in ('elbow', 'knee'):
        if k in P: Q[k] = {o[s]: np.asarray(v)*[1, -1, 1] for s, v in P[k].items()}
    if 'hand_rot' in P: Q['hand_rot'] = {o[s]: (-v[0], v[1], -v[2]) for s, v in P['hand_rot'].items()}
    Q['eyes'] = dict(P['eyes']); Q['eyes']['gx'] = -P['eyes']['gx']; return Q
def move(P, d=(0, 0, 0), yaw=0.0, about=(0, 0, 0)):
    """rigid move of the whole pose"""
    Q = dict(P); K = Rz(yaw)[:3, :3]; c = np.asarray(about, float); d = np.asarray(d, float); f = lambda p: K@(np.asarray(p)-c)+c+d; Q['root'] = f(P['root']); Q['R'] = K@rotm(P); Q['foot'] = {s: (f(p), K@R) for s, (p, R) in P['foot'].items()}; return Q
def spin(P, axis, ang, com=(0, 0, .27)):
    """turn the whole body about its centre of mass (world axis)"""
    K = Rn.from_rotvec(unit(np.asarray(axis, float))*ang).as_matrix(); R = rotm(P); c = P['root']+R@np.asarray(com); Q = dict(P); Q['root'] = c+K@(P['root']-c); Q['R'] = K@R; Q['foot'] = {s: (c+K@(p-c), K@r) for s, (p, r) in P['foot'].items()}; return Q
def blend(P, Q, k):
    if k <= 0: return P
    if k >= 1: return Q
    m = lambda a, b: np.asarray(a, float)*(1-k)+np.asarray(b, float)*k; O = dict(P); O['root'] = m(P['root'], Q['root']); O['R'] = slerp(rotm(P), rotm(Q), k); O['head'] = tuple(m(P['head'], Q['head'])); O['foot'] = {s: (m(P['foot'][s][0], Q['foot'][s][0]), slerp(P['foot'][s][1], Q['foot'][s][1], k)) for s in 'LR'}; O['hand'] = {s: m(P['hand'][s], Q['hand'][s]) for s in 'LR'}
    for n, d in (('neck', 0.), ('stretch', 1.)): O[n] = P.get(n, d)*(1-k)+Q.get(n, d)*k
    O['eyes'] = {n: P['eyes'].get(n, 0)*(1-k)+Q['eyes'].get(n, 0)*k for n in set(P['eyes'])|set(Q['eyes'])}
    for n in ('elbow', 'knee'):
        if n in P or n in Q: a, b = P.get(n, {}), Q.get(n, {}); O[n] = {s: m(a.get(s, b.get(s)), b.get(s, a.get(s))) for s in set(a)|set(b)}
    return O
def noise(t, seed, f=1.0):
    r = np.random.RandomState(seed); fr = np.array([.31, .55, .93, 1.7])*f; am = np.array([1, .6, .34, .16]); ph = r.rand(4)*6.28; return float((am*np.sin(2*np.pi*fr*t+ph)).sum())
REST = dict(r=(0, 0, .307), b=(0, .02, 0), h=(0, -.03, 0), hl=(.045, .235, .015), hr=(.045, -.235, .015), fl=(.005, .088, 0, .10, 0), fr=(-.005, -.088, 0, -.10, 0), n=(0,), s=(1,), open=(1,), gx=(0,), gz=(0,), happy=(0,), wide=(1,), squint=(0,), sad=(0,))
EYES = ('open', 'gx', 'gz', 'happy', 'wide', 'squint', 'sad')
class Key:
    """keyframed acting on a stage (position, heading). Channels: r root, b body yaw/pitch/roll, h head, hl/hr wrists in torso space, HL/HR wrists on the stage + weight,
    fl/fr sole x,y,z,yaw,bend on the stage, FL/FR ankles in torso space x,y,z,pitch,weight, el/er/kl/kr poles, n neck, s stretch, eye channels. A channel is a constant or [(time, value), ...]"""
    def __init__(self, at=(0, 0, 0), yaw=0.0, alive=1.0, seed=1, **ch):
        s = self; s.at, s.yaw, s.K, s.alive, s.seed, s.c = np.array(at, float), yaw, Rz(yaw)[:3, :3], alive, seed, {}
        for k, v in {**{k: v for k, v in REST.items()}, **ch}.items():
            kind = 'p'
            if isinstance(v, tuple) and len(v) and v[0] in ('c', 'p') and isinstance(v[1], list): kind, v = v
            if isinstance(v, list): s.c[k] = Tr(v, kind) if len(v) > 1 else Tr([(0, v[0][1]), (1, v[0][1])])
            else: s.c[k] = Tr([(0, v), (1, v)])
    def g(s, k, t): return np.atleast_1d(s.c[k](t))
    def __call__(s, t):
        a = s.alive; r = s.g('r', t)+v3(0, 0, .0028*np.sin(2*np.pi*t/1.55+s.seed))*a; b = s.g('b', t); h = s.g('h', t)+.012*a*v3(noise(t, s.seed+11), noise(t, s.seed+12), noise(t, s.seed+13)); R = s.K@euler(*b)[:3, :3]; root = s.at+s.K@r
        P = dict(root=root, R=R, head=tuple(h), foot={}, hand={}, neck=float(s.g('n', t)[0]), stretch=float(s.g('s', t)[0]))
        if 'look' in s.c:                                             # aim the face at a point in the world: x, y, z, weight
            q = s.g('look', t); o = root+R@v3(0, 0, .49); d = R.T@(q[:3]-o); y_ = np.clip(np.arctan2(d[1], d[0]), -1.25, 1.25); p_ = np.clip(-np.arctan2(d[2], np.hypot(d[0], d[1])), -.95, .75); P['head'] = tuple(np.asarray(P['head'])*(1-q[3])+(v3(y_, p_, 0)+h*[.0, .0, 1.0]+.010*a*v3(noise(t, s.seed+11), noise(t, s.seed+12), 0))*q[3])
        for d, f, F in (('L', 'fl', 'FL'), ('R', 'fr', 'FR')):
            q = s.g(f, t); p, FR = A.foot_plant(q[:3], q[3], q[4]); p, FR = s.at+s.K@p, s.K@FR
            if F in s.c:
                q = s.g(F, t); w = q[4]; p2, R2 = root+R@q[:3], R@Ry(q[3])[:3, :3]; p, FR = (p*(1-w)+p2*w, slerp(FR, R2, w)) if 0 < w < 1 else ((p2, R2) if w >= 1 else (p, FR))
            P['foot'][d] = (p, FR)
        for d, f, F, sg in (('L', 'hl', 'HL', 1), ('R', 'hr', 'HR', -1)):
            q = s.g(f, t)+.004*a*v3(noise(t, s.seed+21+sg), noise(t, s.seed+24+sg), noise(t, s.seed+27+sg))
            if F in s.c: w4 = s.g(F, t); w = w4[3]; q = q*(1-w)+(R.T@(s.at+s.K@w4[:3]-root))*w
            P['hand'][d] = q
        for n, f in (('elbow', ('el', 'er')), ('knee', ('kl', 'kr'))):
            m = {d: s.g(k, t) for d, k in zip('LR', f) if k in s.c}
            if m: P[n] = m
        P['eyes'] = {k: float(s.g(k, t)[0]) for k in EYES}; return P
def taut(kw, side, w, end=1.6, reach=.233, dq=.02):
    """the same acting with the root drawn to the hand that holds on: where w(q) is 1 its shoulder never leaves the reach of the arm"""
    f = Key(**kw); sg = dict(L=1, R=-1)[side]; out = []
    for q in np.arange(0, end+dq/2, dq):
        P = f(q); so = P['root']+P['R']@(SHO*[1, sg, 1]); d = f.g('H'+side, q)[:3]-so; L = np.linalg.norm(d); out.append((float(q), tuple(f.g('r', q)+d/L*max(0.0, L-reach)*w(q))))
    return Key(**{**kw, 'r': out})
def blink(keys, *times):
    """adds blinks to an 'open' channel"""
    f = Tr(keys) if len(keys) > 1 else (lambda t: float(np.atleast_1d(keys[0][1])[0])); out = [k for k in keys if all(not (b-.05 < k[0] < b+.16) for b in times)]
    for b in times: out += [(b-.045, f(b-.045)), (b, .06), (b+.035, .06), (b+.12, f(b+.12))]
    return sorted(out, key=lambda q: q[0])
class Ramp:
    """screen time -> world time from speed keys"""
    def __init__(s, keys, tau0=0.0, dur=10.0):
        k = keys if isinstance(keys, list) else [(0, keys), (dur, keys)]; s.f = Tr(k) if len(k) > 1 else None; s.t = np.linspace(-.5, dur+.5, int((dur+1)*400)+1); v = np.array([s.f(max(q, 0)) for q in s.t]); c = np.concatenate([[0], np.cumsum((v[1:]+v[:-1])/2*np.diff(s.t))]); s.y = c-np.interp(0, s.t, c)+tau0
    def __call__(s, t): return float(np.interp(t, s.t, s.y))
    def inv(s, tau): return float(np.interp(tau, s.y, s.t))
    def rate(s, t): return (s(t+.005)-s(t-.005))/.01
def cam_matrix(pos, tgt, roll):
    z = unit(pos-tgt); up = v3(0, 0, 1.) if abs(z[2]) < .985 else v3(1., 0, 0); x = unit(np.cross(up, z)); y = np.cross(z, x); m = np.eye(4); m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, y, z, pos; return m@Rz(roll)
def smooth(f, t0, t1, sigma, n=60):
    """gaussian-smoothed copy of a vector function of screen time"""
    ts = np.arange(t0-4*sigma, t1+4*sigma+1/n, 1/n); Y = np.array([f(q) for q in ts]); m = int(4*sigma*n); k = np.exp(-.5*(np.arange(-m, m+1)/(sigma*n))**2); k /= k.sum(); S = np.stack([np.convolve(np.pad(Y[:, i], m, mode='edge'), k, 'valid') for i in range(Y.shape[1])], 1); return lambda t: np.array([np.interp(t, ts, S[:, i]) for i in range(S.shape[1])])
def _turn(a, b):
    """smallest rotation that takes direction a to direction b"""
    v = np.cross(a, b); c = float(a@b); K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); return np.eye(3)+K+K@K/(1+c) if c > -.9999 else np.eye(3)
def _about(d, a): K = np.array([[0, -d[2], d[1]], [d[2], 0, -d[0]], [-d[1], d[0], 0]]); return np.eye(3)+np.sin(a)*K+(1-np.cos(a))*K@K
def unflip(S, fps=24.0, limit=60.0, before=5, after=6):
    """a wrist that would snap round its own axis between two frames turns over a dozen frames instead.
    -> {(robot, part, frame): 3x3 rotation} for the frames that need it; the arm itself does not change"""
    out = {}
    for tg, perf in S.perf.items():
        X = {f: solve(perf(S.tau((f-1)/fps))) for f in range(0, S.n+2)}
        for h in ('hand.L', 'hand.R'):
            M = {f: X[f][h][:3, :3]/np.linalg.norm(X[f][h][:3, 2]) for f in X}; ang = lambda f: np.degrees(np.arccos(np.clip((np.trace(M[f].T@M[f+1])-1)/2, -1, 1))); A = {f: ang(f) for f in range(0, S.n+1)}
            for f in range(0, S.n+1):
                nb = max(A.get(f-1, 0), A.get(f+1, 0))
                if A[f] < limit or A[f] < 1.9*nb: continue
                a, b = max(f+1-before, 0), min(f+after, S.n+1); Ma, Mb = M[a], M[b]
                for k in range(a+1, b):
                    d = M[k][:, 2]; Pa, Pb = _turn(Ma[:, 2], d)@Ma, _turn(Mb[:, 2], d)@Mb; w = np.arctan2(float(np.cross(Pa[:, 0], Pb[:, 0])@d), float(Pa[:, 0]@Pb[:, 0])); u = (k-a)/(b-a); out[tg, h, k] = _about(d, w*u*u*(3-2*u))@Pa
    return out
