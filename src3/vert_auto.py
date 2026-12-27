"""Works out the upright windows: follows the robots (and signs that must stay readable) smoothly. Writes vert_keys.json; run after changing RULE.
RULE[shot] = dict(who, fill = share of the width the group may take, at = height of the group's middle (0 top, 1 bottom), lo/hi = limits of W,
sig = smoothing in seconds, part = 'body' | 'face', extra = [(points, t0, t1)], dx/dy = nudges)"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import film as F, geo as Q
from rig import solve; from act import cam_matrix
from scipy.ndimage import gaussian_filter1d
import vert_shots as V
def pts(P, part):
    X = solve(P); H = X['_head']; face = [(H@np.array([*q, 1]))[:3] for q in ((0, .18, .17), (0, -.18, .17), (0, 0, .31), (0, 0, .03), (.12, 0, .16), (-.12, 0, .16))]
    if part == 'face': return np.array(face)
    for h in ('hand.L', 'hand.R'): face.append(X[h][:3, 3])
    for s in 'LR': face.append(np.asarray(P['foot'][s][0])-[0, 0, .03])
    return np.array(face)
def proj(S, t, p):
    pos, tgt, fl, ro = S.cam(t); m = cam_matrix(pos, tgt, ro); q = (np.asarray(p, float)-pos)@m[:3, :3]; z = -q[:, 2]; ok = z > .05; q, z = q[ok], z[ok]; return np.stack([q[:, 0]/z*fl/36, q[:, 1]/z*fl/36], 1)
def rect(c, ax, w, h): c, ax = np.array(c, float), np.array(ax, float); return np.array([c+ax*a*w/2+np.array([0, 0, 1.])*b*h/2 for a in (-1, 1) for b in (-1, 1)])
OPUS = rect((sum((Q.OPUS['x0'], Q.OPUS['x1']))/2, Q.OPUS['y'], Q.OPUS['z0']+.71), (1, 0, 0), Q.OPUS['x1']-Q.OPUS['x0']+.7, 1.9)
NEON = rect((-17.2, -1.9, 2.95), (0, 1, 0), 8.6, 4.4); X1 = rect((10.92, 3.56, 3.95), (1, 0, 0), 1.1, 4.6); X0 = rect((16.35, 4.62, 3.98), (1, 0, 0), 1.3, 4.5); BL = rect((34.88, 11.95, 3.02), (1, 0, 0), 1.8, 6.8); LED = rect((36.4, 0, Q.LED['z']), (0, 1, 0), Q.LED['w'], Q.LED['h'])
RULE = json.load(open('/tmp/rule.json')) if False else {}
def run(RULE, show=False):
    out = {}
    for id, S in F.SHOTS.items():
        r = dict(who='OB', fill=.80, at=.56, lo=.44, hi=.80, sig=.30, part='body', extra=[], dx=0, dy=0, fh=.62); r.update(RULE.get(id, {})); n = 25; T = np.linspace(0, S.dur, n); B = []
        for t in T:
            tau = S.tau(t); L = [proj(S, t, pts(S.perf[w](tau), r['part'])) for w in r['who'] if w in S.perf]+[proj(S, t, P) for P, a, b in r['extra'] if a <= t <= b]; L = [q for q in L if len(q)]
            if not L: B.append([np.nan]*4); continue
            q = np.concatenate(L); B.append([q[:, 0].min(), q[:, 0].max(), q[:, 1].min(), q[:, 1].max()])
        B = np.array(B); i = np.arange(n)
        for k in range(4): m = np.isnan(B[:, k]); B[m, k] = np.interp(i[m], i[~m], B[~m, k])
        lim = r.get('clip', 9.0); B = np.clip(B, -lim, lim); B = gaussian_filter1d(B, max(r['sig']/S.dur*(n-1), 1e-3), axis=0, mode='nearest')
        W = np.clip(np.maximum((B[:, 1]-B[:, 0])/r['fill'], (B[:, 3]-B[:, 2])/(r['fh']*16/9)), r['lo'], r['hi']); cx = (B[:, 0]+B[:, 1])/2+r['dx']; cy = (B[:, 2]+B[:, 3])/2+(r['at']-.5)*W*16/9+r['dy']; ks = np.linspace(0, n-1, 7).round().astype(int); out[id] = [[round(float(T[k]), 4), round(float(W[k]), 4), round(float(cx[k]), 4), round(float(cy[k]), 4)] for k in ks]
        if show: print(id, ' '.join('%.2f:%.2f/%+.2f/%+.2f' % tuple(q) for q in out[id]), '| box', ' '.join('%+.2f..%+.2f,%+.2f..%+.2f' % tuple(B[k]) for k in (0, n//2, n-1)))
    return out
