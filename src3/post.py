"""Finishing: neon air-light from the real sign positions, depth haze, bloom, film response, grain."""
import numpy as np, cv2, json, os, sys, math
from numba import njit, prange, set_num_threads
sys.path.insert(0, os.path.dirname(__file__))
cv2.setNumThreads(2); set_num_threads(2)
import exrio, film as F, geo as Q
from act import cam_matrix
R_ = os.path.join(os.path.dirname(__file__), '..')
G = lambda im, s: cv2.GaussianBlur(im, (0, 0), s, borderType=cv2.BORDER_REPLICATE)
def wide(im, s, q):
    """large blur at reduced size"""
    h, w = im.shape[:2]; a = cv2.resize(im, (max(8, w//q), max(8, h//q)), interpolation=cv2.INTER_AREA); return cv2.resize(cv2.GaussianBlur(a, (0, 0), s/q, borderType=cv2.BORDER_REPLICATE), (w, h), interpolation=cv2.INTER_CUBIC)
def rays(cam, w, h):
    pos, tgt, fl, ro = cam[:4]; W, cx, cy = cam[4] if len(cam) > 4 else (1.0, 0.0, 0.0); m = cam_matrix(pos, tgt, ro); y, x = np.mgrid[0:h, 0:w].astype(np.float32); u = cx+((x+.5)/w-.5)*W; v = cy+(.5-(y+.5)/h)*h/w*W; s = 36.0/fl
    d = np.stack([u*s, v*s, -np.ones_like(u)], -1); ln = np.linalg.norm(d, axis=-1, keepdims=True); return pos.astype(np.float32), ((d/ln)@m[:3, :3].T.astype(np.float32)).astype(np.float32), ln[..., 0]
LIGHTS = None
def lights():
    global LIGHTS
    if LIGHTS is None: z = np.load(R_+'/cache3/airlights.npz'); LIGHTS = {k: z[k].astype(np.float32) for k in z.files}
    return LIGHTS
SIG0, HF, SIGH = .0036, 9.0, .0125          # haze: uniform part, height falloff, extra density near the street
def haze(pos, D, dist, hk=1.0):
    """optical depth with fog that thickens towards the street"""
    zb = Q.ZB-14.0; a = hk*SIGH*np.exp(-np.clip(pos[2]-zb, 0, None)/HF); k = D[..., 2]/HF; kd = np.clip(k*dist, -30, 30)
    return hk*SIG0*dist+np.minimum(a*np.where(np.abs(kd) < 1e-3, dist, (1-np.exp(-kd))/np.where(np.abs(k) < 1e-6, 1e-6, k)), 3.0*hk)
ZS = np.concatenate([[0], np.geomspace(.6, 140, 27)]).astype(np.float32)
@njit(parallel=True, fastmath=True, cache=True)
def _froxel(D, Z, P, C, R2, E):
    h, w, _ = D.shape; V = np.zeros((len(Z), h, w, 3), np.float32)
    for y in prange(h):
        for x in range(w):
            d0, d1, d2 = D[y, x, 0], D[y, x, 1], D[y, x, 2]
            for i in range(len(P)):
                b = d0*P[i, 0]+d1*P[i, 1]+d2*P[i, 2]; q = P[i, 0]**2+P[i, 1]**2+P[i, 2]**2-b*b; q = np.sqrt(max(q, 0.0)+R2[i]); a0 = np.arctan(b/q); k = E[i]/q
                for z in range(1, len(Z)):
                    s = (np.arctan((Z[z]-b)/q)+a0)*k; V[z, y, x, 0] += s*C[i, 0]; V[z, y, x, 1] += s*C[i, 1]; V[z, y, x, 2] += s*C[i, 2]
    return V
def airlight(cam, w, h, q=12, gain=None):
    """single scattering of every sign along the view ray; returns a lookup by pixel and depth"""
    L = lights(); pos = np.asarray(cam[0], np.float32); rel = L['p']-pos; n = np.linalg.norm(rel, axis=1); m = n < 95; ww, hh = w//q, h//q; V = _froxel(rays(cam, ww, hh)[1], ZS, rel[m], L['c'][m] if gain is None else (L['c']*gain[:, None])[m].astype(np.float32), (L['r'][m]*.55)**2, np.exp(-.010*n[m]).astype(np.float32)); up = [cv2.resize(s, (w, h), interpolation=cv2.INTER_LINEAR) for s in V]
    def look(z):
        i = np.interp(np.minimum(z, 140), ZS, np.arange(len(ZS))).astype(np.float32); o = np.zeros((h, w, 3), np.float32)
        for s in range(len(ZS)-1): m_ = np.maximum(1-np.abs(i-s-1), 0); o += up[s+1]*m_[..., None] if m_.any() else 0
        return o
    return look
import PyOpenColorIO as OCIO
_cpu = None
def display(im, look='AgX - Medium High Contrast'):
    global _cpu
    if _cpu is None:
        import glob; c = OCIO.Config.CreateFromFile(glob.glob(R_+'/venv/lib/python3*/site-packages/bpy/*/datafiles/colormanagement/config.ocio')[0]); t = OCIO.GroupTransform()
        t.appendTransform(OCIO.LookTransform(src='Linear Rec.709', dst='Linear Rec.709', looks=look)) if False else None
        d = OCIO.DisplayViewTransform(src='Linear Rec.709', display='sRGB', view='AgX', looksBypass=True)
        l = OCIO.LegacyViewingPipeline(); l.setDisplayViewTransform(d); l.setLooksOverrideEnabled(True); l.setLooksOverride(look); _cpu = l.getProcessor(c, c.getCurrentContext()).getDefaultCPUProcessor()
    a = np.ascontiguousarray(im.astype(np.float32)); _cpu.applyRGB(a); return np.clip(a, 0, 1)
P = dict(hk=1.0, tint=(1, 1, 1), exposure=1.55, air=.00013, fogmix=.60, bloom=.061, streak=.018, sat=1.09, grain=.012, vig=.30)
def finish(d, cam, frame=0, prm=None, hits=(), t=0.0, gain=None):
    p = {**P, **(prm or {})}; im = np.nan_to_num(d['Combined'][..., :3]).astype(np.float32); im = np.clip(im, 0, 60); h, w = im.shape[:2]; k = w/1920.0/(cam[4][0] if len(cam) > 4 else 1.0); up = h > w
    pos, Df, ln = rays(cam, w, h); dist = np.clip(cv2.medianBlur(np.nan_to_num(d['Mist']).astype(np.float32).reshape(h, w), 3), 0, 1)*300+.02
    # clean pixels use their own distance; blurred silhouettes mix a near and a far surface, so both are evaluated and blended by coverage
    def span(n): K = np.ones((n|1, n|1), np.uint8); return cv2.erode(dist, K), cv2.dilate(dist, K)
    (l1, h1), (l2, h2), (l0, h0) = span(int(13*k)), span(int(33*k)), span(3); near = l2 < 8; lo, hi = np.where(near, l2, l1), np.where(near, h2, h1); cov = np.clip((dist-lo)/np.maximum(hi-lo, .05), 0, 1)
    mix = np.clip(cv2.GaussianBlur(np.clip(((h0-l0)/(dist+1)-.03)/.08, 0, 1), (0, 0), 1.6*max(k, .5))*1.6, 0, 1)
    trans = lambda z: np.exp(-haze(pos, Df, z, p['hk'])*(1-.35*np.clip((z-120)/180, 0, 1))).astype(np.float32); T = trans(dist)*(1-mix)+(trans(lo)*(1-cov)+trans(hi)*cov)*mix
    c = np.clip(im, 0, 6); b1, b2, b3 = wide(c, 26*k, 4), wide(c, 90*k, 8), wide(c, 260*k, 16)
    amb = np.array([.020, .015, .034], np.float32); fog = .30*b1+.42*b2+.55*b3+amb; out = im*T[..., None]+fog*(1-T[..., None])*p['fogmix']
    look = airlight(cam, w, h, gain=gain); mm, cc = mix[..., None], cov[..., None]; out += (look(dist)*(1-mm)+(look(lo)*(1-cc)+look(hi)*cc)*mm)*p['air']
    # lens: veiling glare in several radii, faint anamorphic streaks, warm halation
    e = np.clip(out, 0, 24); bl = .42*wide(e, 5*k, 1 if k < .6 else 2)+.28*wide(e, 16*k, 2 if k < .6 else 4)+.18*wide(e, 48*k, 8)+.12*wide(e, 150*k, 16); out = out*(1-p['bloom'])+bl*p['bloom']*1.25
    hot = np.clip(e-2.2, 0, 14); q = cv2.resize(hot, (w//2, h//2), interpolation=cv2.INTER_AREA)
    q = np.maximum(q-np.mean([cv2.morphologyEx(q, cv2.MORPH_OPEN, np.ones((1, max(3, int(n*k)|1)), np.uint8)) for n in (25, 45, 77, 125)], axis=0), 0).astype(np.float32)      # lamps throw streaks, long level tubes do not: their streak would shine through whoever stands in front
    st = cv2.GaussianBlur(q, (0, 0), 95*k, sigmaY=.7); row = st.mean(-1, keepdims=True); st = (st*.6+cv2.GaussianBlur(q, (0, 0), 24*k, sigmaY=.6)*.4)*1.4/(1+row/.8)      # a row full of neon does not add up to a coloured veil
    out += cv2.resize(st, (w, h))*np.array([.45, .75, 1.25], np.float32)*p['streak']*3
    hal = wide(np.clip(e-1.2, 0, 8), 9*k, 2)[..., :1]; out += hal*np.array([1.0, .22, .05], np.float32)*.020
    # grade
    y, x = np.mgrid[0:h, 0:w].astype(np.float32); r2 = ((x/w-.5)*2)**2*(.34 if up else .72)+((y/h-.5)*2)**2*(.74 if up else .42); out *= (1-p['vig']*np.clip(r2, 0, 1.2)**1.25)[..., None]; out *= p['exposure']*np.array(p['tint'], np.float32)
    lum = (out@np.array([.2126, .7152, .0722], np.float32))[..., None]; out = np.maximum(lum+(out-lum)*p['sat'], 0); sh = np.exp(-lum/.06); out = out*(1-sh*.10)+sh*np.array([.0012, .0030, .0060], np.float32)
    # tiny lateral colour fringing
    s = 1+.0010; o = [out[..., 0], out[..., 1], out[..., 2]]
    for i, z in ((0, s), (2, 1/s)): o[i] = cv2.warpAffine(o[i], np.array([[z, 0, (1-z)*w/2], [0, z, (1-z)*h/2]], np.float32), (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    g = display(np.maximum(np.stack(o, -1), 0)); g = np.clip(g+(g-G(g, 1.1*max(k, .5)))*.35, 0, 1)
    dx = dy = 0.0
    for t0, amp in hits:
        s = t-t0
        if 0 <= s < .7: dy += amp*np.exp(-s/.115)*np.cos(2*np.pi*7.3*s); dx += amp*.45*np.exp(-s/.13)*np.sin(2*np.pi*5.1*s+.6)
    if abs(dx)+abs(dy) > .02: g = np.clip(cv2.warpAffine(g, np.array([[1, 0, dx*k], [0, 1, dy*k]], np.float32), (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101), 0, 1)
    rn = np.random.default_rng(1000+frame); n = rn.standard_normal((h, w, 1)).astype(np.float32)*.8+rn.standard_normal((h, w, 3)).astype(np.float32)*.35; n = cv2.GaussianBlur(n, (0, 0), .62)*1.7; l = g.mean(-1, keepdims=True); g = g+n*p['grain']*min(1.0, k*1.05)*(.35+1.0*np.sqrt(np.clip(l, 0, 1))*(1-l*.75))
    return np.clip(g, 0, 1)
def shot_of(n):
    for S in F.SHOTS.values():
        if S.f0 <= n < S.f0+S.n: return S, (n-S.f0)/F.FPS
def opus_gain(S, t):
    """the letters light the haze only while they are on"""
    L = lights()
    if not hasattr(opus_gain, 'i'): opus_gain.i = [np.where((np.abs(L['p'][:, 0]-g['x']) < .01)&(np.abs(L['p'][:, 1]-(Q.OPUS['y']-.3)) < .01))[0] for g in Q.GLYPH]
    o = S.get('opus', t, 1.0); o = [o]*7 if np.isscalar(o) else o; k = np.ones(len(L['p']), np.float32)
    for i, v in zip(opus_gain.i, o): k[i] = v
    return k
def grade(d, n):
    """film frame number -> finished picture"""
    if d['Combined'].shape[0] > d['Combined'].shape[1]: import vert; vert.apply()
    S, t = shot_of(n); return finish(d, (*S.cam(t), S.win(t)), n, S.get('prm', t, {}), S.k.get('hits', ()), t, opus_gain(S, t))
