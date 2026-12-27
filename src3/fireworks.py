"""Midnight: shells over the harbour, light points that write the greeting, confetti. Pure numpy; returns additive meshes with a colour per vertex.
A shell: dict(t, p, kind, c, R[, n, L]). t = burst time in film seconds of the shot, p = burst point, c = two colour names, R = radius in metres."""
import numpy as np, os
import geo as Q
COL = dict(gold=(1.0, .50, .10), amber=(1.0, .36, .04), red=(1.0, .07, .04), pink=(1.0, .10, .34), cyan=(.06, .68, 1.0), blue=(.07, .20, 1.0), green=(.12, 1.0, .28), violet=(.42, .12, 1.0), white=(1.0, .86, .66), silver=(.72, .84, 1.0))
G_ = 9.8
KIND = dict(peony=dict(n=230, k=2.3, L=1.7, tail=.10, tw=.25, g=.55), mum=dict(n=230, k=1.9, L=2.1, tail=.34, tw=.45, g=.6), willow=dict(n=170, k=1.5, L=3.4, tail=.95, tw=.85, g=.75), ring=dict(n=70, k=2.2, L=1.6, tail=.16, tw=.2, g=.5), palm=dict(n=26, k=1.5, L=2.4, tail=.80, tw=.3, g=.8), crackle=dict(n=260, k=2.6, L=1.9, tail=.05, tw=1.0, g=.5), heart=dict(n=110, k=2.0, L=1.9, tail=.12, tw=.2, g=.35))
def _dirs(kind, n, rng):
    if kind == 'ring': a = np.arange(n)*2*np.pi/n; t = rng.uniform(.5, 1.0); d = np.stack([np.cos(a)*np.sin(t)*.5, np.cos(a), np.sin(a)*np.cos(t*.6)], 1); return d/np.linalg.norm(d, axis=1, keepdims=True)*rng.normal(1, .012, (n, 1))
    if kind == 'heart': a = np.linspace(0, 2*np.pi, n, endpoint=False); y = 16*np.sin(a)**3; z = 13*np.cos(a)-5*np.cos(2*a)-2*np.cos(3*a)-np.cos(4*a); return np.stack([rng.normal(0, .02, n), -y/16.0, (z+2.5)/16.0], 1)
    i = np.arange(n)+.5; ph = np.arccos(1-2*i/n); th = np.pi*(1+5**.5)*i+rng.uniform(0, 6.28); d = np.stack([np.cos(th)*np.sin(ph), np.sin(th)*np.sin(ph), np.cos(ph)], 1)+rng.normal(0, .05, (n, 3)); s = rng.normal(1, .05, (n, 1)) if kind != 'willow' else rng.uniform(.72, 1.05, (n, 1)); return d/np.linalg.norm(d, axis=1, keepdims=True)*s
class Show:
    def __init__(s, shells, seed=1):
        s.S = []; s.raw = list(shells)
        for i, a in enumerate(shells):
            rng = np.random.default_rng(seed*97+i); k = {**KIND[a['kind']], **{q: a[q] for q in ('n', 'L', 'k', 'tail') if q in a}}; k['n'] = int(k['n']); d = _dirs(a['kind'], k['n'], rng); s.S.append(dict(t=a['t'], p=np.array(a['p'], float), d=d, R=a['R'], c0=np.array(COL[a['c'][0]]), c1=np.array(COL[a['c'][1]]), ph=rng.uniform(0, 6.28, k['n']), lf=rng.uniform(.82, 1.12, k['n']), rise=a.get('rise', 1.25), kind=a['kind'], b=a.get('b', 1.0), core=a.get('core'), **{q: k[q] for q in ('k', 'L', 'tail', 'tw', 'g')}))
    @staticmethod
    def _at(q, a):
        """star positions a seconds after the burst (a may be an array per star)"""
        a = np.maximum(a, 0)[..., None]; e = (1-np.exp(-q['k']*a))/q['k']; p = q['p']+q['d']*(q['R']*q['k'])*e; p = p-np.array([0, 0, 1.0])*(G_*q['g']/q['k'])*(a-e); return p
    def flash(s, t):
        """[(point, colour, strength 0..1)] for the lamps that light the world"""
        o = []
        for q in s.S:
            a = t-q['t']
            if 0 <= a < q['L']: o.append((q['p'], q['c0']*.75+.25, float(q['b']*(1.4*np.exp(-a/.10)+.75*(1-a/q['L'])**1.3)*(q['R']/45.0)**1.2)))
        return o
    def mesh(s, t, cam, pxa, shut=.018):
        """camera-facing ribbons; pxa = angle of one pixel at 1920 wide"""
        V, F, C = [], [], []; o = 0; cam = np.asarray(cam, float)
        def ribbon(P, w, c):                                          # P (n, m, 3) head first, w (n, m), c (n, m, 3)
            nonlocal o
            n, m = P.shape[:2]; d = P[:, :-1]-P[:, 1:]; d = np.concatenate([d, d[:, -1:]], 1); v = P-cam; u = np.cross(d, v); u /= np.linalg.norm(u, axis=2, keepdims=True)+1e-9; A = P+u*w[..., None]; B = P-u*w[..., None]; V.append(np.stack([A, P, B], 2).reshape(-1, 3)); z = np.zeros_like(c); C.append(np.stack([z, c, z], 2).reshape(-1, 3)); i = (np.arange(n)[:, None]*m+np.arange(m-1)[None]).reshape(-1)*3+o
            for a, b in ((0, 1), (1, 2)): F.append(np.stack([i+a, i+b, i+3+b, i+3+a], 1))
            o += n*m*3
        def disc(P, r, c, seg=10, soft=True):
            nonlocal o
            P = np.atleast_2d(P); n = len(P); f = P-cam; D = np.linalg.norm(f, axis=1, keepdims=True); f = f/D; x = np.cross(f, [0, 0, 1.0]); x /= np.linalg.norm(x, axis=1, keepdims=True)+1e-9; y = np.cross(x, f); a = np.arange(seg)*2*np.pi/seg; R = P[:, None]+(x[:, None]*np.cos(a)[None, :, None]+y[:, None]*np.sin(a)[None, :, None])*np.reshape(r, (-1, 1, 1)); V.append(np.concatenate([P[:, None], R], 1).reshape(-1, 3)); c = np.broadcast_to(c, (n, 3)); C.append(np.concatenate([c[:, None], np.repeat(c[:, None]*(0 if soft else .9), seg, 1)], 1).reshape(-1, 3)); b = np.arange(n)[:, None]*(seg+1)+o; j = np.arange(seg)[None]; F.append(np.stack([(b+0*j), b+1+j, b+1+(j+1) % seg, b+1+(j+1) % seg], -1).reshape(-1, 4)); o += n*(seg+1)
        for q in s.S:
            a = t-q['t']; D = np.linalg.norm(q['p']-cam); w0 = D*pxa
            if -q['rise'] < a < 0:                                     # the shell climbs, dragging sparks
                T = q['rise']; g0 = np.array([q['p'][0], q['p'][1]*.93, Q.ZS]); f = lambda b: g0+(q['p']-g0)*(1-(1-np.clip(b, 0, 1))**2.1)[..., None]; u = np.linspace(0, .16, 9); P = f(1+(a/T)-u)[None]; P = P+np.array([0, 1, 0])*(np.sin((1+a/T-u)*31)*w0*1.1)[None, :, None]; k = np.linspace(1, 0, 9)**1.4; ribbon(P, (w0*1.7*(1-.5*np.linspace(0, 1, 9)))[None], (np.array(COL['white'])*5.0*k[:, None])[None])
            if not 0 <= a < q['L']*1.12: continue
            L = q['L']*q['lf']; u = np.clip(a/L, 0, 1); al = u < 1
            if not al.any(): continue
            m = 9 if q['tail'] > .2 else 5; lag = np.linspace(0, 1, m)[None]*np.minimum(q['tail']*(1+.6*u), a*.96)[:, None]+0*shut; q2 = dict(q); q2['d'] = q['d'][:, None]; P = Show._at(q2, a-lag)
            br = (1-u**2.6)*(1+2.2*np.exp(-a/.09)); tw = 1-q['tw']*np.clip((u-.35)/.4, 0, 1)*(.5+.5*np.sign(np.sin(a*(31+9*np.cos(q['ph']))+q['ph']*7))); br = br*tw*al*q['b']; mix = np.clip((u-.30)/.35, 0, 1)[:, None]; col = q['c0']*(1-mix)+q['c1']*mix; tailk = np.linspace(1, 0, m)**1.7
            c = col[:, None]*(br[:, None]*tailk[None])[..., None]*3.4; c[:, 0] += (np.array([1.0, .92, .80])*br[:, None])*1.6*np.exp(-a/.55); w = w0*np.linspace(1.75, .55, m)[None]*np.ones((len(u), 1)); ribbon(P, w, c); hd = P[:, 0]; k = br > .05
            if k.any(): disc(hd[k], w0*2.6, (col*1.0)[k]*br[k][:, None]*2.2, 6)
            disc(q['p'], q['R']*(1.25-.35*np.exp(-a/.12)), q['c0']*(.55*np.exp(-a/.16)+.085*(1-a/(q['L']*1.12)))*q['b'], 28)      # smoke lit from inside
            if q['core'] and a < .9: e = _dirs('peony', 60, np.random.default_rng(3)); q3 = dict(q); q3['d'] = e*.42; disc(Show._at(q3, np.full(60, a)), w0*2.4, np.array(COL[q['core']])*3.0*(1-a/.9), 6)
        return (np.concatenate(V).astype(np.float32), np.concatenate(F).astype(np.int32), np.concatenate(C).astype(np.float32)) if V else None
# ------------------------------------------------------------------ greeting written with points of light
def letters(rows, D, gap=1.5):
    """rows: [(text, elevation of the line's middle in degrees, cap height in degrees, colour fn)]; returns points on a wall D metres away, seen from (x0, 0, z0)"""
    from PIL import Image, ImageDraw, ImageFont; out = []
    for txt, el, cap, x0, z0, cf in rows:
        H = D*np.tan(np.radians(cap)); px = 10.0; f = ImageFont.truetype(f'{Q.R_}/fonts/ZenMaruGothic-Black.ttf', 400); b = f.getbbox('H'); size = int(400*H*px/(b[3]-b[1])); f = ImageFont.truetype(f'{Q.R_}/fonts/ZenMaruGothic-Black.ttf', size); w = f.getlength(txt); im = Image.new('L', (int(w)+40, int(size*1.5))); ImageDraw.Draw(im).text((20, size*.75), txt, font=f, fill=255, anchor='lm'); a = np.asarray(im) > 128; ys, xs = np.where(a); y0, y1 = ys.min(), ys.max(); from scipy.ndimage import distance_transform_edt as edt; dt = edt(a); s = gap*px; P = []
        ym = (y0+y1)/2; nr = int((y1-y0)/(s*.866))+1
        for r in range(nr+1):
            yy = y0+(y1-y0)*r/nr; xx = np.arange((r % 2)*s/2, a.shape[1], s); k = np.array([dt[int(np.clip(yy, y0, y1)), int(min(q, a.shape[1]-1))] for q in xs[:0]]) if False else dt[int(round(np.clip(yy, y0+1, y1-1))), np.minimum(xx.astype(int), a.shape[1]-1)]; P += [(q, yy) for q, d_ in zip(xx, k) if d_ > s*.16]
        P = np.array(P); X = (P[:, 0]-(xs.min()+xs.max())/2)/px; Z = -(P[:, 1]-ym)/px; zc = z0+D*np.tan(np.radians(el)); u = (P[:, 0]-xs.min())/(xs.max()-xs.min()); out.append((np.stack([np.full(len(P), x0+D), -X, zc+Z], 1), cf(u, txt), u))
    return np.concatenate([a for a, _, _ in out]), np.concatenate([b for _, b, _ in out]), np.concatenate([c for _, _, c in out])
class Letters:
    """points fall out of the last bursts, swarm and settle into the words, then twinkle"""
    def __init__(s, rows, D, t0, src, gap=1.5, seed=4, dur=1.15, spread=.75): r = np.random.default_rng(seed); s.P, s.C, s.u = letters(rows, D, gap); n = len(s.P); k = r.integers(0, len(src), n); d = r.normal(0, 1, (n, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True); s.A = np.array(src, float)[k]+d*r.uniform(8, 46, (n, 1)); s.T = t0+s.u*spread+r.uniform(0, .22, n); s.dur = dur*r.uniform(.8, 1.15, n); s.ph = r.uniform(0, 6.28, n); s.sw = r.normal(0, 1, (n, 3))*9
    def mesh(s, t, cam, pxa):
        a = (t-s.T)/s.dur; k = a > -.25
        if not k.any(): return None
        a, P0, P1, C, ph, sw = np.clip(a[k], 0, 1), s.A[k], s.P[k], s.C[k], s.ph[k], s.sw[k]; e = (a*a*a*(a*(a*6-15)+10))[:, None]; P = P0*(1-e)+P1*e+sw*np.sin(np.pi*e)+np.array([0, 0, -7.0])*(1-e)*a[:, None]; pop = np.exp(-np.clip(t-s.T[k]-s.dur[k], 0, 9)/.16)*(a >= 1); b = np.clip((t-s.T[k])/.25+.3, 0, 1)*(.55+.45*e[:, 0])*(1+1.6*pop)*(1+.16*np.sin(t*9+ph)+.35*(np.sin(t*2.3+ph*3) > .985)); b = b*(1-np.clip((t-s.T[k]-s.dur[k]-.12)/.45, 0, 1)) if getattr(s, 'gone', False) else b; D = np.linalg.norm(P-np.asarray(cam), axis=1); r = D*pxa*(2.35+1.1*pop); q = Show([]); V, F_, C_ = [], [], []
        f = P-np.asarray(cam); f /= np.linalg.norm(f, axis=1, keepdims=True); x = np.cross(f, [0, 0, 1.0]); x /= np.linalg.norm(x, axis=1, keepdims=True); y = np.cross(x, f); th = np.arange(8)*np.pi/4; n = len(P); hot = np.concatenate([[1.0], np.full(8, .75), np.zeros(8)]); rad = np.concatenate([[0], np.full(8, .52), np.full(8, 1.25)]); th = np.concatenate([[0], th, th]); V = P[:, None]+(x[:, None]*(np.cos(th)*rad)[None, :, None]+y[:, None]*(np.sin(th)*rad)[None, :, None])*r[:, None, None]; col = (C*b[:, None])[:, None]*hot[None, :, None]; j = np.arange(8); j1 = (j+1) % 8; q = np.concatenate([np.stack([0*j, 1+j, 1+j1, 1+j1], 1), np.stack([1+j, 9+j, 9+j1, 1+j1], 1)]); return V.reshape(-1, 3).astype(np.float32), (np.arange(n)[:, None, None]*17+q[None]).reshape(-1, 4).astype(np.int32), col.reshape(-1, 3).astype(np.float32)
class Lettering(Letters):
    """the same swarm, but it settles on painted lettering (an RGBA picture) and hands over to it"""
    def __init__(s, path, centre, width, t0, src, n=2600, seed=4, dur=.85, spread=.60, order=None):
        from PIL import Image; from scipy.ndimage import distance_transform_edt as edt; im = Image.open(path).convert('RGBA'); w = 1426; im = im.resize((w, round(w*im.height/im.width)), Image.LANCZOS); a = np.asarray(im, np.float32)/255; H, W = a.shape[:2]; ok = a[..., 3] > .80; r = np.random.default_rng(seed); step = np.sqrt(ok.sum()/n); q = []
        for j in range(int(H/(step*.866))):
            y = (j+.5)*step*.866; x = np.arange((j % 2)*step/2+step/4, W, step); q.append(np.stack([x, np.full(len(x), y)], 1))
        q = np.concatenate(q)+r.uniform(-.22, .22, (sum(map(len, q)), 2))*step; i, j = np.clip(q[:, 1].astype(int), 0, H-1), np.clip(q[:, 0].astype(int), 0, W-1); k = ok[i, j]; q, i, j = q[k], i[k], j[k]; m = width/W; c = np.asarray(centre, float); s.P = np.stack([np.full(len(q), c[0]-1.0), c[1]-(q[:, 0]-W/2)*m, c[2]-(q[:, 1]-H/2)*m], 1); s.u = q[:, 0]/W if order is None else order(q[:, 0]/W, 1-q[:, 1]/H)
        c = a[i, j, :3]; s.C = np.where(c <= .04045, c/12.92, ((c+.055)/1.055)**2.4)*np.array([1.35, 1.0, .62]); n = len(s.P); k = r.integers(0, len(src), n); d = r.normal(0, 1, (n, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True); s.A = np.array(src, float)[k]+d*r.uniform(8, 46, (n, 1)); s.T = t0+s.u*spread+r.uniform(0, .20, n); s.dur = dur*r.uniform(.8, 1.15, n); s.ph = r.uniform(0, 6.28, n); s.sw = r.normal(0, 1, (n, 3))*9; s.gone = True
# ------------------------------------------------------------------ paper confetti
class Confetti:
    def __init__(s, box, n, t0, seed=2): r = np.random.default_rng(seed); s.n = n; s.box = box; s.p = np.stack([r.uniform(box[2*i], box[2*i+1], n) for i in range(3)], 1); s.v = r.uniform(.45, 1.05, n); s.ph = r.uniform(0, 6.28, (n, 3)); s.w = r.uniform(4, 11, n); s.ci = r.integers(0, 5, n); s.sz = r.uniform(.007, .014, n); s.t0 = t0
    def mesh(s, t):
        a = t-s.t0
        if a < 0: return None
        h = s.box[5]-s.box[4]; z = s.p[:, 2]+2.6*np.exp(-a/.5)*0-s.v*a; z = s.box[4]+(z-s.box[4]) % h; P = np.stack([s.p[:, 0]+.07*np.sin(a*2.1+s.ph[:, 0]), s.p[:, 1]+.09*np.sin(a*1.7+s.ph[:, 1]), z], 1); A, B = s.w*a+s.ph[:, 2], s.ph[:, 0]+a*1.3; u = np.stack([np.cos(B), np.sin(B), 0*A], 1); v = np.stack([-np.sin(B)*np.cos(A), np.cos(B)*np.cos(A), np.sin(A)], 1); k = s.sz[:, None]; V = np.stack([P-u*k-v*k*1.5, P+u*k-v*k*1.5, P+u*k+v*k*1.5, P-u*k+v*k*1.5], 1).reshape(-1, 3); vel = np.repeat(np.stack([0*z, 0*z, -s.v], 1), 4, 0); return V.astype(np.float32), np.arange(4*s.n).reshape(-1, 4), np.repeat(s.ci, 1), vel.astype(np.float32)
