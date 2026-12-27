"""Mesh builder and prop library. Everything is plain numpy until bake()."""
import numpy as np, sys, os
sys.path.insert(0, os.path.dirname(__file__))
Z3 = np.zeros(3)
def unit(v): v = np.asarray(v, float); return v/max(np.linalg.norm(v), 1e-9)
def Tm(p): m = np.eye(4); m[:3, 3] = p; return m
def Rzm(a): c, s = np.cos(a), np.sin(a); m = np.eye(4); m[:2, :2] = [[c, -s], [s, c]]; return m
def Rym(a): c, s = np.cos(a), np.sin(a); m = np.eye(4); m[0, 0] = c; m[0, 2] = s; m[2, 0] = -s; m[2, 2] = c; return m
def Rxm(a): c, s = np.cos(a), np.sin(a); m = np.eye(4); m[1:3, 1:3] = [[c, -s], [s, c]]; return m
def basis(o, x, y, z): m = np.eye(4); m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, y, z, o; return m

class MB:
    def __init__(s): s.V, s.F, s.UV, s.MI, s.SM, s.GL, s.RN = [], [], [], [], [], [], []; s.nv = 0; s.mats = []
    def mi(s, m):
        if m not in s.mats: s.mats.append(m)
        return s.mats.index(m)
    def tri(s, v, f, mat, uv=None, smooth=False, glow=0.0, rnd=0.0):
        """f: (n,3) indices; uv: (n,3,2)"""
        v = np.asarray(v, np.float32).reshape(-1, 3); f = np.asarray(f, np.int32).reshape(-1, 3)
        s.V.append(v); s.F.append(f+s.nv); s.nv += len(v)
        s.UV.append(np.zeros((len(f), 3, 2), np.float32) if uv is None else np.asarray(uv, np.float32).reshape(-1, 3, 2))
        s.MI.append(np.full(len(f), s.mi(mat), np.int32)); s.SM.append(np.full(len(f), smooth))
        s.GL.append(np.full(len(f), glow, np.float32)); s.RN.append(np.full(len(f), rnd, np.float32))
    def quads(s, v, q, mat, uv=None, **k):
        q = np.asarray(q, np.int32).reshape(-1, 4); f = np.stack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]], 1).reshape(-1, 3)
        if uv is not None: uv = np.asarray(uv, np.float32).reshape(-1, 4, 2); uv = np.stack([uv[:, [0, 1, 2]], uv[:, [0, 2, 3]]], 1).reshape(-1, 3, 2)
        s.tri(v, f, mat, uv, **k)
    def quad(s, a, b, c, d, mat, uvr=None, **k):
        """corners counter-clockwise from the front; uvr=(u0,v0,u1,v1)"""
        uv = None if uvr is None else [[(uvr[0], uvr[1]), (uvr[2], uvr[1]), (uvr[2], uvr[3]), (uvr[0], uvr[3])]]
        s.quads([a, b, c, d], [[0, 1, 2, 3]], mat, uv, **k)
    BQ = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
    def box(s, lo, hi, mat, M=None, **k):
        lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
        v = np.array([(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)
        if M is not None: v = v@M[:3, :3].T+M[:3, 3]
        s.quads(v, s.BQ, mat, **k)
    def cbox(s, lo, hi, mat, ch=0.01, M=None, **k):
        """box with chamfered edges, so it catches highlights"""
        lo, hi = np.array(lo, float), np.array(hi, float); c, h = (lo+hi)/2, (hi-lo)/2; ch = min(ch, h.min()*.9)
        v = []; idx = {}
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    S = np.array([sx, sy, sz])
                    for a in range(3):
                        p = h-ch; p = p.copy(); p[a] = h[a]; idx[(sx, sy, sz, a)] = len(v); v.append(c+S*p)
        q = []; t = []
        for a in range(3):
            b, d = (a+1) % 3, (a+2) % 3
            for sg in (-1, 1):
                r = []
                for sb, sd in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    S = [0]*3; S[a], S[b], S[d] = sg, sb, sd; r.append(idx[(*S, a)])
                q.append(r if sg > 0 else r[::-1])
        for a in range(3):                     # edges running along a
            b, d = (a+1) % 3, (a+2) % 3
            for sb in (-1, 1):
                for sd in (-1, 1):
                    S0 = [0]*3; S0[a], S0[b], S0[d] = -1, sb, sd; S1 = list(S0); S1[a] = 1
                    r = [idx[(*S0, b)], idx[(*S1, b)], idx[(*S1, d)], idx[(*S0, d)]]; q.append(r if sb*sd < 0 else r[::-1])
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    r = [idx[(sx, sy, sz, a)] for a in range(3)]; t.append(r if sx*sy*sz > 0 else r[::-1])
        v = np.array(v)
        if M is not None: v = v@M[:3, :3].T+M[:3, 3]
        f = np.array(q); f = np.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]], np.array(t)]); s.tri(v, f, mat, **k)
    def cyl(s, p0, p1, r0, mat, r1=None, seg=12, caps=True, smooth=True, **k):
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float); r1 = r0 if r1 is None else r1; z = unit(p1-p0); x = unit(np.cross(z, [0, 0, 1.] if abs(z[2]) < .9 else [1., 0, 0])); y = np.cross(z, x)
        a = np.arange(seg)*2*np.pi/seg; c = np.cos(a)[:, None]*x+np.sin(a)[:, None]*y; v = np.concatenate([p0+c*r0, p1+c*r1]); i = np.arange(seg); j = (i+1) % seg
        s.quads(v, np.stack([i, j, j+seg, i+seg], 1), mat, smooth=smooth, **k)
        if caps:
            for p, r, f in ((p0, r0, -1), (p1, r1, 1)):
                if r > 1e-5: s.tri(np.concatenate([p+c*r, [p]]), np.stack([i, j, np.full(seg, seg)], 1)[:, ::f], mat, **k)
    def tube(s, pts, r, mat, seg=8, closed=False, **k):
        P = np.asarray(pts, float); n = len(P); T = np.gradient(P, axis=0) if not closed else np.roll(P, -1, 0)-np.roll(P, 1, 0); T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
        x = unit(np.cross(T[0], [0, 0, 1.] if abs(T[0][2]) < .9 else [1., 0, 0])); X = []
        for t in T: x = unit(x-t*(x@t)); X.append(x)
        X = np.array(X); Y = np.cross(T, X); a = np.arange(seg)*2*np.pi/seg; r = np.broadcast_to(np.asarray(r, float), (n,))
        v = (P[:, None]+(np.cos(a)[None, :, None]*X[:, None]+np.sin(a)[None, :, None]*Y[:, None])*r[:, None, None]).reshape(-1, 3)
        m = n if closed else n-1; i = np.arange(m)[:, None]*seg; j = ((np.arange(m)+1) % n)[:, None]*seg; k0 = np.arange(seg)[None]; k1 = (k0+1) % seg
        s.quads(v, np.stack([i+k0, i+k1, j+k1, j+k0], -1).reshape(-1, 4), mat, smooth=True, **k)
    def lathe(s, prof, mat, M=None, seg=24, smooth=True, **k):
        p = np.asarray(prof, float); a = np.arange(seg)*2*np.pi/seg; v = np.stack([p[:, None, 0]*np.cos(a), p[:, None, 0]*np.sin(a), np.broadcast_to(p[:, None, 1], (len(p), seg))], -1).reshape(-1, 3)
        if M is not None: v = v@M[:3, :3].T+M[:3, 3]
        i = np.arange(len(p)-1)[:, None]*seg; k0 = np.arange(seg)[None]; k1 = (k0+1) % seg
        s.quads(v, np.stack([i+k0, i+k1, i+seg+k1, i+seg+k0], -1).reshape(-1, 4), mat, smooth=smooth, **k)
    def merge(s, o, M=np.eye(4)):
        mp = [s.mi(m) for m in o.mats]; fl = np.linalg.det(M[:3, :3]) < 0
        for v, f, uv, mi, sm, gl, rn in zip(o.V, o.F, o.UV, o.MI, o.SM, o.GL, o.RN):
            s.V.append((v@M[:3, :3].T+M[:3, 3]).astype(np.float32)); s.F.append((f[:, ::-1] if fl else f)+s.nv); s.UV.append(uv[:, ::-1] if fl else uv)
            s.MI.append(np.array(mp, np.int32)[mi]); s.SM.append(sm); s.GL.append(gl); s.RN.append(rn)
        s.nv += o.nv
    def bake(s, name, MATS, coll=None):
        import bl
        V, F = np.concatenate(s.V), np.concatenate(s.F)
        me = bl.np_mesh(name, V, F, uv=np.concatenate(s.UV).reshape(-1, 2), mat_idx=np.concatenate(s.MI), mats=[MATS[m] for m in s.mats], attrs=dict(glow=np.concatenate(s.GL), rnd=np.concatenate(s.RN)))
        me.polygons.foreach_set('use_smooth', np.concatenate(s.SM)); return bl.obj(name, me, coll)

# ------------------------------------------------------------------ props (origin on the floor, front faces +x)
def grille(b, c, r, mat, n=7, rad=6, ax='x', depth=.0):
    """fan guard: concentric wire rings and spokes in the plane x=c.x"""
    a = np.linspace(0, 2*np.pi, 29)[:-1]
    for i in range(n):
        q = r*(i+1)/n; b.tube(np.stack([np.full(28, c[0]), c[1]+q*np.cos(a), c[2]+q*np.sin(a)], 1), .0035, mat, seg=4, closed=True)
    for i in range(rad):
        t = i*np.pi/rad; d = np.array([0, np.cos(t), np.sin(t)])*r; b.cyl(np.array(c)-d, np.array(c)+d, .0035, mat, seg=4, caps=False)
def fan(b, c, r, mat, blades=5, ang=0.0, ax=0):
    for i in range(blades):
        t0 = ang+i*2*np.pi/blades; p = []
        for u in np.linspace(.18, 1, 5):
            for w in (-.5, .5):
                t = t0+w*.85*(.55+.45*u); q = np.array([w*.10*r*1.6, u*r*np.cos(t), u*r*np.sin(t)]); p.append(np.array(c)+(q if ax == 0 else q[[1, 2, 0]]))
        k = np.arange(4)*2; b.quads(p, np.stack([k, k+1, k+3, k+2], 1), mat)
    d = np.array([.03, 0, 0]) if ax == 0 else np.array([0, 0, .03]); b.cyl(np.array(c)-d, np.array(c)+d, r*.2, mat, seg=12)
def ac_unit(rng, w=.86, d=.33, h=.62):
    b = MB(); b.cbox((-d/2, -w/2, .07), (d/2, w/2, .07+h), 'ac', .012); x = d/2; cy = -w*.14
    a = np.linspace(0, 2*np.pi, 33); r = h*.40; b.quads(np.concatenate([np.stack([np.full(33, x+.002), cy+r*1.04*np.cos(a), .07+h/2+r*1.04*np.sin(a)], 1), np.stack([np.full(33, x-.09), cy+r*np.cos(a), .07+h/2+r*np.sin(a)], 1)]), [[i, i+1, i+34, i+33] for i in range(32)], 'dark')
    b.lathe([(0, 0), (r*1.0, 0)], 'black', Tm((x+.0025, cy, .07+h/2))@Rym(np.pi/2), 32); fan(b, (x+.006, cy, .07+h/2), r*.92, 'dark', ang=rng.random()*6); grille(b, (x+.022, cy, .07+h/2), r, 'metal_g')
    for i in range(9): b.box((x, w*.30, .07+h*.12+i*h*.085), (x+.008, w*.46, .07+h*.12+i*h*.085+.012), 'ac')
    for y in (-w*.38, w*.38): b.box((-d/2-.01, y-.025, 0), (d/2+.01, y+.025, .07), 'metal_d')
    b.box((x+.001, w*.31, .07+h*.93), (x+.003, w*.44, .07+h*.965), 'cream_p')
    for k in range(2): b.tube([(-.02+k*.05, w/2, .22), (-.02+k*.05, w/2+.07, .20), (-.02+k*.05, w/2+.10, .10), (-.02+k*.05, w/2+.12, .02), (-.12+k*.05, w/2+.16, .015)], .018-.005*k, 'foam', seg=6)
    return b
def hvac_big(rng, at=None):
    b = MB(); b.cbox((-1.1, -.68, .16), (1.1, .68, 1.24), 'ac', .02)
    for x in (-1.0, 0, 1.0): b.box((x-.05, -.66, 0), (x+.05, .66, .16), 'metal_d')
    for i in (-1, 1):
        b.lathe([(.50, 1.24), (.50, 1.40), (.47, 1.42), (.46, 1.26), (0, 1.25)], 'dark', Tm((i*.54, 0, 0)), 36); 
        if at is None: fan(b, (i*.54, 0, 1.34), .44, 'dark', 4, rng.random()*6, ax=2)
        else: q = MB(); fan(q, (0, 0, 0), .44, 'metal_d', 4, 0, ax=2); SPIN.append((q, at@Tm((i*.54, 0, 1.34)), 'z', 2.3+.4*i))
        g = MB(); grille(g, (0, 0, 0), .49, 'metal_g', 8, 6); b.merge(g, Tm((i*.54, 0, 1.43))@Rym(np.pi/2))
    for sy in (-1, 1):
        for i in range(15): b.box((-1.0, sy*.68, .28+i*.058), (.35, sy*(.695), .28+i*.058+.026), 'ac')
        b.box((.48, sy*.68, .30), (.96, sy*.692, 1.10), 'ac'); b.box((.52, sy*.692, .74), (.56, sy*.72, .84), 'metal_g')
    for i in range(14): b.box((1.1, -.58, .30+i*.058), (1.115, .58, .30+i*.058+.026), 'ac')
    return b
def tank(rng, r=.62, h=1.35, leg=1.05):
    b = MB(); p = [(0, leg)]+[(r, leg)]
    z = leg
    for i in range(7): z0 = leg+h*i/7; p += [(r, z0+.02), (r+.018, z0+.05), (r+.018, z0+.09), (r, z0+.12)]
    p += [(r, leg+h), (r*.97, leg+h+.03), (r*.30, leg+h+.20), (r*.30, leg+h+.25), (0, leg+h+.26)]; b.lathe(p, 'steel', seg=48)
    q = r*.74
    for sx in (-1, 1):
        for sy in (-1, 1): b.box((sx*q-.03, sy*q-.03, 0), (sx*q+.03, sy*q+.03, leg), 'metal_d'); b.box((sx*q-.08, sy*q-.08, 0), (sx*q+.08, sy*q+.08, .015), 'metal_d')
    for k in range(4):
        a, c = [(-q, -q), (q, -q), (q, q), (-q, q)][k], [(q, -q), (q, q), (-q, q), (-q, -q)][k]
        b.cyl((*a, .10), (*c, leg-.08), .014, 'metal_d', seg=6); b.cyl((*c, .10), (*a, leg-.08), .014, 'metal_d', seg=6); b.box(np.minimum((*a, leg-.06), (*c, leg-.06))-[.03, .03, 0], np.maximum((*a, leg), (*c, leg))+[.03, .03, 0], 'metal_d')
    b.tube([(r*.5, 0, leg), (r*.5, 0, leg-.25), (r*.5+.1, 0, leg-.35), (r+.25, 0, leg-.36), (r+.32, 0, leg-.45), (r+.32, 0, .05)], .030, 'pipe', 8)
    for y in (-.16, .16): b.cyl((r+.05, y, 0), (r+.05, y, leg+h+.1), .012, 'metal_g', seg=6)
    for i in range(9): b.cyl((r+.05, -.16, .2+i*.26), (r+.05, .16, .2+i*.26), .009, 'metal_g', seg=6)
    return b
SPIN = []                                        # (mesh builder, matrix, axis, turns per second)
def turbine(rng, r=.20, leg=.38, at=None):
    b0 = MB(); b0.cyl((0, 0, 0), (0, 0, leg), r*.72, 'metal_g', seg=20); b0.lathe([(r*1.25, 0), (r*1.25, .02), (r*.74, .05)], 'metal_g', seg=20)
    n = 18; b = MB() if at is not None else b0
    for i in range(n):
        t = np.linspace(.10, np.pi-.25, 9); a = i*2*np.pi/n; v = []
        for q in t:
            for o, k in ((0, 1.0), (.26, .86)): v.append((r*1.22*np.sin(q)*k*np.cos(a+o), r*1.22*np.sin(q)*k*np.sin(a+o), leg+.17+r*1.02*np.cos(np.pi-q)))
        j = np.arange(8)*2; b.quads(v, np.stack([j, j+1, j+3, j+2], 1), 'steel', smooth=True)
    b.lathe([(r*.42, leg+.34), (r*.38, leg+.37), (0, leg+.375)], 'steel', seg=20)
    if at is not None: SPIN.append((b, at, 'z', rng.uniform(.5, .9)))
    return b0
def goose(h=.7, r=.055):
    b = MB(); a = np.linspace(0, np.pi, 10); b.tube([(0, 0, 0), (0, 0, h)]+[(r*2.2-r*2.2*np.cos(t), 0, h+r*2.2*np.sin(t)) for t in a[1:]]+[(r*4.4, 0, h-.10)], r, 'pipe', 12); b.cyl((0, 0, 0), (0, 0, .05), r*1.7, 'pipe', seg=14); return b
def dish(r=.42):
    b = MB(); t = np.linspace(0, 1, 9); M = Tm((0, 0, .85))@Rym(1.05); b.lathe([(r*q, r*.42*q*q) for q in t], 'ac', M, 32); b.lathe([(r*q, r*.42*q*q-.012) for q in t[::-1]], 'ac', M, 32)
    f = (M@np.array([0, 0, r*.95, 1]))[:3]
    for a in (0, 2.1, 4.2): b.cyl((M@np.array([r*.96*np.cos(a), r*.96*np.sin(a), r*.40, 1]))[:3], f, .007, 'metal_d', seg=5)
    b.cyl(f, f-unit(f-M[:3, 3])*.09, .028, 'metal_d', seg=10); b.cyl((0, 0, 0), (0, 0, .85), .024, 'metal_g', seg=8); b.box((-.12, -.12, 0), (.12, .12, .02), 'metal_d'); return b
def yagi(h=2.6):
    b = MB(); b.cyl((0, 0, 0), (0, 0, h), .018, 'metal_g', seg=8)
    for z, L_, k in ((h-.12, 1.1, 9), (h-.75, .8, 6)):
        b.cyl((-L_/2, 0, z), (L_/2, 0, z), .010, 'metal_g', seg=6)
        for i in range(k): x = -L_/2+L_*i/(k-1); w = .42-.022*i; b.cyl((x, -w/2, z), (x, w/2, z), .006, 'metal_g', seg=5)
    for a in (0, 2.1, 4.2): b.cyl((0, 0, h*.62), (np.cos(a)*.9, np.sin(a)*.9, 0), .004, 'cable', seg=4)
    return b
def planter(rng, w=.7, d=.28, h=.26, leafy=46, lh=.5):
    b = MB(); b.cbox((-d/2, -w/2, 0), (d/2, w/2, h), rng.choice(['cream_p', 'wood', 'teal_p']), .012); b.box((-d/2+.02, -w/2+.02, h-.03), (d/2-.02, w/2-.02, h-.02), 'soil'); leaves(b, rng, (0, 0, h-.03), (d*.32, w*.42), leafy, lh); return b
def leaves(b, rng, c, spread, n, L_):
    for _ in range(n):
        o = np.array(c)+[rng.uniform(-1, 1)*spread[0], rng.uniform(-1, 1)*spread[1], 0]; a = rng.uniform(0, 2*np.pi); l = L_*rng.uniform(.55, 1.15); bend = rng.uniform(.5, 1.7); w = l*rng.uniform(.10, .20); d = np.array([np.cos(a), np.sin(a), 0]); s = np.array([-np.sin(a), np.cos(a), 0]); p = []
        for u in np.linspace(0, 1, 6):
            q = u*bend; pos = o+d*(l*(1-np.cos(q))/bend)+np.array([0, 0, l*np.sin(q)/bend]); ww = w*np.sin(np.pi*min(1, u*.92+.08))**.8; p += [pos-s*ww, pos+s*ww]
        k = np.arange(5)*2; b.quads(p, np.stack([k, k+1, k+3, k+2], 1), 'leaf', smooth=True, rnd=rng.random())
def stool(col='red_p'):
    b = MB(); b.lathe([(0, .40), (.13, .40), (.15, .385), (.15, .36)], col, seg=20)
    for a in np.arange(4)*np.pi/2+.4: b.cyl((np.cos(a)*.12, np.sin(a)*.12, .38), (np.cos(a)*.17, np.sin(a)*.17, 0), .016, col, seg=6)
    b.lathe([(.158, .16), (.158, .18), (.148, .18)], col, seg=20); return b
def bucket(col='blue_p'):
    b = MB(); b.lathe([(0, .01), (.10, .01), (.135, .24), (.145, .245), (.145, .255), (.128, .25), (.095, .02), (0, .02)], col, seg=24); a = np.linspace(0, np.pi, 12); b.tube(np.stack([.14*np.cos(a), .05*np.sin(a)+.03, .245-.09*np.sin(a)], 1), .004, 'metal_g', 5); return b
def crate(rng, s=(.5, .36, .28), col='blue_p'):
    b = MB(); w, d, h = s; b.box((-w/2, -d/2, 0), (w/2, d/2, .015), col)
    for i in range(4):
        z = .02+i*h/4
        for y in (-d/2, d/2): b.box((-w/2, y-.008, z), (w/2, y+.008, z+h/4*.62), col)
        for x in (-w/2, w/2): b.box((x-.008, -d/2, z), (x+.008, d/2, z+h/4*.62), col)
    for x in (-w/2, w/2):
        for y in (-d/2, d/2): b.box((x-.018, y-.018, 0), (x+.018, y+.018, h), col)
    return b
def rail(p0, p1, h=.92, mat='metal_g', step=1.1):
    b = MB(); p0, p1 = np.array(p0, float), np.array(p1, float); L_ = np.linalg.norm(p1-p0); n = max(1, round(L_/step))
    for z in (h, h*.52): b.cyl(p0+[0, 0, z], p1+[0, 0, z], .021, mat, seg=10)
    for i in range(n+1): q = p0+(p1-p0)*i/n; b.cyl(q, q+[0, 0, h], .021, mat, seg=10); b.cyl(q, q+[0, 0, .012], .05, mat, seg=10)
    return b
def duct(p0, p1, w=.42, h=.34, leg=.16, sec=.95):
    b = MB(); p0, p1 = np.array(p0, float), np.array(p1, float); L_ = np.linalg.norm(p1-p0); M = basis(p0, unit(p1-p0), np.cross([0, 0, 1.], unit(p1-p0)), [0, 0, 1.]); n = max(1, round(L_/sec))
    for i in range(n):
        a, c = L_*i/n, L_*(i+1)/n; b.cbox((a+.01, -w/2, leg), (c-.01, w/2, leg+h), 'metal_g', .008, M); b.box((a-.012, -w/2-.02, leg-.02), (a+.012, w/2+.02, leg+h+.02), 'metal_g', M); 
        b.box((a+.2, -w/2+.02, 0), (a+.24, w/2-.02, leg), 'metal_d', M)
        v = np.array([(a+.03, -w/2+.02, leg+h+.001), (c-.03, -w/2+.02, leg+h+.001), (c-.03, w/2-.02, leg+h+.001), (a+.03, w/2-.02, leg+h+.001), ((a+c)/2, 0, leg+h+.016)]); b.tri(v@M[:3, :3].T+M[:3, 3], [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]], 'metal_g')
    return b
def wire(p0, p1, sag, r=.008, mat='cable', n=24, bulbs=0, glow=16, bm='bulb', fine=False):
    b = MB(); p0, p1 = np.array(p0, float), np.array(p1, float); u = np.linspace(0, 1, n); P = p0+(p1-p0)*u[:, None]; P[:, 2] -= sag*4*u*(1-u); b.tube(P, r, mat, 16 if fine else 5)
    for i in range(bulbs):
        q = (i+.5)/bulbs; p = p0+(p1-p0)*q-np.array([0, 0, sag*4*q*(1-q)]); b.cyl(p, p-[0, 0, .055], .013, 'black', seg=8)
        t = np.linspace(0, np.pi, 26 if fine else 8); b.lathe([(.034*np.sin(a)*(1-.08*min(max((a-1.5)/.8, 0), 1) if fine else 1 if a < 1.9 else .92), -.095+.040*np.cos(a)) for a in t[::-1]], bm, Tm(p), 40 if fine else 14, glow=glow)
    return b
def spot_lamp(col='bulb', glow=30):
    b = MB(); b.box((0, -.05, -.05), (.02, .05, .05), 'metal_d'); b.tube([(0, 0, 0), (.16, 0, .05), (.24, 0, .03), (.27, 0, -.02)], .010, 'metal_d', 6); b.lathe([(.02, .01), (.03, -.01), (.10, -.07), (.105, -.075), (.095, -.072), (.02, -.02)], 'metal_d', Tm((.27, 0, 0)), 20); b.lathe([(0, -.078), (.030, -.062), (.034, -.040), (.02, -.02)], col, Tm((.27, 0, 0)), 14, glow=glow); return b
