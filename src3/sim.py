"""Secondary motion in world time: scarf cloth, water drops, antenna whip, puddle ripples."""
import numpy as np, sys, os, struct, time
sys.path.insert(0, os.path.dirname(__file__))
import anim as A, rig
from numba import njit
R_ = os.path.join(os.path.dirname(__file__), '..'); OUT = R_+'/cache/'
FR = np.arange(0, 243); TAU = np.array([A.tau_of(max(A.frame_t(f), 0)) + (min(A.frame_t(f), 0)*.97) for f in FR])
def pc2(path, P):
    """point cache 2: samples x points x 3"""
    with open(path, 'wb') as f: f.write(struct.pack('<12siiffi', b'POINTCACHE2\0', 1, P.shape[1], 0.0, 1.0, P.shape[0])); f.write(P.astype('<f4').tobytes())
# ------------------------------------------------------------------ scarf
NW, NL = 7, 40
@njit(cache=True)
def sell(x, y, z, a, b, c, n):
    ax, ay, az = abs(x)/a+1e-6, abs(y)/b+1e-6, abs(z)/c+1e-6; s = ax**n+ay**n+az**n; f = s**(1/n); g = f**(1-n); gx, gy, gz = g*ax**(n-1)/a, g*ay**(n-1)/b, g*az**(n-1)/c; l = np.sqrt(gx*gx+gy*gy+gz*gz)+1e-9
    return (f-1)/l, np.sign(x)*gx/l, np.sign(y)*gy/l, np.sign(z)*gz/l
@njit(cache=True)
def step(P, Q, pin, Pp, w, h, dt, Hm, Bm, wind, rest_l, rest_w, seed, g, it):
    n = P.shape[0]; V = (P-Q)/dt
    F = np.zeros_like(P); rho = .30       # kg/m2
    for i in range(h-1):
        for j in range(w-1):
            a, b, c, d = i*w+j, i*w+j+1, (i+1)*w+j+1, (i+1)*w+j; e1 = P[c]-P[a]; e2 = P[d]-P[b]; N = np.array([e1[1]*e2[2]-e1[2]*e2[1], e1[2]*e2[0]-e1[0]*e2[2], e1[0]*e2[1]-e1[1]*e2[0]]); ar = np.sqrt((N**2).sum())+1e-12; N /= ar; ar *= .5
            vc = (V[a]+V[b]+V[c]+V[d])*.25-wind[i]; vn = (vc*N).sum(); f = -.5*1.2*ar*(1.9*abs(vn)*vn*N+.05*np.sqrt((vc**2).sum())*vc)*.25
            for k in (a, b, c, d): F[k] += f
    m = rho*rest_l*rest_w; Q[:] = P; 
    for i in range(n):
        if pin[i] == 0: ac = F[i]/m; ac[2] -= g; P[i] = P[i]+V[i]*dt*.9985+ac*dt*dt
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
                        N = Mm[:3, :3]@np.array([gx, gy, gz]); P[i] += N*(.006-s); u = P[i]-Q[i]; un = (u*N).sum(); P[i] -= (u-un*N)*.12
def scarf(name, length, width, anchor, out_dir, seed, lean):
    rl, rw = length/(NL-1), width/(NW-1); an = np.array(anchor); od = rig.unit(np.array(out_dir)); sd = rig.unit(np.cross(od, [0, 0, 1.])); up = np.cross(sd, od); sd = sd*np.cos(lean)+up*np.sin(lean)
    j = (np.arange(NW)-(NW-1)/2)*rw
    def pins(M):
        """first rows are held in the knot, slightly gathered"""
        o = []
        for i in range(3): o.append(an+od*(i*rl*.9)+sd[None]*(j*(.55+.14*i))[:, None]+np.cross(sd, od)[None]*(.006*np.cos(j/rw*2.2))[:, None])
        q = np.concatenate(o); return q@M[:3, :3].T+M[:3, 3]
    def mats(tau): X = rig.solve(A.pose(tau)); return X['_head'], X['_body']
    t0 = TAU[0]-1.1; H, B = mats(TAU[0]); P = np.zeros((NL*NW, 3)); pp = pins(B); P[:3*NW] = pp
    for i in range(3, NL): P[i*NW:(i+1)*NW] = P[(i-1)*NW:i*NW]+B[:3, :3]@(od*rl*np.array([1, 1, .3]))
    Q = P.copy(); pin = np.zeros(NL*NW); pin[:3*NW] = 1; Pp = P.copy(); rec = []; dt = 1/900; rng = np.random.default_rng(seed); ph = rng.uniform(0, 6.28, (6, 3)); fq = np.array([.9, 1.7, 2.9, 4.3, 6.1, 8.7]); am = np.array([.7, .6, .5, .42, .30, .2])
    def wind(tau):
        i = np.arange(NL)[:, None]; w = np.zeros((NL, 3))
        for k in range(6): w += am[k]*np.sin(2*np.pi*fq[k]*tau+ph[k][None]-i*.16*(1+.4*k))
        return w*np.array([.55, 1.0, .75])+np.array([-.5, .35, .1])
    def advance(P, Q, t0, t1, vel=None):
        n = max(1, int(np.ceil((t1-t0)/dt))); H0, B0 = mats(t0); H1, B1 = mats(t1); d = (t1-t0)/n
        for k in range(n):
            u = (k+1)/n; Bm = B0*(1-u)+B1*u; Hm = H0*(1-u)+H1*u; Pp[:3*NW] = pins(Bm); step(P, Q, pin, Pp, NW, NL, d, Hm, Bm, wind(t0+d*(k+1)), rl, rw, seed, 9.8, 14)
        return P, Q
    # settle with a moving-air trick: hold the first pose and blow air at running speed
    H, B = mats(TAU[0]); Pp[:3*NW] = pins(B)
    for k in range(900): step(P, Q, pin, Pp, NW, NL, dt, H, B, wind(k*dt)+np.array([-3.3, 0, 0]), rl, rw, seed, 9.8, 14)
    Q = P-np.array([3.3, 0, 0])*dt; rec.append(P.copy())
    for a, b in zip(TAU[:-1], TAU[1:]):
        m = max(1, int(np.ceil((b-a)/.0105)))
        for k in range(m): Q_scale = (b-a)/m; P, Q = advance(P, Q, a+(b-a)*k/m, a+(b-a)*(k+1)/m)
        rec.append(P.copy())
    rec = np.array(rec); pc2(OUT+name+'.pc2', rec); k = np.arange(NL-1)[:, None]*NW+np.arange(NW-1)[None]; f = np.stack([k, k+1, k+NW+1, k+NW], -1).reshape(-1, 4); uv = np.stack([np.tile(np.arange(NW)/(NW-1), NL), np.repeat(np.arange(NL)/(NL-1), NW)], 1)
    np.savez(OUT+name+'.npz', v=rec[1], f=f, uv=uv[f].reshape(-1, 2)); L = np.linalg.norm(np.diff(rec.reshape(len(rec), NL, NW, 3)[:, :, 3], axis=1), axis=-1).sum(1); print(name, 'length min/max', L.min().round(3), L.max().round(3), 'target', length, 'finite', np.isfinite(rec).all()); return rec
# ------------------------------------------------------------------ antenna: damped 2d pendulum driven by head acceleration
def antenna():
    dt = 1/2000; T = np.arange(TAU[0], TAU[-1]+dt, dt); ks = np.arange(TAU[0]-.02, TAU[-1]+.03, .005); base = np.array([(rig.solve(A.pose(t))['_head']@np.array([-.035, .112, .42, 1]))[:3] for t in ks]); Rm = np.array([rig.solve(A.pose(t))['_head'][:3, :3] for t in ks])
    acc = np.gradient(np.gradient(base, ks, axis=0), ks, axis=0); k = np.exp(-.5*(np.arange(-6, 7)/2.2)**2); k /= k.sum(); acc = np.stack([np.convolve(acc[:, i], k, 'same') for i in range(3)], 1); a = np.zeros(2); v = np.zeros(2); w0 = 2*np.pi*5.2; z = .085; rec = np.zeros((len(T), 2)); idx = np.clip(((T-ks[0])/.005).astype(int), 0, len(ks)-2)
    for i in range(len(T)):
        R = Rm[idx[i]]; l = R.T@(-acc[idx[i]]-np.array([0, 0, 9.8])); f = np.array([l[0], l[1]])/.105*.62; f = np.clip(f, -330, 330); v += (f-w0*w0*a-2*z*w0*v)*dt; a = np.clip(a+v*dt, -.95, .95); rec[i] = a
    out = np.array([rec[np.argmin(np.abs(T-t))] for t in TAU]); np.save(OUT+'antenna.npy', out); print('antenna max tilt deg', np.degrees(np.abs(out).max(0)).round(1))
# ------------------------------------------------------------------ water: contact events, drops, ripples
ROOF = {'A': (-10, 0, A.ZA), 'B': (6, 12.12, A.ZB), 'C': (17.15, 27.15, A.ZC)}
def events():
    """(tau, x, y, strength)"""
    ev = []
    for q in A.STEPS:
        s = .55
        if abs(q[1]-A.T_D1) < .05: s = 1.5
        if q[1] >= A.T_D2-.01: s = 2.0
        if abs(q[5]-A.ZA-A.LEDGE_A) < .01 or abs(q[5]-A.ZB-A.PLINTH_B) < .01: s = .30
        ev.append((q[1], q[3]+.02, q[4], s, q[5]))
        if q[2] < 90 and s > .35: ev.append((q[2]-.02, q[3]+.09, q[4], s*.45, q[5]))
    return ev
def drops():
    rng = np.random.default_rng(8); D = []      # birth tau, p0, v0, radius, floor z, gravity
    def burst(t, c, n, vmin, vmax, el0, el1, z, fwd=(0, 0), ring=.075, rs=1.0, spread=.03, az=None):
        for _ in range(n):
            a = rng.uniform(0, 2*np.pi) if az is None else rng.normal(*az); e = np.radians(rng.uniform(el0, el1)); s = vmin+(vmax-vmin)*rng.random()**1.6; r = rs*(.0017+.0066*rng.random()**2.6); D.append((t+rng.random()**2*spread, (c[0]+np.cos(a)*ring*1.25+.03, c[1]+np.sin(a)*ring, z+.008), (np.cos(a)*np.cos(e)*s+fwd[0], np.sin(a)*np.cos(e)*s+fwd[1], np.sin(e)*s), r, z))
    for t, x, y, s, z in events():
        if t < TAU[0]-.3 or t > 7: continue
        if s < .35: burst(t, (x, y), 14, .4, 1.3, 15, 60, z, (.3, 0), rs=.8); continue
        if t >= A.T_D2-.01: burst(t, (x, y), 300, .7, 3.4, 14, 66, z, (.7, 0), .10, 1.25, .06); burst(t+.01, (x, y), 170, 1.5, 4.0, 22, 52, z, (.7, 0), .10, .75, .05)
        elif s > 1.2: burst(t, (x, y), 260, .7, 3.2, 14, 68, z, (.6, 0), .10, 1.25, .06); burst(t+.01, (x, y), 150, 1.5, 3.8, 22, 54, z, (.6, 0), .10, .75, .05)
        else: burst(t, (x, y), int(170*s), .4, 2.4, 14, 66, z, (.45, 0), .075, 1.0, .035)
    for t in np.linspace(A.T_D2+.02, A.T_D2+.42, 34):     # spray thrown forward while sliding
        k = 1-(t-A.T_D2)/.45
        for f, q in (('L', A.STEPS[-2]), ('R', A.STEPS[-1])): burst(t, (q[3]+A.SKID(t)+.10, q[4]), int(2+9*k), .5, .6+2.4*k, 14, 52, q[5], (1.7*k, 0), .06, 1.0, .02, az=(0, .75))
    for f in 'LR':                                       # water shed by the boots while airborne
        for (a, b, n) in ((A.T_L1, A.T_L1+.55, 46), (A.T_L2, A.T_L2+.7, 30)):
            for _ in range(n):
                t = a+(b-a)*rng.random()**1.7; X = rig.solve(A.pose(t)); X2 = rig.solve(A.pose(t+.004)); o = np.array([rng.uniform(-.08, .12), rng.uniform(-.05, .05), -.075, 1]); p = (X['boot.'+f]@o)[:3]; v = ((X2['boot.'+f]@o)[:3]-p)/.004; D.append((t, tuple(p), tuple(v*.92+rng.normal(0, .16, 3)), .0012+.0040*rng.random()**2.6, -40))
    for _ in range(46):                                  # last beads falling from the wires overhead
        t = rng.uniform(A.T_L1-.35, A.T_D1); D.append((t, (rng.uniform(-.8, 7.0), rng.uniform(-2.4, 2.6), 4.4), (rng.normal(0, .05), rng.normal(0, .05), -rng.uniform(.2, 1.2)), .0014+.0028*rng.random()**2, -40))
    import bmesh_free as bf
    sv, sf = bf.ico(1); n = len(D); nv = len(sv); P = np.zeros((len(FR), n*nv, 3), np.float32); g = 9.8
    for i, (t0, p, v, r, z) in enumerate(D):
        p, v = np.array(p), np.array(v)
        tt = TAU-t0; u = np.maximum(tt, 0); q = p+v*u[:, None]*(1/(1+.10*u))[:, None]-np.array([0, 0, .5*g])*u[:, None]**2; vel = v-np.array([0, 0, g])*u[:, None]; sp = np.linalg.norm(vel, axis=1)
        hit = (q[:, 2] < z+.002)&(tt > .02); alive = (tt >= 0)&(~np.maximum.accumulate(hit)); last = np.where(alive)[0]
        for k in range(len(FR)):
            if not alive[k]:
                kk = 0 if not len(last) else (last[0] if k < last[0] else last[-1]); P[k, i*nv:(i+1)*nv] = q[kk] if len(last) else (0, 0, -60); continue
            d = vel[k]/max(sp[k], 1e-6); st = 1+min(.9, .16*sp[k])*(r > .0022)+.12*np.sin(tt[k]*60+i); s = sv*r; along = (s@d)[:, None]*d; P[k, i*nv:(i+1)*nv] = q[k]+(s-along)/np.sqrt(st)+along*st
    pc2(OUT+'drops.pc2', P); np.savez(OUT+'drops.npz', v=P[1], f=(np.arange(n)[:, None, None]*nv+sf[None]).reshape(-1, 3), n=n); print('drops', n, 'verts', P.shape)
def ripples():
    """per frame height maps in millimetres for each roof"""
    rng = np.random.default_rng(5); N = 1024; S = 10.0; ev = {k: [] for k in ROOF}
    for t, x, y, s, z in events():
        for k, (x0, x1, zz) in ROOF.items():
            if x0 <= x <= x1 and abs(z-zz) < .02: ev[k].append((t, x, y, s*2.6, 1.0))
    for t in np.linspace(A.T_D2+.04, A.T_D2+.45, 9): ev['C'].append((t, 17.95+A.SKID(t)+.1, rng.uniform(-.15, .12), 1.6, 1.0))
    for k, (x0, x1, zz) in ROOF.items():               # stray drips from cables
        for _ in range(70): ev[k].append((rng.uniform(-1.2, 8.0), rng.uniform(x0+.3, min(x1, x0+9)-.3), rng.uniform(-4.2, 4.0), rng.uniform(.18, .5), .55))
    px = S/N; yy, xx = np.mgrid[0:N, 0:N].astype(np.float32); out = {}
    for k, (x0, x1, zz) in ROOF.items():
        H = np.zeros((len(FR), N, N), np.float16)
        for fi, tau in enumerate(TAU):
            h = np.zeros((N, N), np.float32)
            for t, x, y, s, sc in ev[k]:
                a = tau-t
                if a < 0 or a > 1.9: continue
                R = .05+.62*a; i0, i1 = [int(np.clip((q-x0)/px, 0, N)) for q in (x-R-.35, x+R+.35)]; j0, j1 = [int(np.clip((q+5.2)/px, 0, N)) for q in (y-R-.35, y+R+.35)]
                if i1 <= i0 or j1 <= j0: continue
                d = np.hypot(x0+(xx[j0:j1, i0:i1]+.5)*px-x, -5.2+(yy[j0:j1, i0:i1]+.5)*px-y); lam = .055*sc+.030+.035*a; w = np.sin(2*np.pi*(d-R)/lam)*np.exp(-((d-R*.78)/(.05+.20*a))**2)*np.exp(-a*2.4)/(1+2.2*d); h[j0:j1, i0:i1] += w*s*1.15
            H[fi] = h
        np.save(OUT+f'ripple_{k}.npy', H); out[k] = float(np.abs(H).max())
    print('ripple peak mm', out)
if __name__ == '__main__':
    j = sys.argv[1]; t = time.time()
    if j == 'scarf1': scarf('scarf1', .56, .085, (-.098, .040, .318), (-.92, .38, .06), 3, np.radians(42))
    if j == 'scarf2': scarf('scarf2', .43, .080, (-.100, .012, .308), (-.90, -.40, .02), 11, np.radians(-48))
    if j == 'antenna': antenna()
    if j == 'drops': drops()
    if j == 'ripples': ripples()
    print(j, round(time.time()-t, 1), 's')
