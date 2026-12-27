"""Procedural maps: lit window interiors, wet roof surfaces with puddles, night sky after rain, far tower facades."""
import numpy as np, os, sys, cv2
R = os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, os.path.dirname(__file__))
import exrio
def fnoise(n, beta, seed, lo=1, hi=None, tile=True):
    """periodic 1/f^beta noise in [-1,1] with band limits in cycles per image"""
    r = np.random.default_rng(seed); w = r.standard_normal((n, n)).astype(np.float32)
    f = np.fft.rfft2(w); ky = np.fft.fftfreq(n)[:, None]*n; kx = np.fft.rfftfreq(n)[None]*n; k = np.hypot(kx, ky); k[0, 0] = 1
    a = k**(-beta/2); a[k < lo] = 0
    if hi: a = a*np.exp(-(k/hi)**4)
    o = np.fft.irfft2(f*a, s=(n, n)).astype(np.float32); return o/(o.std()*2.6)
def ss(x, a, b): x = np.clip((x-a)/(b-a), 0, 1); return x*x*(3-2*x)
def lin(h): c = np.array([int(h[i:i+2], 16)/255 for i in (1, 3, 5)], np.float32); return np.where(c <= .04045, c/12.92, ((c+.055)/1.055)**2.4)

def windows(N=256, G=8, seed=3):
    r = np.random.default_rng(seed); A = np.zeros((N*G, N*G, 3), np.float32); y, x = np.mgrid[0:N, 0:N].astype(np.float32)/N
    warm = [(1, .62, .28), (1, .70, .38), (1, .55, .20), (1, .78, .50)]; cool = [(.72, .92, 1), (.80, 1, .92), (.62, .82, 1)]; neon = [(1, .25, .62), (.25, .85, 1), (.55, .35, 1), (1, .30, .20)]
    for i in range(G*G):
        kind = r.choice(['warm', 'cool', 'neon'], p=[.60, .27, .13]); pal = dict(warm=warm, cool=cool, neon=neon)[kind]; L = np.array(pal[r.integers(len(pal))], np.float32)
        wall = np.array([.75, .70, .62], np.float32)*(.6+.4*r.random(3))
        lx, ly = r.uniform(.25, .75), r.uniform(.08, .25); d = np.hypot((x-lx)*1.1, y-ly)
        lum = .16+.95*np.exp(-(d/.42)**2)+.8*np.exp(-(d/.07)**2)
        # room box: ceiling, side walls, floor get their own brightness
        m = .16; ce = y < m*np.minimum(1, 1); sidel = x < m*.9; sider = x > 1-m*.9; fl = y > 1-m*.8
        im = lum[..., None]*wall*L; im[ce] *= 1.25; im[sidel] *= .62; im[sider] *= .72; im[fl] *= .40
        for _ in range(r.integers(1, 5)):          # furniture silhouettes
            w, h = r.uniform(.10, .34), r.uniform(.15, .55); x0 = r.uniform(0, 1-w); q = (x > x0)&(x < x0+w)&(y > 1-h); im[q] *= r.uniform(.12, .45)
            if r.random() < .5:
                for s in np.arange(1-h+.05, 1, .10): im[q&(np.abs(y-s) < .008)] *= 2.2
        if r.random() < .30:                       # someone at the window
            px, py, s = r.uniform(.25, .75), r.uniform(.45, .6), r.uniform(.085, .11); q = (np.hypot(x-px, (y-py)*.9) < s)|((np.hypot((x-px)*.62, (y-py-s*2.9)*.55) < s*1.25)&(y > py+s*.8)); im[q] *= .10
        if r.random() < .35:                       # plant
            px = r.uniform(.1, .9)
            for _ in range(16):
                a = r.uniform(-1.2, 1.2); l = r.uniform(.12, .30); t = np.clip(((x-px)*np.sin(a)-(y-.98)*np.cos(a))/l, 0, 1); q = np.hypot(x-px-np.sin(a)*l*t, y-.98+np.cos(a)*l*t) < .018*(1-t)+.004; im[q] *= .22
        c = r.random()
        if c < .42:                                # curtains
            w = r.uniform(.12, .42); fold = .62+.38*np.sin(x*2*np.pi*r.uniform(9, 16)+np.sin(y*3+i)*.7); q = (x < w)|(x > 1-w*r.uniform(.3, 1.1)); col = np.array([.9, .8, .65], np.float32)*(.5+.5*r.random(3))
            im[q] = (fold[..., None]*col*L*(.42+.5*np.exp(-(d/.6)**2))[..., None])[q]
        elif c < .62:                              # blinds
            h = r.uniform(.35, 1.0); sl = .30+.70*(np.sin(y*2*np.pi*22) > -.2); q = y < h; im[q] = (sl[..., None]*L*(.35+.55*np.exp(-(d/.5)**2))[..., None])[q]
        elif c < .72: im = (np.ones_like(im)*L*(.10+.34*np.exp(-(d/.40)**2))[..., None])  # frosted
        im = cv2.GaussianBlur(im, (0, 0), 1.4); im *= r.choice([.35, .6, 1.0, 1.4], p=[.2, .3, .35, .15])
        gy, gx = divmod(i, G); A[gy*N:(gy+1)*N, gx*N:(gx+1)*N] = im
    o = np.clip(A, 0, 1); o = np.where(o <= .0031308, o*12.92, 1.055*o**(1/2.4)-.055)
    cv2.imwrite(R+'/tex3/windows.png', (o[..., ::-1]*255).astype(np.uint8)); cv2.imwrite(R+'/out3/windows_prev.jpg', (cv2.resize(o, (1024, 1024), interpolation=cv2.INTER_AREA)[..., ::-1]*255).astype(np.uint8))

def roof(name, x0, x1, y0, y1, seed, basins, n=4096, stripe=None):
    """RGB float map: R height (m), G water depth (m), B tone. Water level is flat, so puddles have true shorelines"""
    r = np.random.default_rng(seed); S = max(x1-x0, y1-y0); px = S/n
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32); X = x0+(xx+.5)*px; Y_ = y0+(yy+.5)*px
    h = fnoise(n, 3.2, seed, 1, 14)*.0085                              # sagging slab
    for bx, by, br, bd in basins: h -= bd*np.exp(-(((X-bx)**2+(Y_-by)**2)/br**2)**1.2)
    mid = fnoise(n, 2.2, seed+1, 10, 160); fine = fnoise(n, 1.0, seed+2, 150, 1500)
    h += mid*.0021+fine*.00055
    tone = .5+.22*fnoise(n, 2.4, seed+3, 2, 200)+.10*mid
    # bitumen strips with lapped seams, slightly wavy
    wv = fnoise(n, 2.0, seed+4, 2, 20)*.012
    pitch = 1.02; q = (Y_+wv-y0)/pitch; k = np.floor(q); u = (q-k)*pitch
    h += .0022*(ss(u, 0, .006)-ss(u, .06, .20)*.9); tone += (np.sin(k*12.9898)*43758.5453 % 1-.5)*.10-.22*np.exp(-(u/.012)**2)
    for _ in range(9):                                                 # patched repairs
        cx, cy = r.uniform(x0, x1), r.uniform(y0, y1); w, l, a = r.uniform(.2, .55), r.uniform(.2, .8), r.uniform(-.3, .3)
        dx, dy = (X-cx)*np.cos(a)+(Y_-cy)*np.sin(a), -(X-cx)*np.sin(a)+(Y_-cy)*np.cos(a); d = np.maximum(np.abs(dx)-w, np.abs(dy)-l)+wv*.3
        m = ss(-d, 0, .006); h += m*.0028; tone += m*r.uniform(-.24, -.05)-.18*np.exp(-(d/.010)**2)
    cr = np.abs(fnoise(n, 2.6, seed+6, 2, 90)); crk = np.exp(-(cr/.0065)**2)*ss(fnoise(n, 2.5, seed+7, 1, 8), .0, .35); h -= crk*.0024; tone -= crk*.25
    gv = fnoise(n, .2, seed+8, 200, 900); gm = ss(fnoise(n, 2.2, seed+9, 2, 40), .25, .7); peb = ss(gv, .62, .95)*gm; h += peb*.0042; tone += peb*.18
    if stripe is not None: tone = np.where(stripe(X, Y_)&(fnoise(n, 1.6, seed+10, 8, 700) > -.42), 2.2+.3*mid, tone)
    lvl = np.quantile(h, .30); water = np.clip(lvl-h, -.02, .05)
    # row 0 of the array is y0; images store the top row first, so flip
    exrio.write(f'{R}/tex3/roof_{name}.exr', np.stack([h*100, water*100, tone], -1)[::-1])   # centimetres keep half floats precise
    pv = np.dstack([np.clip(tone*.35, 0, 1)+(water > 0)*.35, np.clip(tone*.35, 0, 1)+(water > 0)*.15, np.clip(tone*.35, 0, 1)]); return cv2.resize((np.clip(pv, 0, 1)*255).astype(np.uint8), (640, 640), interpolation=cv2.INTER_AREA)

def sky(W=4096, seed=11):
    """broken cloud deck lit from below by the city, clear patches with a few stars, veiled moon"""
    H = W//2; v, u = np.mgrid[0:H, 0:W].astype(np.float32); th = np.pi*(v+.5)/H; ph = 2*np.pi*(u+.5)/W-np.pi
    dz = np.cos(th); dx, dy = np.sin(th)*np.cos(ph), -np.sin(th)*np.sin(ph)
    up = np.maximum(dz, 0.0); n = 2048; na = fnoise(n, 2.9, seed, 2, 700); nb = fnoise(n, 2.4, seed+1, 4, 900)
    t = 1/(up+.085)                              # curved deck: finite scale at the horizon
    def s(t_, k, ox=0., oy=0.): return cv2.remap(t_, ((dx*t*k+ox) % 1*n).astype(np.float32), ((dy*t*k+oy) % 1*n).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    c = s(na, .052)+.42*s(nb, .15, .3, .1); cover = ss(c, -.42, .55); thick = ss(c, -.05, 1.0)
    lit = .55+.45*s(na, .052, .012, .008)
    el = np.arcsin(np.clip(dz, -1, 1)); hz = np.exp(-np.maximum(el, 0)/.30); hz2 = np.exp(-np.maximum(el, 0)/.085)
    az = np.arctan2(dy, dx); mag = .5+.5*np.cos(az-np.pi*.92); cyn = 1-mag
    glow = np.stack([.50*mag+.10*cyn, .10*mag+.26*cyn, .42*mag+.44*cyn], -1)
    base = np.array([.010, .018, .045], np.float32)*(.45+.55*up[..., None])+glow*hz[..., None]*.085+glow*hz2[..., None]*.20
    cloud = (glow*(.030+.20*hz[..., None])+np.array([.016, .017, .030]))*(lit[..., None]*(1.25-.65*thick[..., None]))
    im = base*(1-cover[..., None])+cloud*cover[..., None]
    st = np.random.default_rng(1).random((H, W)) > .99985; st = cv2.GaussianBlur(st.astype(np.float32), (0, 0), .8)*3.0; im += (st*(1-cover)*ss(el, .12, .4))[..., None]*.35
    im[el < 0] = (glow*.10)[el < 0]*np.exp(el[el < 0]*6)[:, None]+.004
    exrio.write(R+'/tex3/sky.exr', im)
    pv = np.clip(im*4, 0, None); pv = pv/(1+pv); cv2.imwrite(R+'/out3/sky_prev.jpg', (cv2.resize(pv, (1600, 800), interpolation=cv2.INTER_AREA)[..., ::-1]**(1/2.2)*255).astype(np.uint8))

def towers(seed=21, W=1024, H=2048, K=6):
    """far skyscraper facades, emission only, several styles side by side"""
    r = np.random.default_rng(seed); out = []
    for k in range(K):
        nx, ny = [(28, 90), (20, 64), (40, 120), (16, 80), (34, 70), (24, 110)][k]; cw, ch = W/nx, H/ny; y, x = np.mgrid[0:H, 0:W].astype(np.float32); ix, iy = np.floor(x/cw).astype(int), np.floor(y/ch).astype(int); fx, fy = x/cw-ix, y/ch-iy
        fl = r.random(ny+1); cell = r.random((ny+1, nx+1)); on = cell < (.16+.55*(fl[:, None] < .28)+.08*np.sin(np.arange(ny+1)[:, None]*.4)); br = r.gamma(2.2, .38, (ny+1, nx+1)); hue = r.random((ny+1, nx+1))+.25*(fl[:, None]-.5)
        pal = np.where((hue < .55)[..., None], lin('#ffc27a'), np.where((hue < .86)[..., None], lin('#cfe9ff'), lin('#ff9ad8'))) if k % 2 == 0 else np.where((hue < .62)[..., None], lin('#d6ecff'), lin('#ffd9a0'))
        mx, my = (.16, .28) if k in (0, 2, 5) else (.05, .32); win = (fx > mx)&(fx < 1-mx)&(fy > my)&(fy < .86); im = np.zeros((H, W, 3), np.float32)+np.array([.0035, .0045, .008]); g = (on*br)[iy, ix][..., None]*pal[iy, ix]; im += g*win[..., None]*(.75+.5*(1-fy))[..., None]
        if k in (1, 3): 
            q = (np.abs((x/W) % .25-.125) < .004); im[q] += lin('#38d8ff' if k == 1 else '#ff3f9f')*1.6
        if k == 4: 
            q = np.abs(y % (H/9)-6) < 5; im[q] += lin('#7a5cff')*1.2
        out.append(cv2.GaussianBlur(im, (0, 0), .7))
    A = np.concatenate(out, 1); exrio.write(R+'/tex3/towers.exr', A)
    p = np.clip(A*1.6, 0, 1)**(1/2.2); cv2.imwrite(R+'/out3/towers_prev.jpg', (cv2.resize(p, (1536, 512), interpolation=cv2.INTER_AREA)[..., ::-1]*255).astype(np.uint8))

def roofs():
    import anim as A
    st = [(q[3], q[4], q[5]) for q in A.STEPS]; rr = np.random.default_rng(2)
    a = [(x, y*.6+(.42 if i % 2 else -.42), .40, .012) for i, (x, y, z) in enumerate(st) if x < -.6]+[(-8.3, .1, 1.0, .013), (-7.0, 1.9, .95, .013), (-5.4, 1.5, 1.10, .014), (-3.6, 2.1, 1.15, .014), (-2.0, 1.5, .95, .013), (-1.1, -.9, .7, .012), (-4.6, -1.5, .8, .011), (-6.6, -1.4, .7, .011)]
    b = [(x, y*.5+(.42 if i % 2 else -.42), .50, .013) for i, (x, y, z) in enumerate(st) if 6 < x < 11.0]+[(8.4, -1.5, .9, .012), (9.6, 1.4, .8, .012), (7.0, .0, .9, .013)]
    c = [(18.0, 0, .95, .014), (18.9, .5, .9, .013), (20.2, -.2, 1.1, .013), (21.6, .2, 1.1, .014), (23.0, -.1, 1.1, .014), (24.4, .6, .8, .011), (20.6, 2.2, .8, .010), (21.4, -2.0, .8, .010)]
    haz = lambda X, Y: (X > -.62)&(X < -.40)&(((X*1.0+Y) % .36) < .18)
    pv = [roof('A', -10, 0, -5.2, 4.8, 31, a, stripe=haz), roof('B', 6, 16, -5.2, 4.8, 57, b), roof('C', 17.15, 27.15, -5.2, 4.8, 83, c)]
    cv2.imwrite(R+'/out3/roofs_prev.jpg', np.concatenate(pv, 1))
def moon(N=1536):
    """near side of the moon as a flat disc seen head-on, linear light. Source: public LRO colour map"""
    m = cv2.imread(R+'/dl/m1.jpg').astype(np.float32)[..., ::-1]/255; m = np.where(m <= .04045, m/12.92, ((m+.055)/1.055)**2.4).astype(np.float32); H, W = m.shape[:2]; y, x = np.mgrid[0:N, 0:N].astype(np.float32); x = (x+.5)/N*2-1; y = 1-(y+.5)/N*2; x, y = x*1.02, y*1.02; r2 = x*x+y*y; z = np.sqrt(np.maximum(1-r2, 0))
    a = np.radians(-14); x_, y_ = x*np.cos(a)-y*np.sin(a), x*np.sin(a)+y*np.cos(a); b = np.radians(5); yy, zz = y_*np.cos(b)-z*np.sin(b), y_*np.sin(b)+z*np.cos(b); lat = np.arcsin(np.clip(yy, -1, 1)); lon = np.arctan2(x_, zz)+np.radians(3)
    im = cv2.remap(m, ((lon/(2*np.pi)+.5)*W-.5).astype(np.float32), ((.5-lat/np.pi)*H-.5).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP); l = np.maximum(im@np.array([.2126, .7152, .0722], np.float32), 0)
    med = np.median(l[r2 < .8]); l = (l/med)**1.12; f = cv2.GaussianBlur(l, (0, 0), 2.0); l = np.clip(l+(l-f)*.8, .05, 2.2); limb = .80+.20*np.sqrt(np.maximum(1-r2, 0))
    e = np.clip((1-np.sqrt(r2))*N/2.04+.5, 0, 1); o = (l*limb*e)[..., None]*np.array([1.0, .945, .84], np.float32); exrio.write(R+'/tex3/moon.exr', np.concatenate([o], -1)); p = np.clip(o*.42, 0, 1)**(1/2.2); cv2.imwrite(R+'/out3/moon_prev.jpg', (p[::2, ::2, ::-1]*255).astype(np.uint8)); print('moon', o.shape, float(l[r2 < .8].min()), float(l.max()))
def clouds(W=4096, H=1024, seed=5):
    """long thin evening clouds, tiles along x"""
    r = np.random.default_rng(seed); fy, fx = np.fft.fftfreq(H)[:, None]*H, np.fft.rfftfreq(W)[None]*W; out = []
    for st, beta, hi in ((5.0, 2.7, 900), (3.0, 2.2, 1200)):
        k = np.sqrt((fx*st*.55)**2+fy**2)+1e-6; a = k**(-beta/2-.4)*(k > 2)*np.exp(-(k/hi)**2); n = np.fft.irfft2(np.fft.rfft2(r.standard_normal((H, W)))*a, s=(H, W)); out.append(((n-n.mean())/n.std()).astype(np.float32))
    exrio.write(R+'/tex3/clouds.exr', np.stack([out[0], out[1], out[0]*0], -1)); p = np.clip(ss(out[0]+.35*out[1], .1, 1.8), 0, 1); cv2.imwrite(R+'/out3/clouds_prev.jpg', (p[::2, ::2]*255).astype(np.uint8))
if __name__ == '__main__':
    sys.path.insert(0, os.path.dirname(__file__))
    dict(windows=windows, roofs=roofs, sky=sky, towers=towers, moon=moon, clouds=clouds)[sys.argv[1]]()

