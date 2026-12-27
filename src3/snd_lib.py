"""Sound generators for the film: everything returns numpy clips at 48 kHz (mono, or stereo 2 x n). No samples except the speech takes."""
import numpy as np, os
import soundfile as sf
from numba import njit
from scipy.signal import butter, sosfilt, fftconvolve, resample_poly
SR = 48000; R = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); rng = np.random.default_rng(2027)
db = lambda x: 10**(x/20); mtof = lambda m: 440*2**((m-69)/12); sec = lambda s: max(int(round(s*SR)), 1)
def filt(x, kind, f, order=2): return sosfilt(butter(order, np.array(f)/(SR/2), kind, output='sos'), x, axis=-1)
def noise(n): return rng.standard_normal(n)
def pink(n):
    f = np.fft.rfftfreq(n, 1/SR); X = np.fft.rfft(noise(n)); X[1:] /= np.sqrt(f[1:]/100); X[0] = 0; X[f < 25] = 0; y = np.fft.irfft(X, n); return y/y.std()
def seg(t, pts): return np.interp(t, [p[0] for p in pts], [p[1] for p in pts])
def ad(n, a, d): t = np.arange(n)/SR; return np.minimum(t/max(a, 1e-4), 1)*np.exp(-np.maximum(t-a, 0)/d)
def edges(x, a=.002, b=.01):
    """no clicks at the ends of a clip"""
    n = x.shape[-1]; i, j = min(sec(a), n//2), min(sec(b), n//2); w = np.ones(n); w[:i] = np.linspace(0, 1, i); w[n-j:] = np.linspace(1, 0, j); return x*w
def pan2(x, p): p = np.clip(p, -1, 1); return np.stack([x*np.cos((p+1)*np.pi/4), x*np.sin((p+1)*np.pi/4)])
@njit(cache=True)
def saw(f, ph, sr=48000):
    """band-limited sawtooth for a frequency curve"""
    y = np.zeros(len(f)); p = ph
    for i in range(len(f)):
        d = f[i]/sr; v = 2*p-1
        if p < d: q = p/d; v -= q+q-q*q-1
        elif p > 1-d: q = (p-1)/d; v -= q*q+q+q+1
        y[i] = v; p += d
        if p >= 1: p -= 1
    return y
@njit(cache=True)
def _svf(x, fc, k, sr, mode):
    y = np.zeros(len(x)); a = b = 0.0
    for i in range(len(x)):
        g = np.tan(np.pi*min(fc[i], sr*.45)/sr); h = 1/(1+g*(g+k)); hp = h*(x[i]-(g+k)*a-b); bp = g*hp+a; lp = g*bp+b; a = g*hp+bp; b = g*bp+lp; y[i] = lp if mode == 0 else (bp if mode == 1 else hp)
    return y
def svf(x, fc, res=.8, mode=1): return _svf(np.ascontiguousarray(x, np.float64), np.ascontiguousarray(np.broadcast_to(fc, len(x)), np.float64), 1/res, SR, mode)
@njit(cache=True)
def _ks(n, p, dec, br, ex):
    """plucked string"""
    buf = ex.copy(); y = np.zeros(n); j = 0; last = 0.0
    for i in range(n): v = buf[j]; y[i] = v; last = br*v+(1-br)*last; buf[j] = last*dec; j = (j+1) % p
    return y
def pluck(f, dur, dec=.996, br=.5): p = int(SR/f); return edges(_ks(sec(dur), p, dec, br, rng.uniform(-1, 1, p)), .001, .05)
def reverb_ir(rt, pre, bright, seed, n=3.2, echoes=(), er=7):
    r = np.random.default_rng(seed); m = sec(n); t = np.arange(m)/SR; o = np.zeros((2, m))
    for c in range(2):
        for (lo, hi), k in (((90, 500), 1.15), ((500, 2500), 1.0), ((2500, 11000), bright)): o[c] += sosfilt(butter(2, [lo/(SR/2), hi/(SR/2)], 'band', output='sos'), r.standard_normal(m))*np.exp(-6.9*t/(rt*k))
        o[c] *= np.minimum(t/.012, 1); o[c] = np.concatenate([np.zeros(sec(pre)), o[c]])[:m]
        for j in range(er): q = int((.007+.045*r.random())*SR); o[c, q] += r.choice([-1, 1])*(9-j)*.9
        for q, a, f in echoes: d = filt(r.standard_normal(sec(.05))*np.exp(-np.arange(sec(.05))/SR/.012), 'low', f); i = sec(q*(1+.03*(c-.5))); o[c, i:i+len(d)] += d*a*6
    return o/np.sqrt((o**2).sum(1, keepdims=True))
# ------------------------------------------------------------------ city and weather
def bed(n, lo, hi, order=1): return filt(noise(n), 'band', (lo, hi), order)
def drip():
    m = sec(.09); t = np.arange(m)/SR; f = rng.uniform(900, 2300)*(1+.9*np.minimum(t/.035, 1)**1.6); return np.sin(2*np.pi*np.cumsum(f)/SR)*ad(m, .001, rng.uniform(.010, .026))
# ------------------------------------------------------------------ foley
def thud(f0=62, f1=95, d=.04, click=.55):
    m = sec(.22); t = np.arange(m)/SR; return np.sin(2*np.pi*np.cumsum(f0+f1*np.exp(-t/.012))/SR)*np.exp(-t/d)+filt(noise(m), 'band', (700, 2600), 1)*np.exp(-t/.010)*click
def ring(base, dec, bright=1.0, dur=.9, modes=((1, 1, 1), (1.503, .8, .8), (2.39, .7, .9), (3.63, .5, .6), (5.42, .4, .45), (7.75, .28, .35), (11.4, .16, .25))):
    m = sec(dur); t = np.arange(m)/SR; y = sum(a*bright**i*np.sin(2*np.pi*base*k*t+i*1.7)*np.exp(-t/(dec*q)) for i, (k, a, q) in enumerate(modes) if base*k < 20000); return edges(y*np.minimum(t/.0008, 1)+filt(noise(m), 'high', 3000)*np.exp(-t/.004)*.7*bright, .0005, .05)
def servo(dur, f0, f1, whine=.35):
    m = sec(dur); u = np.linspace(0, 1, m); e = np.minimum(u/.12, 1)*np.minimum((1-u)/.18, 1); f = f0+(f1-f0)*(u*u*(3-2*u)); f = f*(1+.004*np.sin(2*np.pi*31*u*dur)); y = saw(f, .2)*.5+saw(f*2.01, .5)*whine+saw(f*3.97, .1)*.16; return svf(y, 900+1.6*f, 2.0, 1)*e
def squeak(dur, f0, f1, rough=.3):
    m = sec(dur); u = np.linspace(0, 1, m); j = filt(noise(m), 'low', 60)*18; f = (f0+(f1-f0)*u)*(1+rough*.05*np.clip(j, -2, 2)); y = saw(f, .3)+.6*saw(f*1.51, .7); return edges(filt(y, 'band', (1200, 7500), 2)*(.35+.65*(rng.random(m//400+1).repeat(400)[:m]))*np.sin(np.pi*u)**.5, .003, .02)
def scrape(dur, tone=1.0, grain=90):
    """metal on a metal grating"""
    m = sec(dur); t = np.arange(m)/SR; am = .35+.65*np.maximum(np.sin(2*np.pi*np.cumsum(grain*(1+.12*filt(noise(m), 'low', 6)*60))/SR), 0)**2; z = filt(noise(m), 'band', (1300*tone, 6500*tone), 1)*am; k = sum(svf(z, f*tone, 14, 1)*.9 for f in (1730, 2590, 3710)); return z*.5+k*.5
def chirp(f0, f1, dur, vib=.012):
    m = sec(dur+.06); t = np.arange(m)/SR; u = np.minimum(t/dur, 1); f = f0*(f1/f0)**(u**.8)*(1+vib*np.sin(2*np.pi*26*t)); ph = 2*np.pi*np.cumsum(f)/SR; return (np.sin(ph)+.28*np.sin(2*ph)+.10*np.sin(3*ph))*np.minimum(t/.006, 1)*np.where(t < dur, 1, np.exp(-(t-dur)/.014))
def tick(f=2400, d=.006): m = sec(.05); t = np.arange(m)/SR; return (np.sin(2*np.pi*f*t)*.7+filt(noise(m), 'band', (1500, 7000), 1)*.6)*np.exp(-t/d)*np.minimum(t/.0004, 1)
def tunk():
    """heavy breaker closing"""
    m = sec(.4); t = np.arange(m)/SR; return thud(78, 130, .05, .9)[:m][:sec(.22)], filt(noise(m), 'high', 2500)*np.exp(-t/.007)*.6+np.sign(np.sin(2*np.pi*120*t))*filt(np.ones(m), 'low', 4000)*np.exp(-t/.05)*.22
# ------------------------------------------------------------------ effects
def whoosh(dur, f0, f1, f2, pk=.45, res=1.3, p0=-.5, p1=.5):
    m = sec(dur); u = np.linspace(0, 1, m); e = np.where(u < pk, (u/pk)**2.2, (1-(u-pk)/(1-pk))**1.7); fc = np.interp(u, [0, pk, 1], [f0, f1, f2]); z = (svf(noise(m), fc, res)+.4*svf(noise(m), fc*2.1, res))*e; return pan2(z, p0+(p1-p0)*u)
def riser(dur, f0=110):
    m = sec(dur); u = np.linspace(0, 1, m); e = u**2.4; z = svf(noise(m), 500*18**u, 2.2)*e; f = f0*2**(u*2.0); y = sum(saw(f*d, .3*i) for i, d in enumerate((1, 1.006, 1.4983, 2.004)))*e; y = svf(y, 300*14**u, 1.2, 0); s = np.stack([z*.7+y*.10, np.roll(z, 400)*.7+y*.11]); return edges(s, .01, .006)
def rcymbal(dur):
    """reversed cymbal"""
    m = sec(dur); t = np.arange(m)/SR; z = np.stack([filt(noise(m), 'high', 3500, 2)+.6*filt(noise(m), 'band', (900, 3500), 1) for _ in range(2)])*np.exp(-t/(dur*.28)); return edges(z[:, ::-1], .02, .004)
def water(size, slow=1.0):
    """slap, body of the splash, then falling beads"""
    d = (.10+.34*size)*slow; m = sec(d*4+.3); t = np.arange(m)/SR; am = np.maximum(filt(np.abs(noise(m)), 'low', 38, 2), 0); am /= am.max()+1e-9; hi = np.interp(t, [0, .03, d*2, m/SR], [2500, 7800, 3200, 1500]); z = svf(noise(m), hi, .7)*np.minimum(t/.006, 1)*np.exp(-t/d)*(.35+1.1*am)+filt(noise(m), 'band', (380, 1500), 1)*np.exp(-t/(d*.45))*np.minimum(t/.003, 1)*.9
    z2 = svf(noise(m), hi*.9, .7)*np.minimum(t/.008, 1)*np.exp(-t/d)*(.35+1.1*np.roll(am, 1500)); s = np.stack([z*.8+z2*.35, z*.6+z2*.7])
    for _ in range(int(90*size)):
        q = rng.gamma(2.0, d*.55); mm = sec(.05); i = sec(.02+q); tt = np.arange(mm)/SR; f = rng.uniform(1300, 5200)*(1+.7*np.minimum(tt/.02, 1))
        if i+mm < m: s[:, i:i+mm] += pan2(np.sin(2*np.pi*np.cumsum(f)/SR)*ad(mm, .0006, rng.uniform(.004, .013)), rng.uniform(-.8, .8))*rng.uniform(.06, .28)*np.exp(-q/(d*3))
    return edges(s, .0005, .05)
def boom(f0=118, f1=34, dec=.55, air=1.0):
    m = sec(dec*3.4+.2); t = np.arange(m)/SR; f = f1+(f0-f1)*np.exp(-t/.07); y = np.tanh(1.7*np.sin(2*np.pi*np.cumsum(f)/SR)*np.exp(-t/dec)); return edges(y*.85+filt(noise(m), 'low', 420, 2)*np.exp(-t/.05)*2.4*air, .0005, .1)
def fizz(dur, dens=900, f=(3000, 12000)):
    """a shower of sparks"""
    m = sec(dur); y = np.zeros(m)
    for q in rng.exponential(dur*.35, int(dens*dur)):
        i = sec(q); k = sec(rng.uniform(.001, .005))
        if i+k < m: y[i:i+k] += noise(k)*np.linspace(1, 0, k)*rng.uniform(.2, 1)*np.exp(-q/(dur*.6))
    return filt(y, 'band', f, 1)
def jet(dur, power=1.0):
    """small ion jet: hiss, rumble and a singing tone"""
    m = sec(dur); t = np.arange(m)/SR; p = np.interp(np.linspace(0, 1, m), np.linspace(0, 1, len(np.atleast_1d(power))) if np.ndim(power) else [0, 1], power if np.ndim(power) else [power, power]); fl = 1+.35*filt(noise(m), 'low', 24)*24; a = svf(noise(m), 500+1500*p, .7)*.9+filt(noise(m), 'band', (70, 260), 1)*1.9*p; b = saw(170+150*p+3*np.sin(2*np.pi*7*t), .1); return (a*np.clip(fl, .3, 1.8)+.22*svf(b, 700+900*p, 2.5))*p
def cough():
    m = sec(.16); t = np.arange(m)/SR; return (svf(noise(m), 900*np.exp(-t/.05)+220, 1.1)+.9*np.sin(2*np.pi*np.cumsum(70+130*np.exp(-t/.02))/SR))*ad(m, .003, .035)
def zipline(dur, f0, f1):
    m = sec(dur); u = np.linspace(0, 1, m); f = f0+(f1-f0)*u; t = np.arange(m)/SR; w = saw(f, .2)*.35+np.sin(2*np.pi*np.cumsum(f*2.76)/SR)*.18+np.sin(2*np.pi*np.cumsum(f*4.1)/SR)*.10; return svf(w, f*3, 1.4)*(.8+.2*np.sin(2*np.pi*np.cumsum(f/14)/SR))+svf(noise(m), 1700+2.2*f, 1.6)*.55
def glass():
    f = rng.uniform(2600, 5200); m = sec(.5); t = np.arange(m)/SR; return sum(a*np.sin(2*np.pi*f*k*t)*np.exp(-t/d) for k, a, d in ((1, 1, .10), (1.62, .6, .07), (2.41, .4, .04)))*np.minimum(t/.0006, 1)
def heart(g=1.0): return np.concatenate([thud(44, 30, .07, .0)*g, np.zeros(sec(.02)), thud(40, 24, .08, .0)*g*.7])
# ------------------------------------------------------------------ notes
def bell(nt, dec=1.1, dur=2.4, idx=1.7, ratio=3.51):
    m = sec(dur); t = np.arange(m)/SR; f = mtof(nt); return edges((np.sin(2*np.pi*f*t+idx*np.exp(-t/.10)*np.sin(2*np.pi*f*ratio*t))*np.exp(-t/dec)+.35*np.sin(2*np.pi*f*2.003*t)*np.exp(-t/(dec*.5)))*np.minimum(t/.003, 1), .001, .1)
def boop(nt, dec=.16, dur=.9):
    """the big screen counting"""
    m = sec(dur); t = np.arange(m)/SR; f = mtof(nt); return edges(np.tanh(1.3*(np.sin(2*np.pi*f*t)+.45*np.sin(2*np.pi*2*f*t)+.5*np.sin(2*np.pi*f/2*t)))*np.minimum(t/.004, 1)*np.exp(-np.maximum(t-.09, 0)/dec), .001, .05)
def buzzer(): m = sec(.34); t = np.arange(m)/SR; f = np.where(t < .13, mtof(57), mtof(53)); return edges(filt(np.tanh(saw(f, .1)*1.5+saw(f*1.007, .5)), 'low', 1900)*np.where((t > .115) & (t < .14), .1, 1)*np.minimum((.34-t)/.08, 1), .004, .03)
def horn(notes, dur):
    m = sec(dur+.8); t = np.arange(m)/SR; e = np.minimum(t/.28, 1)*np.where(t < dur, 1, np.exp(-(t-dur)/.22)); y = sum(saw(mtof(n)*(1+d+.002*np.sin(2*np.pi*.9*t)), .3*i) for i, (n, d) in enumerate((n, d) for n in notes for d in (-.002, .003))); return filt(y, 'low', 520, 2)*e/len(notes)
def shimmer(dur, seed=1, lo=84, hi=105):
    """a cloud of tiny bells in F major"""
    r = np.random.default_rng(seed); m = sec(dur+1.0); y = np.zeros((2, m)); sc = [n for n in range(lo, hi) if n % 12 in (5, 9, 0, 7, 2)]
    for _ in range(int(34*dur)):
        q = r.uniform(0, dur); n = sc[min(int((q/dur*.7+r.uniform(0, .3))*len(sc)), len(sc)-1)]; b = bell(n, .16, .5, .6)*r.uniform(.25, 1); i = sec(q); y[:, i:i+len(b)] += pan2(b, r.uniform(-.9, .9))
    return y
# ------------------------------------------------------------------ fireworks
def launch(rise, seed=0):
    """thump of the mortar, then the shell hisses up"""
    r = np.random.default_rng(seed); m = sec(rise); t = np.arange(m)/SR; u = t/rise; y = np.sin(2*np.pi*np.cumsum(52+70*np.exp(-t/.02))/SR)*np.exp(-t/.07)*.9; f = 900+1500*u**.6+r.uniform(-150, 150); h = svf(noise(m), f, 5.0)*.55+np.sin(2*np.pi*np.cumsum(f*(1.0+.012*np.sin(2*np.pi*23*t)))/SR)*.16; return edges(y+h*np.minimum(t/.10, 1)*(1-u)**.45*.55, .001, .03)
def burst(size, kind, seed=0):
    """crack, body, rolling tail; crackle or sizzling gold after it. size 0.6 .. 1.6"""
    r = np.random.default_rng(seed); L = 3.4; m = sec(L); t = np.arange(m)/SR; d = .20+.16*size; f1 = 44/size**.4; f = f1+(150-f1)*np.exp(-t/.030); y = np.tanh(2.2*np.sin(2*np.pi*np.cumsum(f)/SR)*np.exp(-t/d))*.9
    y += filt(noise(m), 'low', 260, 2)*np.exp(-t/(.16*size))*3.2+filt(noise(m), 'band', (250, 1400), 1)*np.exp(-t/.055)*1.5+filt(noise(m), 'band', (1400, 7500), 1)*np.exp(-t/.014)*1.25+filt(noise(m), 'low', 130, 2)*np.exp(-t/(.75*size))*np.minimum(t/.05, 1)*1.9; y = np.stack([y, y])*np.minimum(t/.0012, 1)
    def pops(n, a, b, k, lo=1800, hi=9500, w=(.0015, .006)):
        z = np.zeros((2, m))
        for q in r.beta(1.5, 2.2, n)*(b-a)+a: i, w_ = sec(q), sec(r.uniform(*w)); z[:, i:i+w_] += pan2(r.standard_normal(w_)*np.linspace(1, 0, w_)**1.5, r.uniform(-1, 1))*r.uniform(.15, 1)**2
        return filt(z, 'band', (lo, hi), 1)*k
    if kind == 'crackle': y += pops(520, .30, 1.9, 3.0)
    elif kind in ('mum', 'peony'): y += pops(150, .35, 1.8, .9)
    elif kind == 'willow': s = np.stack([filt(noise(m), 'band', (3200, 9500), 1) for _ in range(2)]); g = np.repeat(r.random((2, m//150+1)), 150, axis=1)[:, :m]**3; y += s*g*np.interp(t, [0, .25, .8, 2.9, 3.4], [0, 0, .8, .15, 0])+pops(260, .5, 3.0, .8)
    return edges(y, .0005, .2)
# ------------------------------------------------------------------ voices
def take(name): x, sr = sf.read(f'{R}/snd/vox/{name}.wav'); x = resample_poly(x, SR//sr, 1); return x/np.sqrt((x**2).mean()+1e-9)*.1
def shift(x, st): r = 2**(st/12); n = int(len(x)/r); return np.interp(np.arange(n)*r, np.arange(len(x)), x)
def stretch(x, r, n=2048, h=512):
    """longer (r > 1) or shorter at the same pitch: overlap-add with the best-matching slices"""
    m = int(len(x)*r); y = np.zeros(m+2*n); w = np.hanning(n); s = np.zeros(m+2*n); X = np.concatenate([x, np.zeros(3*n)]); prev = 0
    for k in range(0, m, h):
        c = int(k/r); b = c
        if k:
            t = X[prev+h:prev+h+n]; best = -1e9
            for d in range(-480, 481, 8):
                i = c+d
                if i < 0 or i+n > len(X): continue
                v = float(np.dot(t, X[i:i+n]))/(np.sqrt(float(np.dot(X[i:i+n], X[i:i+n])))+1e-6)
                if v > best: best, b = v, i
        y[k:k+n] += X[b:b+n]*w; s[k:k+n] += w; prev = b
    return (y/np.maximum(s, .3))[:m]
def giggle(f0=980, n=6, rate=8.5, seed=1):
    """a small machine laughing"""
    r = np.random.default_rng(seed); y = np.zeros(sec(n/rate+.2))
    for k in range(n): q = chirp(f0*(1.16-.045*k)*r.uniform(.97, 1.03), f0*(.86-.035*k), .062, .02)*(1-.09*k); i = sec(k/rate); y[i:i+len(q)] += q
    return svf(y, 1900, .9)*.6+y*.6
def vocode(x, notes, bands=26, lo=140, hi=10500):
    """the voice drives a chord: this is what makes it a machine"""
    e = np.geomspace(lo, hi, bands+1); n = len(x); t = np.arange(n)/SR; c = sum(saw(np.full(n, mtof(k))*(1+.003*np.sin(2*np.pi*5.1*t+i)), .37*i % 1) for i, k in enumerate(notes))/len(notes)+noise(n)*.16; o = np.zeros(n)
    for i in range(bands): s = butter(2, [e[i]/(SR/2), min(e[i+1]/(SR/2), .98)], 'band', output='sos'); a = np.maximum(filt(np.abs(sosfilt(s, x)), 'low', 42, 2), 0); b = sosfilt(s, c); o += b*a/(np.sqrt((b**2).mean())+1e-6)
    return o/np.sqrt((o**2).mean()+1e-9)*np.sqrt((x**2).mean())
def robot(name, st, notes, mix=.55, bright=1.0, r=1.0):
    """speech take -> small machine: pitched up, half of it sung by the vocoder, heard through a tin chest"""
    x = shift(take(name), st); x = stretch(x, r) if r != 1 else x; x = np.concatenate([x, np.zeros(sec(.12))]); v = vocode(x, notes); y = x*(1-mix)+v*mix*1.25; d = sec(.0031); c = y.copy()
    for k in (1, 2, 3): c[d*k:] += y[:-d*k]*.36**k*(-1)**k
    c = filt(c, 'band', (190, 9500*bright), 1); c = c+.5*filt(c, 'band', (1800, 4200), 1); p = np.sqrt((c**2).mean()); return edges(np.tanh(c/(p*3.2))*p*3.2, .003, .04)
def crowd(word, n, spread=.045, dark=9000, seed=0, width=.95):
    """many people shouting one word almost together"""
    import glob; r = np.random.default_rng(seed); L = sorted(os.path.basename(p)[:-4] for p in glob.glob(f'{R}/snd/vox/crowd_{word}_*.wav')); m = sec(2.6); y = np.zeros((2, m))
    for i in range(n):
        x = shift(take(L[int(r.integers(len(L)))]), r.normal(0, 1.7)); j = sec(max(.12+r.normal(0, spread), 0)); k = min(len(x), m-j); far = r.uniform(0, 1)
        y[:, j:j+k] += pan2(filt(x[:k], 'low', 7500-5200*far, 1), r.uniform(-width, width))*(1-.65*far)
    return filt(y/np.sqrt(n), 'low', dark, 1)
