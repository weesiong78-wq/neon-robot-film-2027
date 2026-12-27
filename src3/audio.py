"""One minute of sound for the film: the song cut to the picture, city, foley, effects, fireworks, a crowd and two small robots.
Every time comes from the shot list, so sound follows the picture when a shot is retimed. usage: audio.py [out.wav] -> snd/film.wav + stems in snd/stems/"""
import numpy as np, os, sys, time
import film as F, anim as A
from snd_lib import *
from snd_lib import _svf
T0 = time.time(); DUR = 60.0; N = int(SR*DUR); T = np.arange(N)/SR
BUS = {k: np.zeros((2, N)) for k in ('music', 'amb', 'foley', 'fx', 'ui', 'fire', 'vox', 'crowd')}; SEND = {k: np.zeros((2, N)) for k in ('hall', 'alley', 'out')}; LOG = []
def put(bus, x, t0, g=1.0, pan=0.0, hall=0.0, alley=0.0, out=0.0, tag=None):
    """a clip into a bus, with a share of it into the rooms"""
    x = np.asarray(x); x = pan2(x, pan) if x.ndim == 1 else x; i = int(round(t0*SR)); a, b = max(i, 0), min(i+x.shape[1], N)
    if b <= a: return
    c = g*x[:, a-i:b-i]; BUS[bus][:, a:b] += c
    for k, v in (('hall', hall), ('alley', alley), ('out', out)):
        if v: SEND[k][:, a:b] += c*v
    q = (c**2).mean(0); w = min(2400, len(q)); LOG.append((bus, tag or sys._getframe(1).f_code.co_name, round(t0, 2), round(10*np.log10(np.convolve(q, np.ones(w)/w, 'valid')[::200].max()+1e-12), 1)))
ST = {k: (s.f0-1)/24 for k, s in F.SHOTS.items()}
def at(sh, tau): return ST[sh]+float(F.SHOTS[sh].ramp.inv(tau))               # world time in a shot -> film time
def speed_curve():
    """how fast the world runs, sampled every 10 ms"""
    t = np.arange(0, DUR, .01); v = np.ones(len(t))
    for s in F.SHOTS.values():
        a = (s.f0-1)/24
        for i in np.where((t >= a) & (t < a+s.dur))[0]: u = t[i]-a; v[i] = (s.tau(min(u+.01, s.dur))-s.tau(max(u-.01, 0)))/(min(u+.01, s.dur)-max(u-.01, 0))
    return np.interp(T, t, np.convolve(np.pad(v, 6, mode='edge'), np.hanning(13)/np.hanning(13).sum(), 'valid'))
SPEED = speed_curve(); DUCK = []; FLK = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0, 4: .10, 5: .75, 6: .12, 7: .05, 8: .05, 9: .55, 10: .9, 11: .20, 12: .12, 13: 1.0, 14: .45, 15: .9}
FIN = 52.0; LAND, CATCH, CLIP, TEAR = at('sh090', A.T_D2), 33+F._tc, at('sh140', F.TJ-.01), 29.25+F._tr; HIT_O, HIT_B = at('sh150', .30), at('sh150', .345); SLIP = at('sh160', .49)
# ================================================================== the song, cut by bars
song = np.fromfile(R+'/snd/song.f32', np.float32).reshape(-1, 2).T.astype(np.float64)
RUNS = [(1, 1, 13, -.048), (14, 30, 2, -.047), (16, 41, 2, -.040), (18, 16, 2, -.046), (20, 43, 4, -.040), (24, 35, 1, -.043), (25, 47, 4, -.048), (29, 52, 3, -.041)]      # film bar, song bar, how many, where the drum really sits
mus = np.zeros((2, N)); XF = .016
for j, (fb, sb, cnt, off) in enumerate(RUNS):
    a = .005+(sb-1)*1.9997+off; t0 = (fb-1)*2.0; t1 = min((fb-1+cnt)*2.0, DUR+.1); i0 = int(round((t0-.004-XF)*SR)); i1 = int(round((t1-.004)*SR)); k = int(round((a-t0)*SR)); g = np.ones(i1-i0); n = int(XF*SR); g[:n] = np.sin(np.linspace(0, np.pi/2, n)); g[-n:] *= np.cos(np.linspace(0, np.pi/2, n)); s = np.arange(i0, i1)+k; ok = (s >= 0) & (s < song.shape[1]); d = np.arange(i0, i1); ok &= (d >= 0) & (d < N); mus[:, d[ok]] += song[:, s[ok]]*g[ok]
def tape_stop(x, t0, t1):
    """the record is stopped by hand"""
    i, j = int(t0*SR), int(t1*SR); m = j-i; u = np.arange(m)/m; p = i+m*(u-u*u/2); y = np.stack([np.interp(p, np.arange(N), x[c]) for c in range(2)])*(1-u)**.6; x[:, i:j] = y
tail1 = mus[:, int((TEAR-.30)*SR):int(TEAR*SR)].copy(); tape_stop(mus, TEAR+.02, 30.02)
cut2 = SLIP+.02; tail2 = mus[:, int((cut2-.5)*SR):int(cut2*SR)].copy()
gm = seg(T, [(0, 0), (.06, 1), (TEAR+.36, 1), (30.02, 0), (30.96, 0), (31.0, .95), (cut2-.05, 1), (cut2+.03, 0), (CATCH-.012, 0), (CATCH-.004, 1), (59.0, 1), (59.98, 0), (60, 0)])
lp = 2**seg(T, [(0, 14.3), (12.1, 14.3), (12.5, 12.2), (14.55, 12.0), (14.98, 14.3), (16.85, 14.3), (17.35, 10.4), (18.5, 10.1), (LAND-.02, 13.2), (LAND, 14.3), (34.3, 14.3), (45.95, 14.3), (46.45, 9.6), (47.45, 9.4), (47.98, 13.6), (48.0, 14.3), (60, 14.3)])
mus = np.stack([_svf(np.ascontiguousarray(mus[c]), lp, 1/.72, SR, 0) for c in range(2)])*gm; BUS['music'] = mus
wet = seg(T, [(0, 0), (17.0, 0), (17.5, .30), (18.8, .30), (LAND, 0), (46.0, 0), (46.5, .40), (47.8, .40), (48.0, 0), (60, 0)]); SEND['hall'] += mus*wet
for x, t in ((tail1, TEAR-.02), (tail2, cut2-.5)): e = np.linspace(0, 1, x.shape[1])**1.5; i = int(t*SR); SEND['hall'][:, i:i+x.shape[1]] += x*e*.55
# ================================================================== the city
walla = np.zeros((2, sec(24)))
for i in range(520): w = ('three', 'seven', 'four', 'hny', 'six', 'yeah', 'nine', 'ten')[i % 8]; x = shift(take(f'crowd_{w}_{int(rng.integers(12)):02d}'), rng.normal(-1.5, 2.2)); j = int(rng.uniform(0, walla.shape[1])); k = np.arange(j, j+len(x)) % walla.shape[1]; walla[:, k] += pan2(filt(x, 'low', 1500, 1), rng.uniform(-1, 1))*rng.uniform(.2, 1)
walla /= np.sqrt((walla**2).mean()); walla = np.tile(walla, 3)[:, :N]
def ambience():
    n = np.stack([filt(noise(N), 'low', 160, 3)*3.2*.20+bed(N, 220, 900)*(.30+.14*np.sin(2*np.pi*.13*T+c*1.3))*.085+bed(N, 2500, 8000)*.030 for c in range(2)]); BUS['amb'] += n*seg(T, [(0, .55), (26, .45), (30.2, .75), (45, .4), (48, .45), (60, .3)])*.55
    c = walla*seg(T, [(0, .010), (8, .007), (26, .009), (30, .016), (34, .018), (41, .022), (43, .034), (45.6, .036), (46.4, .012), (47.8, .014), (48.4, .040), (51.9, .052), (54, .046), (60, .026)]); BUS['crowd'] += c; SEND['out'] += c*.5
    k = np.array([FLK.get(i, 1.0) for i in range(241)])[np.minimum((T*24).astype(int), 240)]; k = np.convolve(np.pad(k, 100, mode='edge'), np.ones(201)/201, 'valid')[:N]; hum = sum(a*np.sin(2*np.pi*120*j*T+p) for j, a, p in ((1, .5, 0), (2, 1.0, .4), (3, .35, 1.1), (4, .5, 2.0), (6, .22, .7), (8, .16, .1), (10, .10, 2.2)))
    h = seg(T, [(0, 1), (2.74, .9), (2.76, .35), (4, .3), (4.01, .05), (5.99, .05), (6, .7), (8, .5), (8.01, .22), (11.6, .2), (12.2, 0), (60, 0)])*np.where(T < 3, k, 1); BUS['amb'] += np.stack([hum*.8, hum*1.1])*h*.0085
    for a, b, g in ((.05, 2.7, .8), (12.6, 14.8, .55), (17.1, 18.8, .5), (30.6, 34.2, .9), (35.0, 37.4, .8)):                     # drips after the rain
        for _ in range(int((b-a)*5)): z = drip(); put('amb', z, rng.uniform(a, b), g*rng.uniform(.006, .020), rng.uniform(-.9, .9), hall=1.2, tag='drip')
    def wind(t0, t1, lo, hi, g): m = sec(t1-t0); u = np.linspace(0, 1, m); f = lo+(hi-lo)*np.clip(.5+filt(noise(m), 'low', 1.2, 1)*70, 0, 1); z = np.stack([svf(noise(m), f*(1+.1*c), 1.5) for c in (0, 1)])*np.sin(np.pi*np.clip(u*1.0, 0, 1))**.6; put('amb', z, t0, g, tag='wind')
    wind(12.0, 15.1, 260, 900, .030); wind(16.8, 19.1, 260, 1100, .034); wind(26.0, 29.4, 500, 1900, .034); wind(30.0, 34.6, 200, 620, .046); wind(34.4, 37.6, 200, 560, .038); wind(41.8, 46.3, 500, 2200, .050); wind(45.8, 48.4, 220, 620, .044); wind(56.0, 60.0, 180, 420, .018)
    for t0, p0, p1, g in ((.2, -.9, .7, .030), (12.4, .8, -.8, .030), (33.0, -.7, .9, .034)):                                   # cars hissing by on the wet street below
        m = sec(2.4); t = np.linspace(0, 1, m); e = np.sin(np.pi*t)**2.2; put('amb', pan2(svf(noise(m), 700+900*e, .8)*e, p0+(p1-p0)*t), t0-.4, g, tag='car')
    for t0 in (45.9, 56.0): m = sec(3.6); u = np.linspace(0, 1, m); put('amb', np.stack([bed(m, 260, 1100)*(.4+.6*np.sin(np.pi*np.clip(u*1.6-.1*c, 0, 1))**2) for c in (0, 1)])*np.sin(np.pi*u)**.5, t0, .020, tag='sea')
# ================================================================== foley
def step(t0, kind='wet', g=1.0, pan=0.0, size=.34):
    v = rng.uniform(.85, 1.1)*g; put('foley', thud(), t0, .16*v, pan, alley=.25, tag='step')
    if kind == 'wet': put('foley', water(size), t0, .12*v*(size/.34)**.5, pan, alley=.3, tag='step'); put('foley', ring(389*rng.uniform(.94, 1.06), .05, .8, .4), t0+.002, .009*v, pan)
    elif kind == 'grate': put('foley', ring(268*rng.uniform(.95, 1.05), .20, .92), t0, .042*v, pan, alley=.35, tag='grate'); put('foley', ring(611*rng.uniform(.95, 1.05), .07, .9, .5), t0+rng.uniform(.012, .022), .018*v, pan)
    elif kind == 'beam': put('foley', ring(176*rng.uniform(.97, 1.03), .16, .8), t0, .034*v, pan, alley=.3, tag='beam')
def sv(t0, d, f0, f1, g=.030, pan=0.0): put('foley', servo(d, f0, f1), t0, g, pan, alley=.35, tag='servo')
def ch(t0, f0, f1, d, g=.03, pan=0.0): put('vox', chirp(f0, f1, d), t0, g, pan, hall=.35, alley=.3, tag='chirp')
def duck(t, d, r=.16): DUCK.append((t, d, r))
def hit(t0, g, kind='mid', d=.55, pan=0.0):
    f0, f1, dec = dict(small=(118, 52, .20), mid=(122, 42, .42), big=(140, 36, .62), sub=(70, 31, .9))[kind]; put('fx', boom(f0, f1, dec, .4 if kind == 'sub' else 1.0), t0, g, pan, hall=.16, tag='boom '+kind); duck(t0, d, .20 if kind in ('big', 'sub') else .12)
def wh(t0, dur, f0, f1, f2, g, pk=.45, res=1.3, p0=-.5, p1=.5, hall=.25): put('fx', whoosh(dur, f0, f1, f2, pk, res, p0, p1), t0, g, hall=hall, tag='whoosh')
OP, BP = .16, -.16                                                            # orange usually stands right of blue
def act1():
    for t0 in (3/24, 4/24, 6/24, 7/24, 8/24): m = sec(.05); z = filt(noise(m), 'high', 2200)*ad(m, .0005, .009)+np.sign(np.sin(2*np.pi*120*np.arange(m)/SR))*ad(m, .001, .014)*.35; put('fx', z, t0, .075, -.25, hall=.5, tag='spark')
    q = lambda a: at('sh010', a)
    for a, b in ((1.36, 1.60), (1.92, 2.16)): sv(q(a)-.05, .16, 260, 560, .022, OP); step(q(b), 'wet', .62, OP, .20); step(q(b)+.012, 'wet', .5, OP+.06, .16)
    for a in (1.42, 1.98): sv(q(a)-.10, .24, 230, 330, .020, BP); [put('foley', tick(f, .005), q(a)+.03+k*.034, .055, BP, hall=.35, tag='neck') for k, f in enumerate((1500, 1900, 1650))]
    sv(q(2.86), .30, 300, 430, .030, OP); sv(q(2.98), .32, 250, 190, .030, BP); ch(q(3.55), 760, 1080, .10, .034, OP); ch(q(3.86), 520, 400, .12, .038, BP)
    for s, p, f in (('sh020', .1, 1.0), ('sh030', -.1, .84)):                                                                    # eye to eye
        hit(ST[s], .30, 'small', .25); put('fx', ring(523*f, .5, .9, 1.4), ST[s], .020, p, hall=.9, tag='glare'); sv(at(s, .40), .16, 620*f, 360*f, .034, p); put('foley', tick(2100*f, .008), at(s, .60), .075, p, hall=.4)
    for i, t0 in enumerate((4.0, 5.0)): put('ui', boop(65, .22), t0, .050, 0, hall=1.1, tag='screen')
    sv(4.42, .34, 280, 470, .030, OP); wh(4.46, .30, 500, 1600, 700, .05, p0=0, p1=.4); put('ui', shimmer(.8, 3, 77, 96), 4.72, .020, hall=1.2, tag='shimmer'); sv(5.02, .26, 360, 250, .022, BP); put('foley', thud(120, 160, .022, 1.1), at('sh040', 1.52), .16, BP, alley=.5, tag='fist'); put('foley', ring(720, .06, .8, .4), at('sh040', 1.52), .026, BP, alley=.5)
    q = lambda a: at('sh050', a)
    for p, d in ((OP, 0), (BP, .035)):
        sv(q(.10+d), .34, 420, 210, .032, p); step(q(.44+d), 'wet', .42, p, .16); sv(q(.98+d), .20, 220, 380, .034, p); step(q(1.52+d), 'wet', 1.0, p, .55); wh(q(1.50+d), .50, 260, 1500, 500, .13, .25, 1.2, p, p*2.5)
    for k, t0 in enumerate(np.arange(6.0, 7.49, .5)): put('fx', heart(), t0, .20, tag='heart')
    put('fx', rcymbal(.9), 6.62, .040, tag='rcymbal'); put('ui', boop(65, .20), 6.0, .034, hall=1.1, tag='screen'); put('ui', boop(65, .20), 7.0, .034, hall=1.1, tag='screen')
    for tag, p in (('O', OP), ('B', BP)):
        for sh in ('sh060', 'sh080'):
            for a, b, x, y, z, ft, c in F.SHOTS[sh].perf[tag].steps:
                t0 = at(sh, a) if F.SHOTS[sh].tau(0)-.001 <= a <= F.SHOTS[sh].tau(F.SHOTS[sh].dur) else -1
                if t0 >= 0 and not (sh == 'sh080' and t0 < 15.4): step(t0, 'wet', .78, p*(1.6 if sh == 'sh060' else 1), .32)
    for t0, n in zip([8+a for a in F.OPUS_T], (65, 69, 72, 77, 81, 84, 89)):                                                     # OPUS 5.6 lights up letter by letter, climbing the chord
        a, b = tunk(); put('fx', a, t0, .13, -.1, hall=.15, tag='letter'); put('fx', b, t0, .06, -.1, hall=.3); put('ui', bell(n, .55, 1.6, 1.2), t0+.004, .085, -.1, hall=.7, tag='letter bell')
    wh(11.05, .95, 300, 1300, 500, .12, .6, 1.2, -.3, .8)
    q = lambda a: at('sh070', a)
    for p, d in ((OP, .02), (BP, 0)): step(q(1.50)+d, 'wet', .9, p, .5)
    wh(q(1.50)-.10, 1.25, 240, 1500, 380, .24, .22, 1.2, -.5, .3); wh(12.9, 2.0, 170, 420, 240, .13, .5, .9, .5, -.5, .6); put('fx', rcymbal(1.3), 13.62, .050, tag='rcymbal')
    for p, t0 in ((BP, 15+.05), (OP, at('sh080', A.T_D1))): hit(t0, .24, 'mid', .45, p*.5); put('fx', water(.95), t0, .17, p, alley=.3, tag='splash'); put('foley', ring(311, .16, .9), t0+.004, .034, p, alley=.3); sv(t0+.10, .22, 200, 420, .028, p)
def act2():
    q = lambda a: at('sh090', a); step(q(4.27), 'wet', 1.0, .1, .6); wh(q(4.27)-.10, .95, 280, 1900, 520, .24, .24, 1.3, -.6, .5)
    for a, b in ((17.35, .85), (18.05, .75)): wh(a, b, 210, 640, 260, .13, .5, 1.6, .7*(-1)**int(a*10), -.7*(-1)**int(a*10), .5)
    for t0, f, p in ((17.45, 100, -.6), (17.95, 120, .6)): m = sec(1.0); t = np.arange(m)/SR; z = svf(saw(f*(1.02-.04*t)*np.ones(m), .2)+.5*saw(f*2.01*np.ones(m), .4), 700, 1.2)*np.sin(np.pi*t)**2; put('fx', z, t0, .035, p, hall=.4, tag='neon by')         # the two signs hum past
    put('fx', riser(1.15), LAND-1.16, .085, hall=.3, tag='riser'); put('fx', rcymbal(1.0), LAND-1.0, .075, tag='rcymbal')
    hit(LAND, .50, 'big', .70); hit(LAND, .18, 'sub', .3); put('fx', water(1.35), LAND, .25, .05, hall=.2, tag='splash'); put('fx', water(.8), LAND+.05, .11, -.3); put('foley', ring(286, .24, 1.0), LAND+.003, .060, 0, hall=.4, tag='fist'); put('foley', ring(330, .12, .9), LAND+.06, .030, .1, hall=.3)
    sv(LAND+.40, .34, 190, 360, .034, .05); sv(LAND+.66, .24, 380, 520, .022, .05)
    def reel(t0, lock, base, p):
        t, k = t0, 0
        while t < lock-.02: put('ui', tick(base+130*(k % 3), .005), t, .085, p, hall=.12, tag='reel'); t += .032+.055*((t-t0)/max(lock-t0, .01))**1.6; k += 1
    a = 20+.32; reel(a, a+.42, 1700, -.05); put('ui', bell(77, .7), a+.42, .095, -.05, hall=.4, tag='score 8'); put('ui', bell(84, .7), a+.50, .080, .05, hall=.4); put('foley', tick(900, .01), a+.42, .10); sv(20.18, .20, 300, 420, .024); sv(20+1.02, .18, 420, 300, .026); ch(20+1.14, 420, 330, .16, .020, -.05)
    q = lambda a: at('sh110', a); step(21.52, 'wet', .7, 0, .3); hit(q(.10), .20, 'small', .3); put('fx', water(1.0), q(.10), .20, 0, alley=.3, tag='splash')
    t0, t1 = q(.10), q(1.72); m = sec(t1-t0); u = np.linspace(0, 1, m); v = SPEED[int(t0*SR):int(t0*SR)+m]; z = np.stack([svf(noise(m), 900+2600*v*(1-.5*u), .7)*(.55+.45*np.abs(filt(noise(m), 'low', 30))*30) for _ in range(2)])*np.minimum(u/.03, 1)*(1-u)**.6; put('fx', z, t0, .105, alley=.3, tag='plough')
    [step(q(a), 'wet', .30, .45, .10) for a in (.70, 1.15)]; wh(q(1.46), .62, 380, 1500, 500, .15, .5, 1.5, -.5, .5); sv(q(1.55), .30, 260, 640, .030); step(q(1.97), 'wet', .8, 0, .35)
    for k, n in enumerate((72, 77, 81, 84)): put('ui', bell(n, .5, 1.4, 1.1), q(1.97)+k*.045, .040, -.2+.13*k, hall=.5, tag='ta-da')
    a = 24.5+.26; reel(a, a+.42, 2000, .05); put('ui', buzzer(), a+.42, .105, .05, hall=.2, tag='7.9 buzz'); put('ui', bell(76, .25, .9), a+.42, .034, .05, hall=.3); put('foley', tick(900, .01), a+.42, .10); sv(24.5+.16, .20, 320, 450, .024)
    wh(25.5, .50, 300, 1700, 600, .15, .45, 1.2, .1, -.8); step(24.5+1.30, 'wet', .9, 0, .4); step(24.5+1.44, 'wet', .9, -.3, .4)
def act3():
    t0, t1 = 26.0, CLIP; d = TEAR-t0
    put('fx', edges(zipline(d, 300, 560), .05, .05), t0, .072, .15, alley=.3, tag='zip'); put('fx', edges(zipline(d, 255, 505), .05, .05), t0, .055, -.25, alley=.3, tag='zip'); put('fx', edges(pan2(fizz(d-.2, 700), 0), .02, .1), t0, .030, tag='fizz')
    sv(at('sh130', .72), .26, 300, 480, .022, -.2); sv(at('sh130', .98), .24, 420, 260, .022, .2)
    hit(at('sh130', F.TJ), .26, 'small', .45); put('foley', ring(236, .22, 1.0), at('sh130', F.TJ), .085, .2, hall=.3, tag='jolt'); put('fx', pluck(58, 1.2, .994, .35), at('sh130', F.TJ), .16, .1, hall=.3, tag='rope')
    for t in (CLIP, CLIP+.06, CLIP+.16, TEAR, TEAR+.03, TEAR+.09): put('foley', glass(), t+rng.uniform(0, .02), .018, rng.uniform(-.7, .7), hall=.5, tag='bulbs')
    put('fx', squeak(.15, 2900, 2100), CLIP, .085, .1, hall=.3, tag='slip'); put('foley', ring(505, .14, 1.0), CLIP, .075, .1, hall=.3, tag='clamp'); put('fx', fizz(.35, 1500), CLIP, .050, .1); put('fx', squeak(TEAR-CLIP-.06, 520, 780, .8), CLIP+.05, .050, .1, hall=.3, tag='groan'); put('fx', rcymbal(.55), TEAR-.55, .060)
    hit(TEAR, .42, 'big', .1); put('fx', filt(noise(sec(.12)), 'high', 900)*ad(sec(.12), .0004, .012), TEAR, .42, .1, hall=.4, tag='crack'); put('foley', ring(214, .3, 1.0), TEAR, .11, .1, hall=.4, tag='clamp'); put('fx', fizz(.9, 1800), TEAR, .085, .1, hall=.2, tag='sparks'); wh(TEAR+.02, .42, 700, 2600, 500, .24, .3, 1.8, .2, -.9)
    wh(29.92, .52, 900, 520, 240, .20, .35, 1.1, -.3, .3)
    hit(HIT_O, .22, 'mid', 0, .2); put('foley', ring(176, .42, .95, 1.4), HIT_O, .13, .25, hall=.35, tag='tumble')
    for k, (a, g) in enumerate(((.42, .075), (.55, .085), (.68, .06), (.80, .055))): t = at('sh150', a); put('foley', ring((231, 262, 205, 298)[k], .22, .95), t, g, .25+.06*k, hall=.3, tag='tumble'); put('foley', thud(), t, g*1.6, .3)
    hit(HIT_B, .36, 'big', 0, -.2); put('foley', ring(121, .75, .92, 2.4), HIT_B, .17, -.2, hall=.5, tag='edge'); put('foley', ring(347, .20, 1.0), HIT_B+.012, .07, -.2, hall=.4); put('fx', fizz(.6, 900), HIT_B, .04, -.2)
    for t in (30.95, 31.16, 31.33): put('foley', squeak(.07, 1900, 1500), t, .018, -.35, hall=.3, tag='scrabble')
    for t in (HIT_O+.05, HIT_B+.03, HIT_B+.18, HIT_B+.31): put('foley', glass(), t, .016, rng.uniform(-.5, .5), hall=.6)
    q = lambda a: at('sh155', a); step(q(.32), 'grate', .9, .15); step(q(.48), 'grate', .8, .2); put('foley', thud(96, 80, .03, .5), q(.38), .10, .35, hall=.5, tag='wall'); put('ui', bell(77, 1.0, 2.4, .9), q(.385), .030, .3, hall=1.0, tag='one hand away'); put('ui', bell(81, 1.0, 2.4, .9), q(.385)+.09, .024, .3, hall=1.0)
    put('foley', squeak(.13, 2300, 1500), q(.46), .062, -.6, hall=.6, tag='slip'); put('foley', ring(690, .10, .9, .6), q(.50), .030, -.6, hall=.6); sv(q(.62), .34, 360, 250, .034, .2); put('fx', heart(), q(1.05), .22, tag='heart')
def act4():
    q = lambda a: at('sh160', a); put('foley', squeak(.12, 2500, 1700), q(.10), .065, -.1, hall=.5, tag='slip'); step(33.02, 'grate', .8, .3); step(33.13, 'grate', .9, .3); put('foley', thud(58, 60, .06, .5), q(.33), .22, .15, alley=.4, tag='belly')
    d = q(.735)-q(.35); m = sec(d); put('fx', scrape(d, 1.0)*np.linspace(1, .35, m)**.7, q(.35), .085, .15, hall=.25, tag='scrape'); put('fx', fizz(d, 1600), q(.35), .050, .15); put('foley', squeak(.20, 2700, 1300), q(.45), .075, -.1, hall=.6, tag='fingers go'); ch(q(.52), 980, 420, .30, .030, -.15); put('fx', rcymbal(.75), CATCH-.76, .050, tag='rcymbal')
    hit(CATCH, .46, 'big', .0); hit(CATCH, .22, 'sub', .0); put('foley', filt(noise(sec(.09)), 'band', (500, 3800), 1)*ad(sec(.09), .0006, .014), CATCH, .36, 0, hall=.35, tag='hands'); put('foley', ring(262, .5, .9, 1.8), CATCH+.003, .085, .1, hall=.5, tag='hands'); put('ui', bell(65, 1.6, 3.0, .8), CATCH+.01, .050, 0, hall=1.0); put('ui', bell(72, 1.6, 3.0, .8), CATCH+.01, .042, 0, hall=1.0); [put('foley', glass(), CATCH+.02+.05*k, .012, rng.uniform(-.7, .7), hall=.6) for k in range(4)]
    put('foley', squeak(.34, 420, 520, .9), CATCH+.42, .028, .1, hall=.4, tag='creak'); put('foley', squeak(.30, 500, 400, .9), CATCH+.86, .024, .1, hall=.4)
    ch(at('sh170', 1.34), 560, 840, .16, .026, -.05); put('foley', tick(2600, .004), at('sh170', 1.31), .04, 0, hall=.3, tag='blink'); put('fx', heart(), 35.55, .20, tag='heart'); put('fx', heart(), 36.05, .20)
    put('foley', servo(.98, 170, 520, .5)*(1+.35*np.sin(2*np.pi*11*np.arange(sec(.98))/SR)), 36.52, .055, .05, alley=.3, tag='strain'); put('fx', riser(.95), 36.55, .050, tag='riser'); put('foley', squeak(.5, 300, 460, 1.0), 36.8, .026, 0, hall=.3, tag='creak')
    q = lambda a: at('sh180', a); wh(37.46, .62, 260, 1500, 420, .22, .35, 1.2, -.6, .4); sv(37.5, .40, 240, 700, .040); hit(q(.55), .22, 'mid', .3, .2); put('foley', ring(188, .4, .95, 1.4), q(.55), .11, .2, hall=.3, tag='grate'); hit(q(.62), .20, 'mid', .3, -.2); put('foley', ring(164, .4, .95, 1.4), q(.62), .10, -.2, hall=.3, tag='grate'); put('foley', ring(240, .2, .95), q(.78), .05, .2, hall=.3); sv(q(.86), .22, 240, 330, .026, -.2)
    q = lambda a: at('sh185', a); sv(q(.32), .16, 300, 420, .024, OP); sv(q(.36), .16, 260, 360, .024, BP); [put('fx', cough(), q(a), g, p, alley=.3, tag='sputter') for a, g, p in ((.62, .10, OP), (.70, .10, BP), (.76, .13, OP), (.80, .13, BP))]
    for p, d in ((OP, .84), (BP, .875)): m = sec(1.28-d); z = jet(1.30-d, [.5, 1, .85, .95, .7])*(1+.4*np.sin(2*np.pi*13*np.arange(sec(1.30-d))/SR)); put('fx', edges(z, .01, .03), q(d), .060, p, alley=.2, tag='jet')
    t = q(F._bk); m = sec(.5); tt = np.arange(m)/SR; bonk = sum(a*np.sin(2*np.pi*f*(1-.03*np.minimum(tt/.05, 1))*tt)*np.exp(-tt/d) for f, a, d in ((412, 1, .055), (655, .7, .04), (1040, .4, .025), (1730, .2, .015)))*np.minimum(tt/.0006, 1); put('foley', bonk, t, .34, 0, hall=.3, tag='bonk'); put('ui', bell(96, .12, .6), t+.05, .020, -.4, hall=.5); put('ui', bell(100, .12, .6), t+.13, .018, .4, hall=.5); put('ui', bell(93, .12, .6), t+.21, .016, 0, hall=.5)
    for p, a in ((OP, 1.50), (BP, 1.535)): step(q(a), 'grate', 1.0, p); sv(q(a)+.03, .20, 180, 330, .026, p)
    for p, f in ((OP, 330), (BP, 280)): sv(q(1.92), .18, f, f*1.35, .024, p)
    put('foley', thud(130, 60, .02, .6), q(2.14), .12, 0, alley=.4, tag='hold hands'); [put('ui', bell(n, 1.0, 2.2, 1.0), q(2.14)+.075*k, .044, 0, hall=.8, tag='hold hands') for k, n in enumerate((77, 81, 84))]
    sv(q(2.26), .18, 380, 220, .026, OP); sv(q(2.28), .18, 340, 200, .026, BP); put('fx', riser(.9, 174.6), 42-.92, .080, tag='riser')
    for p, a in ((OP, 2.47), (BP, 2.495)): put('fx', cough(), q(a), .20, p, alley=.3, tag='ignite')
    pw = [.2, .9, 1.0, 1.0, .92, .95, 1.0, .95]; put('fx', edges(jet(4.55, pw), .01, .25), q(2.48), .085, .18, alley=.15, hall=.1, tag='jet'); put('fx', edges(jet(4.55, pw), .01, .25), q(2.50), .085, -.18, alley=.15, hall=.1, tag='jet'); hit(42.0, .34, 'mid', .3); wh(41.85, .95, 300, 1900, 600, .24, .25, 1.2, -.2, .2)
    for t0, p in ((43.35, .8), (44.35, -.8)): wh(t0, .8, 300, 1100, 380, .10, .5, 1.3, -p, p)
    q = lambda a: at('sh200', a); wh(45.35, .9, 500, 1500, 300, .17, .4, 1.1, .5, -.3)
    for a, g in ((.42, .12), (.50, .10), (.60, .08)): put('fx', cough(), q(a), g, rng.uniform(-.2, .2), hall=.4, tag='jets die')
    put('ui', shimmer(1.5, 9, 79, 100), 46.35, .016, hall=1.3, tag='moon'); put('fx', heart(), 46.9, .15); put('fx', rcymbal(.9), 48-.92, .070)
    for p, a in ((OP, 1.28), (BP, 1.31)): put('fx', cough(), q(a), .13, p, hall=.2, tag='relight'); put('fx', edges(jet(.70, [.3, .8, .9, .7, .3]), .01, .12), q(a)+.02, .060, p, hall=.1, tag='jet')
    hit(48.0, .26, 'mid', .2); ld = at('sh210', .09)
    for p, d in ((OP, 0), (BP, .03)): step(ld+d, 'beam', 1.25, p); sv(ld+d+.05, .18, 200, 380, .026, p)
    for k in range(6):                                                                                                           # dance steps on the beam, on the half beats
        t = 49.25+.5*k; step(t, 'beam', .55, OP*(-1)**k); step(t+.02, 'beam', .5, BP*(-1)**k)
        if k % 2 == 0: sv(t-.06, .14, 300, 460, .016, OP)
    put('fx', riser(1.95, 87.3), 50.03, .120, tag='riser'); put('fx', rcymbal(1.5), 52-1.52, .120, tag='rcymbal'); sv(51.52, .28, 420, 180, .030); sv(51.80, .16, 220, 700, .034); put('foley', thud(), 51.83, .12)
def countdown():
    """the screen, the town and the two of them count the last ten seconds"""
    w = 'ten nine eight seven six five four three two one'.split()
    for i, k in enumerate(w):
        t = 42.0+i; g = (.040, .042, .044, .050, .030, .030, .055, .075, .085, .100)[i]; put('ui', boop(65 if i < 9 else 72, .20+.02*i), t, g, 0, hall=.9, tag='screen'); d = 2500 if i in (4, 5) else (4200 if i < 4 else 9000)
        put('crowd', crowd(k, 26+4*i, .040, d, 100+i), t-.17, (.13, .15, .17, .21, .13, .13, .34, .60, .74, .90)[i], out=.45, tag='crowd '+k)
        if i >= 7: hit(t, (.18, .22, .26)[i-7], 'mid', .35)
def fireworks():
    """every shell in the picture is heard: hiss going up, crack and body when it opens, echo over the harbour"""
    size = lambda s: float(np.clip(s['R']/58, .55, 1.6))
    for sh, sh_g in (('FW215', .56), ('FW217', .54), ('FW220', .56)):
        t0 = ST[sh.replace('FW', 'sh')]; S = getattr(F, sh).S
        for i, s in enumerate(S):
            t = t0+s['t']+.02; r = s['rise']; p = float(np.clip(-s['p'][1]/170, -.85, .85))*(-1 if sh == 'FW217' else 1); z = size(s)
            if r > .28 and t-r > 51.9: put('fire', launch(r, i), t-r, .050*sh_g, p, out=.5, tag='launch')
            g = .30*z**.55*sh_g*(.80 if s['b'] < 1.4 else 1.0)*(1.0 if i % 3 else 1.12); put('fire', burst(z, s['kind'], 31*i+int(t0)), t, g, p*.8, tag='burst '+s['kind']) if False else put('fire', burst(z, s['kind'], 31*i+int(t0))*pan2(np.ones(1), p*.55)*1.35, t, g, out=.55, tag='burst '+s['kind']); duck(t, .20 if z > .9 else .12, .20)
    hit(FIN, .62, 'big', .55); hit(FIN, .34, 'sub', .2); boomf, _ = sf.read(R+'/snd/fw_boom.flac'); put('fire', shift(boomf, -3), FIN, .30, 0, out=.5, tag='midnight'); show, _ = sf.read(R+'/snd/fw_show.flac'); show = show.T; far = filt(show, 'low', 2600, 1); n = far.shape[1]
    put('fire', far*np.interp(np.arange(n)/SR, [0, .3, 6, 8, 14], [0, 1, .9, .6, .6]), FIN+.35, .085, out=.6, tag='far shells')                    # the rest of the harbour joins in, further away
    for t, p in ((52.0, -.5), (52.02, .5), (52.5, .2), (53.0, -.3), (53.5, .4)): z = filt(noise(sec(.06)), 'band', (500, 6000), 1)*ad(sec(.06), .0005, .008)+thud(180, 200, .015, .4)[:sec(.06)]; put('fx', z, t+.01, .13, p, hall=.4, tag='popper')
    put('fx', horn((41, 48), 1.9), 53.05, .060, -.5, out=1.0, hall=.3, tag='ship'); put('fx', horn((36, 43), 1.6), 54.7, .045, .6, out=1.0, hall=.3, tag='ship')
    q = 54+.58; t, k = q, 0
    while t < 55-.02: put('ui', tick(1700+130*(k % 3), .005), t, .075, (-1)**k*.2, hall=.1, tag='reel'); t += .032+.045*((t-q)/.42)**1.6; k += 1
    for k, (n, p) in enumerate(((77, -.2), (81, -.1), (84, .1), (89, .2))): put('ui', bell(n, .9), 55.0+.03*k, .066, p, hall=.5, tag='20 27')
    put('foley', thud(210, 90, .02, .5), 55.24, .10, 0, alley=.3, tag='heads'); put('ui', shimmer(1.15, 5, 86, 106), 56.36, .024, hall=.9, tag='title'); put('ui', shimmer(.8, 6, 86, 106), 58.05, .024, hall=1.0, tag='glint')
    for a, g in ((1.60, .06), (1.74, .07), (2.0, .09)): m = sec(.05); z = filt(noise(m), 'high', 2200)*ad(m, .0005, .009)+np.sign(np.sin(2*np.pi*120*np.arange(m)/SR))*ad(m, .001, .014)*.35; put('fx', z, 56+a, g, 0, hall=.3, tag='credit neon')
    a, b = tunk(); put('fx', a, 58.0, .12, tag='credit on'); put('ui', bell(77, 1.4, 2.0, .9), 58.0, .040, 0, hall=.8); put('ui', bell(84, 1.4, 2.0, .9), 58.0, .034, 0, hall=.8)
# ================================================================== voices
VO, VB = 'botO_am_puck_', 'botB_af_nova_'; FCH = dict(O=(65, 69, 72), B=(60, 65, 69))
def say(who, word, t0, g=1.0, st=None, mix=.34, pan=None, hall=.12, r=1.0):
    x = robot((VO if who == 'O' else VB)+word, (6 if who == 'O' else 3) if st is None else st, FCH[who], mix, r=r); put('vox', x, t0, g, (OP if who == 'O' else BP) if pan is None else pan, hall=hall, alley=.18, tag=f'{who} {word}')
def laugh(who, t0, g=.05, n=6, seed=1): put('vox', giggle(1020 if who == 'O' else 760, n, 8.5, seed), t0, g, OP if who == 'O' else BP, hall=.25, alley=.25, tag=f'{who} giggle')
def voices():
    say('O', 'ready', 6.55, 1.45); say('B', 'go', 7.34, 1.1); say('O', 'go', 7.38, 1.5)
    say('O', 'whee', 12.42, .72, 2.5, hall=.4, r=2.2); ch(12.30, 520, 1250, .34, .030, BP); ch(12.72, 1250, 640, .80, .024, BP)
    q = at('sh110', 1.97); [ch(q+d, f0, f1, .10, .055, 0) for d, f0, f1 in ((.02, 700, 720), (.16, 880, 900), (.30, 1046, 1420))]; laugh('O', at('sh120', .95), .060, 4)
    say('B', 'uhoh', at('sh130', F.TJ)+.03, 1.05, pan=-.1); say('B', 'whoa', 30.0, .95, pan=-.25); ch(30.03, 1300, 480, .34, .045, .2)
    say('O', 'gotyou', CATCH+.42, 1.6, pan=.1); ch(at('sh170', 1.42), 700, 1050, .14, .030, -.05); ch(37.50, 420, 980, .30, .050, OP)
    laugh('B', at('sh180', 1.05), .062, 5, 2); laugh('O', at('sh180', 1.05)+.22, .058, 5, 3); say('O', 'ow', at('sh185', F._bk)+.07, 1.05); ch(at('sh185', F._bk)+.12, 900, 380, .22, .050, BP)
    ch(41.16, 760, 1100, .10, .035, OP); ch(41.28, 620, 930, .10, .035, BP); say('O', 'whee', 42.22, .70, 4, r=1.8, hall=.3); ch(42.30, 600, 1500, .42, .035, BP)
    for w, t in (('three', 49.0), ('two', 50.0), ('one', 51.0)): say('O', w, t-.03, 1.55); say('B', w, t-.02, .75, r=.72)
    say('O', 'yay', 52.62, .9, hall=.3); laugh('B', 52.85, .06, 6, 5); laugh('O', 55.30, .05, 5, 6)
    say('O', 'hny', 56.40, 2.15, pan=.08, r=1.32, mix=.26); say('B', 'hny', 56.41, .55, pan=-.08, r=.745, mix=.26); say('O', 'y27', 57.42, 2.0, pan=.06, r=1.10, mix=.26); say('B', 'y27', 57.43, .60, pan=-.1, r=.707, mix=.26)
def cheer():
    put('crowd', crowd('hny', 60, .055, 10000, 300), 52.32, 1.15, out=.5, tag='crowd hny'); r = np.random.default_rng(12)
    for i in range(120):
        w = ('woo', 'yeah', 'wow', 'hey')[i % 4]; t = 52.02+min(r.gamma(1.6, 1.05), 6.5); x = shift(take(f'crowd_{w}_{int(r.integers(12)):02d}'), r.normal(1.0, 2.6)); put('crowd', pan2(filt(x, 'low', r.uniform(2200, 7000), 1), r.uniform(-.95, .95)), t, .20*r.uniform(.4, 1)*np.exp(-(t-52)/6), out=.7, tag='cheer')
    m = sec(6.5); t = np.arange(m)/SR; z = np.stack([sum(svf(pink(m), f*(1+.05*np.sin(2*np.pi*.7*t+c)), 5)*a for f, a in ((620, 1), (1080, .8), (2500, .35))) for c in (0, 1)])*np.interp(t, [0, .25, 1.6, 3.5, 6.5], [0, 1, .8, .45, .0])*(1+.25*filt(noise(m), 'low', 5)*60); put('crowd', z, 51.98, .050, out=.6, tag='roar')
    for t0, f0, f1, f2, p in ((52.9, 1500, 2700, 1900, -.6), (53.9, 1700, 3000, 2100, .7), (55.3, 1400, 2500, 1700, .3)): m = sec(.62); u = np.linspace(0, 1, m); f = np.interp(u, [0, .35, .5, 1], [f0, f1, f0*1.1, f2]); put('crowd', edges(np.sin(2*np.pi*np.cumsum(f)/SR)*np.sin(np.pi*u)**.6+.15*svf(noise(m), f, 6), .01, .05), t0, .018, p, out=1.0, tag='whistle')
# ================================================================== mix
def lufs(x, gate=True):
    """loudness, BS.1770"""
    s1 = np.array([[1.53512485958697, -2.69169618940638, 1.19839281085285, 1, -1.69065929318241, .73248077421585]]); s2 = np.array([[1, -2, 1, 1, -1.99004745483398, .99007225036621]]); y = sosfilt(s2, sosfilt(s1, x, axis=-1), axis=-1); w, h = int(.4*SR), int(.1*SR); c = np.concatenate([[0], np.cumsum((y**2).sum(0))]); e = np.array([(c[i+w]-c[i])/w for i in range(0, x.shape[1]-w, h)]); l = -.691+10*np.log10(e+1e-12)
    if not gate: return l
    g = e[l > -70]; r = -.691+10*np.log10(g.mean())-10; g = e[(l > -70) & (l > r)]; return -.691+10*np.log10(g.mean())
@njit(cache=True)
def _rel(g, a):
    y = g.copy()
    for i in range(1, len(g)): y[i] = min(g[i], a*y[i-1]+(1-a)*g[i]) if g[i] >= y[i-1] else g[i]
    return y
def limit(x, ceil, look=.003, rel=.08):
    from scipy.ndimage import maximum_filter1d
    up = np.abs(resample_poly(x, 4, 1, axis=1)); pk = up[:, :x.shape[1]*4].reshape(2, -1, 4).max(2).max(0); n = int(look*SR); pk = maximum_filter1d(pk, 2*n+1); g = _rel(np.minimum(1, ceil/np.maximum(pk, 1e-9)), np.exp(-1/(rel*SR))); return x*np.convolve(np.pad(g, (n, n), mode='edge'), np.ones(2*n+1)/(2*n+1), 'valid')
def comp(x, thr, ratio, att=.012, rel=.18):
    """slow glue on the whole mix"""
    e = np.sqrt(np.maximum(filt((x**2).mean(0), 'low', 25, 1), 1e-9)); g = np.minimum(1, (e/thr)**(1/ratio-1)); return x*_rel(g, np.exp(-1/(rel*SR)))
if __name__ == '__main__':
    for f in (ambience, act1, act2, act3, act4, countdown, fireworks, voices, cheer): t = time.time(); f(); print(f.__name__, round(time.time()-t, 1), 's', flush=True)
    slow = np.clip(2**np.interp(SPEED, [.30, .45, .75, .95], [11.3, 12.1, 13.6, 14.3]), 200, 20000)                              # slow motion dulls everything that belongs to the world
    for k in ('foley', 'fx'): BUS[k] = np.stack([_svf(np.ascontiguousarray(BUS[k][c]), slow, 1/.72, SR, 0) for c in range(2)])
    BUS['fire'] = filt(BUS['fire'], 'high', 48, 2)
    IR = dict(hall=(reverb_ir(2.9, .028, .45, 1), .50), alley=(reverb_ir(1.25, .010, .55, 2), .42), out=(reverb_ir(2.4, .045, .28, 3, 4.0, ((.19, 1.0, 2600), (.37, .8, 1800), (.62, .55, 1200), (.98, .35, 800)), 3), .50)); wetb = {k: np.stack([fftconvolve(SEND[k][c], ir[c])[:N] for c in range(2)])*g for k, (ir, g) in IR.items()}
    d = np.ones(N)
    for t0, a, r in DUCK: k = T-t0; d = np.minimum(d, 1-a*np.where(k < -.004, 0, np.minimum((k+.004)/.004, 1)*np.exp(-np.maximum(k-.03, 0)/r)))
    vx = np.sqrt(np.maximum(filt((BUS['vox']**2).mean(0), 'low', 6, 1), 0)); d *= 1/(1+11.0*np.clip(vx, 0, .07)); d2 = 1/(1+9.0*np.clip(vx, 0, .09))                      # the song steps back a little when they talk
    talk = seg(T, [(0, 1), (48.9, 1), (48.97, .80), (49.35, .80), (49.5, 1), (49.9, 1), (49.97, .80), (50.35, .80), (50.5, 1), (50.9, 1), (50.97, .80), (51.35, .80), (51.5, 1), (56.2, 1), (56.36, .54), (56.75, .56), (57.0, .76), (57.38, .74), (57.95, .72), (58.0, .88), (58.5, .90), (58.8, 1), (60, 1)])      # room for the words that matter
    d *= talk; d2 = d2*talk
    G = dict(music=.98, amb=1.0, foley=1.25, fx=1.05, ui=1.10, fire=1.10, vox=1.15, crowd=.95); st = {k: BUS[k]*G[k]*(d if k == 'music' else (d2 if k in ('fire', 'crowd', 'fx') else 1)) for k in BUS}; st['rooms'] = wetb['hall']+wetb['alley']+wetb['out']
    mix = sum(st.values()); mix = filt(mix, 'high', 30, 3); mid, side = (mix[0]+mix[1])/2, (mix[0]-mix[1])/2; side = filt(side, 'high', 120, 2); mix = np.stack([mid+side, mid-side])*seg(T, [(0, 0), (.04, 1), (59.35, 1), (59.985, 0), (60, 0)])**1.3
    g0 = db(-15.5-lufs(mix)); mix = comp(mix*g0, .22, 1.8); CE = db(-1.2)
    for _ in range(4): mix = limit(mix*db(-14.0-lufs(mix)), CE)
    out = next((a for a in sys.argv[1:] if not a.startswith('-')), R+'/snd/film.wav'); sf.write(out, np.clip(mix, -1, 1).T, SR, subtype='PCM_24'); os.makedirs(R+'/snd/stems', exist_ok=True)
    for k, x in st.items(): sf.write(f'{R}/snd/stems/{k}.wav', np.clip(x*g0, -1, 1).T.astype(np.float32), SR, subtype='PCM_16')
    tp = 20*np.log10(np.abs(resample_poly(mix, 4, 1, axis=1)).max()); print('LUFS %.2f' % lufs(mix), 'true peak %.2f dB' % tp, 'length', mix.shape[1]/SR, 'took', round(time.time()-T0, 1), 's')
    if '-v' in sys.argv:
        for k in BUS: q = sorted([a for a in LOG if a[0] == k], key=lambda a: -a[3])[:16]; print(k, ' '.join(f'{n}@{t}:{v}' for _, n, t, v in q))
        L = {k: lufs(x*g0+1e-9, False) for k, x in st.items()}; M = lufs(mix, False); print('  t   mix  '+' '.join(f'{k[:6]:>6s}' for k in st))
        for t in range(0, 119): i = min(t*5, len(M)-1); print(f'{t/2:4.1f} {M[i]:6.1f} '+' '.join(f'{L[k][i]:6.0f}' for k in st))
