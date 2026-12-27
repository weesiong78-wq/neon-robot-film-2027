"""Neon city after the rain: materials, facades, signs, roofs and set dressing."""
import bpy, numpy as np, json, os, sys, math
sys.path.insert(0, os.path.dirname(__file__))
from bl import *; from kit import *; import kit, anim as A
R_ = os.path.join(os.path.dirname(__file__), '..')
SG = json.load(open(R_+'/tex3/signs.json')); ZS = -26.0
YP, YM = 4.8, -5.2                              # party walls that bound the roof valley
def load(n, nc=False):
    im = bpy.data.images.load(os.path.abspath(f'{R_}/tex3/{n}')); im.colorspace_settings.name = 'Non-Color' if nc else ('Linear Rec.709' if n.endswith('exr') else 'sRGB'); return im

# ------------------------------------------------------------------ materials
def wet_rough(g, r, n):
    """rain film: upward faces are glossier"""
    up = g.smooth(g.xyz(g.geo('Normal'))[2], .3, .9); return g.mul(g.add(r, g.mul(g.sub(n, .5), .30)), g.mixf(up, 1.0, .42))
def m_wall(name, col, tile=None):
    g = G(name); p = g.geo('Position'); s = g.xyz(p); u = g.add(s[0], s[1])
    n1 = g.noise(p, .55, 4, .6); n2 = g.noise(g.vec(g.mul(u, 5.5), g.mul(s[2], .22), 0), 1.0, 3, .6, dim='2D'); n3 = g.noise(p, 9, 3, .6)
    c = g.mix(g.smooth(n1, .3, .72), tuple(x*.55 for x in col), col); st = g.smooth(n2, .46, .70)
    c = g.mix(g.mul(st, .55), c, tuple(x*.22 for x in col)); c = g.mix(g.mul(g.smooth(n3, .55, .8), .35), c, (.02, .018, .015))
    h = g.mul(n3, .004); r = g.add(g.mixf(st, .50, .20), g.mul(g.sub(n3, .5), .2))
    if tile:
        w, hh, gap = tile
        fu, fv = g.m('FRACT', g.m('DIVIDE', u, w)), g.m('FRACT', g.m('DIVIDE', s[2], hh))
        e = g.m('MINIMUM', g.mul(g.m('MINIMUM', fu, g.sub(1, fu)), w), g.mul(g.m('MINIMUM', fv, g.sub(1, fv)), hh)); j = g.smooth(e, gap*.5, gap); h = g.add(g.mul(j, .003), g.mul(n3, .0012)); c = g.mix(j, tuple(x*.18 for x in col), c); r = g.add(g.mixf(st, .30, .14), g.mul(g.sub(n3, .5), .2))
    return g.surf(g.bsdf(Base_Color=c, Roughness=r, Normal=g.bump(h, 1.0, .8)))
def m_basic(name, col, rough, metal=0.0, coat=0.0, var=.35, sc=14, nz=1.0):
    g = G(name); p = g.geo('Position'); n = g.noise(p, sc, 3, .6); c = g.mix(g.smooth(n, .3, .75), tuple(x*(1-var) for x in col), col)
    return g.surf(g.bsdf(Base_Color=c, Metallic=metal, Roughness=wet_rough(g, rough, n), Coat_Weight=coat, Coat_Roughness=.10, Normal=g.bump(n, .0015*nz, .5)))
def m_metal(name, col, rough, rust=.3):
    g = G(name); p = g.geo('Position'); n = g.noise(p, 7, 5, .65); n2 = g.noise(p, 70, 2, .5); k = g.mul(g.smooth(n, .56, .72), rust)
    c = g.mix(k, col, (.11, .035, .012)); return g.surf(g.bsdf(Base_Color=c, Metallic=g.sub(1, k), Roughness=wet_rough(g, g.mixf(k, rough, .75), n2), Normal=g.bump(n2, .0006, .5)))
def m_window(k=1.0):
    g = G('window'); im = load('windows.png'); t = g.img(im, g.tc('UV'), ext='EXTEND'); gl = g.attr('glow'); p = g.geo('Position')
    m = g.surf(g.bsdf(Base_Color=(.010, .012, .015), Roughness=.055, IOR=1.5, Normal=g.bump(g.noise(p, 2.2, 2, .5), .02, .22), Emission_Color=t, Emission_Strength=g.mul(gl, k))); m.cycles.emission_sampling = 'NONE'; return m
def m_sign(name, sampled, k=1.0):
    g = G(name); im = bpy.data.images.get('signs.png') or load('signs.png'); t = g.img(im, g.tc('UV'), ext='EXTEND')
    m = g.surf(g.bsdf(Base_Color=(.02, .02, .02), Roughness=.16, Emission_Color=t, Emission_Strength=g.mul(g.attr('glow'), k))); m.cycles.emission_sampling = 'FRONT' if sampled else 'NONE'; return m
def m_emit(name, col, sampled=False, k=1.0):
    g = G(name); m = g.surf(g.emit(col, g.mul(g.attr('glow'), k))); m.cycles.emission_sampling = 'FRONT' if sampled else 'NONE'; return m
def m_leaf():
    g = G('leaf'); r = g.attr('rnd'); c = g.mix(r, (.025, .10, .022), (.075, .17, .035)); return g.surf(g.bsdf(Base_Color=c, Roughness=.28, Coat_Weight=.5, Coat_Roughness=.06))
RIP = {}
def m_floor(name, x0, S, ripple=True):
    g = G('floor_'+name); s = g.xyz(g.geo('Position')); uv = g.vec(g.m('DIVIDE', g.sub(s[0], x0), S), g.m('DIVIDE', g.sub(s[1], YM), S), 0)
    im = load(f'roof_{name}.exr', True); t = g.t.nodes.new('ShaderNodeTexImage'); t.image = im; t.extension = 'EXTEND'; t.interpolation = 'Cubic'; g.put(t.inputs[0], uv)
    q = g.t.nodes.new('ShaderNodeSeparateColor'); g.put(q.inputs[0], t.outputs[0]); h, w, tone = q.outputs
    water = g.smooth(w, 0.0, .07); damp = g.smooth(w, -.42, .02); paint = g.smooth(tone, 1.2, 1.5)
    n = g.noise(g.geo('Position'), 2.3, 4, .6); v = g.m('MAXIMUM', g.add(g.mul(g.m('MINIMUM', tone, 1.0), .150), -.012), .006)
    c = g.mix(1.0, g.vec(v, v, v), (1.0, .96, .92), 'MULTIPLY'); c = g.mix(paint, c, (.52, .30, .02)); c = g.mix(g.mul(damp, .55), c, (.012, .012, .014)); c = g.mix(g.mul(water, .45), c, (.006, .008, .010))
    ro = g.mixf(damp, g.add(.34, g.mul(g.sub(n, .5), .42)), .15); ro = g.mixf(water, g.m('MAXIMUM', ro, .10), .012)
    nb = g.bump(g.mul(h, .01), 1.0, g.sub(1.0, water))
    if ripple:
        ri = bpy.data.images.new('ripple_'+name, 1024, 1024, float_buffer=True, alpha=False); ri.colorspace_settings.name = 'Non-Color'; ri.pixels.foreach_set(np.zeros(1024*1024*4, np.float32)); RIP[name] = ri
        rt = g.img(ri, uv, interp='Cubic', ext='EXTEND'); nb = g.bump(g.mul(rt, .001), 1.0, water, nb)
    return g.surf(g.bsdf(Base_Color=c, Roughness=ro, Normal=nb, IOR=1.40))
def m_street():
    g = G('street'); p = g.geo('Position'); n = g.noise(p, .35, 4, .6); n2 = g.noise(p, 9, 3, .6); pud = g.smooth(n, .47, .55)
    return g.surf(g.bsdf(Base_Color=g.mix(n2, (.012, .012, .014), (.030, .030, .033)), Roughness=g.mixf(pud, .30, .05), Normal=g.bump(n2, .01, g.sub(1, pud))))
def m_tower():
    g = G('tower'); t = g.img(load('towers.exr'), g.tc('UV')); r = g.attr('rnd'); m = g.surf(g.emit(t, g.attr('glow'))); m.cycles.emission_sampling = 'NONE'; return m
NEON = dict(n_mag=(1.0, .055, .42), n_pink=(1, .22, .55), n_cyan=(.05, .70, 1.0), n_teal=(.04, 1.0, .72), n_amber=(1.0, .42, .06), n_red=(1.0, .045, .03), n_violet=(.36, .10, 1.0), n_white=(1, .86, .72), n_green=(.12, 1.0, .25))
def materials():
    M = dict(w_grey=m_wall('w_grey', (.20, .20, .21), (.30, .10, .006)), w_cream=m_wall('w_cream', (.30, .25, .18), (.12, .12, .006)), w_teal=m_wall('w_teal', (.09, .19, .19), (.24, .24, .008)), w_brick=m_wall('w_brick', (.24, .085, .055), (.23, .075, .008)),
        w_dark=m_wall('w_dark', (.075, .078, .09)), w_pink=m_wall('w_pink', (.32, .16, .15)), conc=m_wall('conc', (.21, .21, .20)), trim=m_basic('trim', (.12, .12, .125), .5), frame=m_basic('frame', (.05, .052, .058), .32, .6),
        window=m_window(), black=m_basic('black', (.004, .004, .005), .4), dark=m_basic('dark', (.02, .02, .023), .42), ac=m_basic('ac', (.46, .45, .41), .42, var=.45, sc=5), metal_g=m_metal('metal_g', (.42, .43, .45), .34, .55), metal_d=m_metal('metal_d', (.07, .07, .08), .42, .6), steel=m_metal('steel', (.62, .62, .64), .16, .0),
        pipe=m_basic('pipe', (.30, .31, .30), .36, coat=.3), cable=m_basic('cable', (.012, .012, .013), .40), foam=m_basic('foam', (.30, .30, .29), .6), soil=m_basic('soil', (.030, .020, .012), .7), wood=m_basic('wood', (.17, .085, .035), .5, sc=9), cream_p=m_basic('cream_p', (.52, .47, .38), .34, coat=.4), taxi=m_basic('taxi', (.62, .36, .02), .34, coat=.4), red_p=m_basic('red_p', (.55, .03, .025), .28, coat=.6), blue_p=m_basic('blue_p', (.03, .13, .42), .30, coat=.5),
        teal_p=m_basic('teal_p', (.03, .26, .26), .34, coat=.4), awn_g=m_basic('awn_g', (.03, .22, .13), .4), awn_r=m_basic('awn_r', (.38, .05, .04), .4), awn_b=m_basic('awn_b', (.04, .12, .32), .4), cloth_w=m_basic('cloth_w', (.55, .54, .52), .8), cloth_r=m_basic('cloth_r', (.50, .07, .08), .8), cloth_b=m_basic('cloth_b', (.08, .16, .42), .8), leaf=m_leaf(),
        sign=m_sign('sign', True), sign_far=m_sign('sign_far', False), bulb=m_emit('bulb', (1.0, .50, .16)), lamp=m_emit('lamp', (1.0, .62, .30), True), lamp_c=m_emit('lamp_c', (.62, .86, 1.0), True), red_l=m_emit('red_l', (1, .02, .01)), head_l=m_emit('head_l', (1, .86, .66)), tail_l=m_emit('tail_l', (1, .03, .015)), street=m_street(), tower=m_tower())
    for k, c in NEON.items(): M[k] = m_emit(k, c)
    g = G('hero_tube'); M['hero_tube'] = g.surf(g.emit((1, .22, .55), g.mul(g.attr('glow'), g.value('flick', 1.0)))); M['hero_tube'].cycles.emission_sampling = 'NONE'
    M['floor_A'] = m_floor('A', -10, 10); M['floor_B'] = m_floor('B', 6, 10); M['floor_C'] = m_floor('C', 17.15, 10); return M

# ------------------------------------------------------------------ facades
class Face:
    """local frame on a wall: u to the right (seen from outside), z up, w outward"""
    def __init__(s, b, o, u, rng): s.b = b; s.o = np.array(o, float); s.u = np.array([*u, 0.], float); s.n = np.cross(s.u, [0, 0, 1.]); s.M = basis(s.o, s.u, -s.n, [0, 0, 1.]); s.rng = rng
    def P(s, u, z, w=0.): return s.o+s.u*u+np.array([0, 0, z])+s.n*w
    def bx(s, u0, u1, z0, z1, w0, w1, m, **k): s.b.box((u0, -w1, z0), (u1, -w0, z1), m, s.M, **k)
    def q(s, u0, u1, z0, z1, w, m, **k): s.b.quad(s.P(u0, z0, w), s.P(u1, z0, w), s.P(u1, z1, w), s.P(u0, z1, w), m, **k)
    def hole(s, U0, U1, Z0, Z1, u0, u1, z0, z1, dep, wm, rm):
        s.q(U0, u0, Z0, Z1, 0, wm); s.q(u1, U1, Z0, Z1, 0, wm); s.q(u0, u1, Z0, z0, 0, wm); s.q(u0, u1, z1, Z1, 0, wm); P = s.P; b = s.b
        b.quad(P(u0, z0, -dep), P(u0, z0, 0), P(u0, z1, 0), P(u0, z1, -dep), rm); b.quad(P(u1, z0, 0), P(u1, z0, -dep), P(u1, z1, -dep), P(u1, z1, 0), rm); b.quad(P(u0, z0, 0), P(u0, z0, -dep), P(u1, z0, -dep), P(u1, z0, 0), rm); b.quad(P(u0, z1, -dep), P(u0, z1, 0), P(u1, z1, 0), P(u1, z1, -dep), rm)
    def pane(s, u0, u1, z0, z1, w, lit):
        r = s.rng; i = r.integers(64); gx, gy = i % 8, i//8; e = .004; uv = (gx/8+e, 1-(gy+1)/8+e, (gx+1)/8-e, 1-gy/8-e); s.q(u0, u1, z0, z1, w, 'window', uvr=uv, glow=lit)
def lit_level(r, p=.52): return float(r.choice([.9, 1.6, 2.6, 4.2], p=[.3, .35, .25, .1])) if r.random() < p else float(r.choice([0, .03, .10]))
def tenement(f, W, z0, z1, wall, p=.55, fh=2.9, bw=2.7, lod=0, clutter=1.0):
    r = f.rng; nb = max(1, round(W/bw)); bw = W/nb; nf = max(1, round((z1-z0)/fh)); fh = (z1-z0)/nf; aw = r.choice(['awn_g', 'awn_r', 'awn_b', 'metal_g'])
    kinds = r.choice(3, nb, p=[.55, .25, .20])
    for j in range(nf):
        Z = z0+j*fh
        f.bx(0, W, Z-.06, Z+.06, 0, .07, 'trim')
        for i in range(nb):
            U = i*bw; k = kinds[i]; ww = bw*(.62 if k == 0 else .74 if k == 1 else .40); hh = 1.42 if k != 2 else 1.0; u0 = U+(bw-ww)/2; a = Z+(.92 if k != 2 else 1.15); L_ = lit_level(r, p)
            f.hole(U, U+bw, Z, Z+fh, u0, u0+ww, a, a+hh, .16, wall, 'trim'); np_ = 2 if ww > 1.3 else 1
            for q in range(np_): f.pane(u0+ww*q/np_, u0+ww*(q+1)/np_, a, a+hh, -.13, L_)
            if lod < 2:
                t = .035
                for q in range(np_+1): x = u0+ww*q/np_; f.bx(x-t/2 if 0 < q < np_ else (x if q == 0 else x-t), x+t/2 if 0 < q < np_ else (x+t if q == 0 else x), a, a+hh, -.13, -.09, 'frame')
                f.bx(u0, u0+ww, a, a+t, -.13, -.09, 'frame'); f.bx(u0, u0+ww, a+hh-t, a+hh, -.13, -.09, 'frame'); f.bx(u0, u0+ww, a+hh*.70, a+hh*.70+t*.8, -.13, -.095, 'frame'); f.bx(u0-.06, u0+ww+.06, a-.06, a, 0, .10, 'trim')
                if r.random() < .55*clutter:
                    m = MB(); m.merge(ac_unit(r, .78, .30, .52) if lod == 0 else _acbox(), np.eye(4)); u = u0+r.uniform(.4, max(.41, ww-.4)); f.b.merge(m, f.M@Tm((u, -.17, Z+.22))@Rzm(-np.pi/2)); f.bx(u-.36, u-.32, Z+.10, Z+.22, 0, .34, 'metal_d'); f.bx(u+.32, u+.36, Z+.10, Z+.22, 0, .34, 'metal_d')
                e = r.random()
                if e < .22*clutter:
                    for q in np.linspace(u0-.02, u0+ww+.02, int(ww/.13)): f.bx(q-.006, q+.006, a-.05, a+hh+.05, .26, .272, 'metal_d')
                    for zz in (a-.05, a+hh*.5, a+hh+.05):
                        f.bx(u0-.03, u0+ww+.03, zz-.008, zz+.008, .255, .275, 'metal_d'); f.bx(u0-.03, u0-.015, zz-.008, zz+.008, 0, .27, 'metal_d'); f.bx(u0+ww+.015, u0+ww+.03, zz-.008, zz+.008, 0, .27, 'metal_d')
                elif e < .50*clutter:
                    P = f.P; a2 = a+hh+.10; f.b.quad(P(u0-.12, a2-.20, .62), P(u0+ww+.12, a2-.20, .62), P(u0+ww+.12, a2+.10, 0), P(u0-.12, a2+.10, 0), aw); f.b.quad(P(u0-.12, a2+.09, 0), P(u0+ww+.12, a2+.09, 0), P(u0+ww+.12, a2-.21, .62), P(u0-.12, a2-.21, .62), aw); f.bx(u0-.12, u0+ww+.12, a2-.27, a2-.19, .61, .625, aw)
                elif e < .64*clutter:
                    f.b.cyl(f.P(u0, a+.10, .60), f.P(u0+ww, a+.10, .60), .012, 'metal_g', seg=5)
                    for q in np.arange(u0+.08, u0+ww-.30, .38): f.q(q, q+r.uniform(.2, .34), a+.10-r.uniform(.3, .62), a+.10, .60, r.choice(['cloth_w', 'cloth_r', 'cloth_b']))
    if lod < 2:
        for i in range(0, nb+1, 2):
            x = min(max(i*bw, .12), W-.12)+r.uniform(-.05, .05); f.b.cyl(f.P(x, z0, .09), f.P(x, z1, .09), .05, 'pipe', seg=8, caps=False)
            if r.random() < .6: f.b.cyl(f.P(x+.14, z0, .06), f.P(x+.14, z1, .06), .022, 'cable', seg=5, caps=False)
    f.bx(-.04, W+.04, z1, z1+.55, -.22, .06, 'conc')
_ACB = None
def _acbox():
    global _ACB
    if _ACB is None: b = MB(); b.box((-.15, -.38, .05), (.15, .38, .56), 'ac'); b.lathe([(0, 0), (.20, 0)], 'black', Tm((.152, -.09, .30))@Rym(np.pi/2), 14); _ACB = b
    return _ACB
def balcony(f, W, z0, z1, wall, p=.6, fh=3.0, bw=3.3, lod=0):
    r = f.rng; nb = max(1, round(W/bw)); bw = W/nb; nf = max(1, round((z1-z0)/fh)); fh = (z1-z0)/nf
    for j in range(nf):
        Z = z0+j*fh
        for i in range(nb):
            U = i*bw; L_ = lit_level(r, p); f.hole(U, U+bw, Z, Z+fh, U+.35, U+bw-.35, Z+.05, Z+2.35, .12, wall, 'trim'); w = (bw-.70)/3
            for q in range(3): f.pane(U+.35+q*w, U+.35+(q+1)*w, Z+.05, Z+2.35, -.10, L_*(1 if q != 1 else .85)); f.bx(U+.33+q*w, U+.37+q*w, Z+.05, Z+2.35, -.10, -.06, 'frame')
            D = .95; f.bx(U+.08, U+bw-.08, Z-.12, Z+.02, 0, D, 'conc'); s = r.random()
            if s < .5:
                f.bx(U+.08, U+bw-.08, Z+.92, Z+.97, D-.05, D, 'metal_d')
                for q in np.arange(U+.10, U+bw-.08, .14 if lod == 0 else .28): f.bx(q, q+.018, Z+.02, Z+.92, D-.035, D-.017, 'metal_d')
                for e in (U+.08, U+bw-.11): f.bx(e, e+.03, Z+.92, Z+.97, 0, D, 'metal_d')
            else: f.bx(U+.08, U+bw-.08, Z+.02, Z+.90, D-.09, D, wall); f.bx(U+.08, U+.17, Z+.02, Z+.90, 0, D, wall); f.bx(U+bw-.17, U+bw-.08, Z+.02, Z+.90, 0, D, wall)
            if lod == 0:
                if r.random() < .55: leaves(f.b, r, f.P(U+r.uniform(.5, bw-.5), Z+.75, D-.22), (.25, .25), 26, .42)
                if r.random() < .5: f.b.merge(ac_unit(r, .78, .30, .52), f.M@Tm((U+bw-.75, -.30, Z+.02))@Rzm(-np.pi/2))
                if r.random() < .5:
                    for q in np.arange(U+.4, U+bw-.7, .42): f.q(q, q+r.uniform(.22, .36), Z+1.55-r.uniform(.4, .8), Z+1.95, D-.25, r.choice(['cloth_w', 'cloth_r', 'cloth_b']))
                if r.random() < .35 and L_ > .5: f.b.box(f.P(U+bw/2-.08, Z+2.62, .40)-.06, f.P(U+bw/2+.08, Z+2.70, .40)+.06, 'bulb', glow=6)
    for i in range(nb+1): f.bx(max(i*bw-.09, 0), min(i*bw+.09, W), z0, z1, 0, .26, 'conc')
    f.bx(-.04, W+.04, z1, z1+.7, -.22, .10, 'conc')
def office(f, W, z0, z1, wall='w_dark', p=.45, fh=3.5, bw=1.5, lod=0, strip=None):
    r = f.rng; nb = max(1, round(W/bw)); bw = W/nb; nf = max(1, round((z1-z0)/fh)); fh = (z1-z0)/nf
    for j in range(nf):
        Z = z0+j*fh; on = r.random() < p; f.q(0, W, Z, Z+.95, 0, wall); f.q(0, W, Z+.95, Z+fh, -.05, 'black'); lv = float(r.choice([1.2, 2.0, 3.0])); tile = r.integers(64)
        for i in range(nb): f.pane(i*bw+.04, (i+1)*bw-.04, Z+1.0, Z+fh-.08, -.03, lv*(r.random() > .14) if on else (.05 if r.random() > .10 else 1.6)); f.bx(i*bw-.03, i*bw+.03, Z+.95, Z+fh, -.05, .07, 'frame')
        if strip and j % 3 == 0: f.bx(0, W, Z-.03, Z+.03, .07, .11, strip, glow=7)
    f.bx(-.04, W+.04, z1, z1+.8, -.22, .10, wall)
def building(name, x0, x1, y0, y1, zt, faces, M, coll, seed, wall='w_grey', zb=ZS, **kw):
    """faces: dict side -> (style, options). sides are '+x','-x','+y','-y'"""
    b = MB(); rng = np.random.default_rng(seed); st = dict(ten=tenement, bal=balcony, off=office)
    fr = {'+x': ((x1, y0), (0, 1), y1-y0), '-x': ((x0, y1), (0, -1), y1-y0), '+y': ((x1, y1), (-1, 0), x1-x0), '-y': ((x0, y0), (1, 0), x1-x0)}
    for s in ('+x', '-x', '+y', '-y'):
        o, u, W = fr[s]
        if s in faces:
            sty, op = faces[s]; op = dict(op); zz = op.pop('z0', zb); f = Face(b, (*o, 0), u, rng); st[sty](f, W, zz, zt, op.pop('wall', wall), **op)
            if zz > zb+.1: f.q(0, W, zb, zz, 0, wall)
        else: f = Face(b, (*o, 0), u, rng); f.q(0, W, zb, zt+.5, 0, wall)
    b.quad((x0, y0, zt+.02), (x1, y0, zt+.02), (x1, y1, zt+.02), (x0, y1, zt+.02), 'conc')
    w = MB()
    for _ in range(int((x1-x0)*(y1-y0)/38)+1):     # roof clutter silhouettes
        p = Tm((rng.uniform(x0+1, x1-1), rng.uniform(y0+1, y1-1), zt))@Rzm(rng.integers(4)*np.pi/2); k = rng.integers(5); w.merge([lambda: tank(rng, .8, 1.5, 1.3), lambda: hvac_big(rng), lambda: yagi(rng.uniform(2.4, 4.5)), lambda: dish(), lambda: goose(1.0, .09)][k](), p)
    b.merge(w); return b.bake(name, M, coll)
AIR = []                                         # (position, colour x power, radius) of everything that lights the haze
_mc = {}
def tile_color(key):
    if not _mc:
        from PIL import Image
        a = np.asarray(Image.open(R_+'/tex3/signs.png').convert('RGB'), np.float32)/255; a = np.where(a <= .04045, a/12.92, ((a+.055)/1.055)**2.4); H, W = a.shape[:2]
        for k, s in SG.items(): u0, v0, u1, v1 = s['uv']; _mc[k] = a[int((1-v1)*H):int((1-v0)*H), int(u0*W):int(u1*W)].reshape(-1, 3).mean(0)
    return _mc[key]
def bal(key):
    """white boxes would burn out next to dark ones: even out the perceived brightness"""
    l = float(tile_color(key)@np.array([.2126, .7152, .0722])); return float(np.clip((.20/max(l, .01))**.55, .42, 1.45))
def air(p, col, power, r): AIR.append((np.array(p, float), np.array(col, float)*power, r))
def save_air():
    np.savez(R_+'/cache3/airlights.npz', p=np.array([a[0] for a in AIR]), c=np.array([a[1] for a in AIR]), r=np.array([a[2] for a in AIR])); print('air lights', len(AIR))
def vsign(b, key, p, side, w, far=False, glow=2.4, nd=None, fr=None, along='x', mat=None, gap=.22):
    """projecting light box. p: point on the wall at the sign's vertical centre, side: +1/-1 direction it sticks out along `along`"""
    glow = glow*bal(key); s = SG[key]; h = w/s['ar']; t = .13; m = mat or ('sign_far' if far else 'sign'); g0 = gap; uv = s['uv']; p = np.array(p, float)
    ax = np.array([1., 0, 0]) if along == 'x' else np.array([0, 1., 0]); nn = np.array([0, 1., 0]) if along == 'x' else np.array([1., 0, 0]); c = p+ax*side*(g0+w/2)
    X = ax if along == 'x' else ax; MM = basis(c, ax, np.cross([0, 0, 1.], ax), [0, 0, 1.]); y = MM[:3, 1]
    lo, hi = (-w/2-.05, -t, -h/2-.05), (w/2+.05, t, h/2+.05); b.cbox(lo, hi, 'metal_d', .015, MM); Q = lambda u, v, d: MM[:3, :3]@np.array([u, d, v])+c
    e = t+.004; b.quad(Q(-w/2, -h/2, -e), Q(w/2, -h/2, -e), Q(w/2, h/2, -e), Q(-w/2, h/2, -e), m, uvr=uv, glow=glow); b.quad(Q(w/2, -h/2, e), Q(-w/2, -h/2, e), Q(-w/2, h/2, e), Q(w/2, h/2, e), m, uvr=uv, glow=glow)
    n_ = max(1, round(h/w/1.6))
    for i_ in range(n_): air(c+np.array([0, 0, h*((i_+.5)/n_-.5)]), tile_color(key), glow*w*h*1.3/n_, (w+h/n_)*.32)
    if nd: air(c, NEON[nd], (fr or 9)*(w+h)*2*.034*1.6, (w+h)*.35)
    for zz in (-h*.36, h*.36): b.box((-side*(w/2+g0) if side > 0 else w/2, -.03, zz-.03), (-w/2 if side > 0 else w/2+g0, .03, zz+.03), 'metal_d', MM)
    if nd:
        a, d = w/2+.09, h/2+.09
        for sy in (-1, 1):
            r = np.linspace(0, np.pi/2, 4)*0; P = [(-a, -d), (a, -d), (a, d), (-a, d)]; b.tube(_round([(*q,) for q in P], .10, lambda u, v: Q(u, v, sy*(t+.035))), .017, nd, 6, closed=True, glow=fr or 9)
    return h
def _round(P, r, f, n=5):
    out = []; m = len(P)
    for i in range(m):
        a, b, c = np.array(P[i-1], float), np.array(P[i], float), np.array(P[(i+1) % m], float); u, v = unit(a-b), unit(c-b)
        for k in range(n): t = k/(n-1); q = (b+u*r)*(1-t)**2+2*b*t*(1-t)+(b+v*r)*t*t; out.append(f(*q))
    return out
def hsign(b, key, c, w, face, far=False, glow=2.4, nd=None, fr=9, legs=None, mat=None):
    """flat board facing direction `face` (unit xy)"""
    glow = glow*bal(key); s = SG[key]; h = w/s['ar']; n = np.array([*face, 0.], float); u = np.cross([0, 0, 1.], n); MM = basis(np.array(c, float), u, -n, [0, 0, 1.]); b.cbox((-w/2-.06, 0, -h/2-.06), (w/2+.06, .20, h/2+.06), 'metal_d', .02, MM); Q = lambda a, z, d: MM[:3, :3]@np.array([a, -d, z])+MM[:3, 3]
    b.quad(Q(-w/2, -h/2, .005), Q(w/2, -h/2, .005), Q(w/2, h/2, .005), Q(-w/2, h/2, .005), mat or ('sign_far' if far else 'sign'), uvr=s['uv'], glow=glow)
    m_ = max(1, round(w/h))
    for i_ in range(m_): air(Q(w*((i_+.5)/m_-.5), 0, .3), tile_color(key), glow*w*h/m_, (h+w/m_)*.32)
    if nd: a, d = w/2+.10, h/2+.10; b.tube(_round([(-a, -d), (a, -d), (a, d), (-a, d)], .12, lambda p, q: Q(p, q, .05)), .020, nd, 6, closed=True, glow=fr)
    return h
