"""Assemble the full set."""
import sys, os, math, time
sys.path.insert(0, os.path.dirname(__file__))
from city import *; from city import _round
import robot_bl, rig, extra, sign_blender, sign_shops, geo as Q
from mathutils import Matrix, Vector
ZA, ZB, ZC = A.ZA, A.ZB, A.ZC
CTRL = {}
def text_obj(name, body, fontfile, size, mat, M, coll, extrude=.1, bevel=0., fill=True, offset=0., res=6, glow=None):
    cu = bpy.data.curves.new(name, 'FONT'); cu.body = body; cu.font = bpy.data.fonts.load(os.path.abspath(f'{R_}/fonts/{fontfile}')); cu.size = size; cu.align_x = 'CENTER'; cu.align_y = 'CENTER'; cu.extrude = extrude; cu.bevel_depth = bevel; cu.bevel_resolution = 2; cu.offset = offset; cu.resolution_u = res; cu.fill_mode = 'BOTH' if fill else 'NONE'; cu.space_character = 1.06
    o = bpy.data.objects.new(name, cu); coll.objects.link(o); dg = bpy.context.evaluated_depsgraph_get(); me = bpy.data.meshes.new_from_object(o.evaluated_get(dg)); bpy.data.objects.remove(o); me.materials.clear(); me.materials.append(mat)
    a = me.attributes.new('glow', 'FLOAT', 'FACE'); a.data.foreach_set('value', np.full(len(me.polygons), 1.0 if glow is None else glow, np.float32)); q = bpy.data.objects.new(name, me); coll.objects.link(q); q.matrix_world = Matrix(M); return q

def m_switch(name, col):
    g = G(name); m = g.surf(g.emit(col, g.mul(g.attr('glow'), g.value('on', 1.0)))); m.cycles.emission_sampling = 'FRONT'; return m

def build_set(M, lod=0):
    C = coll('SET'); sc = bpy.context.scene; rng = np.random.default_rng(42)
    # ---- roofs the robot uses
    for n, x0, x1, z, lip in (('A', -10, 0, ZA, .10), ('B', 6, 12.12, ZB, .14), ('C', 17.15, 27.15, ZC, .10)):
        b = MB(); b.quad((x0, YM, z), (x1, YM, z), (x1, YP, z), (x0, YP, z), 'floor_'+n); b.bake('roof_'+n, M, C)
        b = MB(); f = Face(b, (x1, YM, 0), (0, 1), rng); (tenement if n != 'B' else balcony)(f, YP-YM, ZS, z-.62, 'w_cream' if n == 'A' else 'w_teal'); f.q(0, YP-YM, z-.70, z, 0, 'conc')
        f = Face(b, (x0, YP, 0), (0, -1), rng); (balcony if n == 'C' else tenement)(f, YP-YM, ZS, z-.62, 'w_brick' if n == 'B' else 'w_grey'); f.q(0, YP-YM, z-.70, z, 0, 'conc'); b.bake('body_'+n, M, C)
    b = MB(); r = rng
    # ---- roof A: launch ledge, railings with a gap, tank, stair hut
    b.cbox((-.32, YM, ZA-.02), (0.03, YP, ZA+A.LEDGE_A), 'conc', .018); b.cbox((-.36, YM, ZA+A.LEDGE_A-.05), (-.30, YP, ZA+A.LEDGE_A-.005), 'conc', .01)
    for y0, y1 in ((1.62, YP-.05), (YM+.05, -1.72)): b.merge(rail((-.15, y0, ZA+A.LEDGE_A), (-.15, y1, ZA+A.LEDGE_A), .85))
    b.merge(tank(r, .72, 1.5, 1.15), Tm((-8.3, -3.9, ZA))); b.merge(tank(r, .55, 1.2, .8), Tm((-6.6, -4.35, ZA))@Rzm(1.2))
    hx0, hx1, hy0, hy1, hz_ = -9.95, -8.62, 2.1, YP, 2.45; b.box((hx0, hy0, ZA), (hx1, hy1, ZA+hz_), 'w_teal'); b.cbox((hx0-.15, hy0-.15, ZA+hz_), (hx1+.25, hy1, ZA+hz_+.12), 'conc', .02)
    b.cbox((hx1, 2.75, ZA+.05), (hx1+.05, 3.65, ZA+2.05), 'awn_b', .01); b.box((hx1+.05, 2.86, ZA+1.0), (hx1+.09, 2.90, ZA+1.12), 'steel'); b.box((hx1, 2.65, ZA+2.05), (hx1+.06, 3.75, ZA+2.15), 'trim'); b.merge(spot_lamp('lamp', 60), Tm((hx1, 3.2, ZA+2.30)))
    b.merge(yagi(3.0), Tm((-9.2, 2.8, ZA+hz_))@Rzm(.6)); b.merge(dish(.40), Tm((-9.4, 3.8, ZA+hz_))@Rzm(.3))
    for x, y, a in ((-5.9, 4.42, -1.57), (-4.75, 4.42, -1.57), (-3.2, -4.75, 1.57), (-2.1, -4.75, 1.57)): b.merge(ac_unit(r), Tm((x, y, ZA))@Rzm(a))
    b.merge(planter(r, .9, .30, .28, 60, .55), Tm((-1.25, 4.35, ZA))@Rzm(-1.57)); b.merge(planter(r, .6, .30, .24, 44, .42), Tm((-2.2, 4.40, ZA))@Rzm(-1.5)); b.merge(planter(r, .8, .30, .28, 55, .60), Tm((-.75, -4.45, ZA))@Rzm(1.57))
    b.merge(stool('red_p'), Tm((-8.3, 3.55, ZA))); b.merge(bucket('red_p'), Tm((-8.35, 2.45, ZA))); b.merge(crate(r), Tm((-5.2, -4.5, ZA))@Rzm(.3)); b.merge(crate(r, col='awn_g'), Tm((-5.22, -4.52, ZA+.30))@Rzm(.12)); b.merge(crate(r, col='red_p'), Tm((-4.65, -4.6, ZA))@Rzm(-.2))
    b.merge(goose(.65), Tm((-4.1, -3.7, ZA))@Rzm(.5)); b.merge(goose(.45, .04), Tm((-4.45, -3.95, ZA))@Rzm(.5)); b.merge(turbine(r, at=Tm((-7.2, -4.45, ZA))), Tm((-7.2, -4.45, ZA))); b.merge(duct((-9.8, -4.70, ZA), (-7.5, -4.75, ZA)))
    for i, y in enumerate((4.62, 4.52)): b.cyl((-7.4, y, ZA+.12+.02*i), (-.4, y, ZA+.12+.02*i), .035-.01*i, 'pipe', seg=10)
    for y in (-5.08, -4.98, -4.90): b.cyl((-10, y, ZA+.10), (-.4, y, ZA+.10), .03, 'pipe', seg=10)
    pA = [(-8.65, 2.3, ZA+2.5), (-.15, -3.6, ZA+3.0)]; b.cyl((-.15, -3.6, ZA), (-.15, -3.6, ZA+3.05), .028, 'metal_g', seg=10); b.merge(wire(*pA, .55, bulbs=17, glow=22)); b.merge(wire((-9.3, 4.6, ZA+4.50), (-.15, 4.6, ZA+4.45), .22, bulbs=15, glow=22)); b.merge(wire((-.15, -3.6, ZA+3.0), (-8.2, YM+.05, ZA+3.6), .45, bulbs=15, glow=22))
    # ---- roof B: plinth, chillers, skylight, vents
    b.cbox((10.80, YM, ZB-.02), (12.15, YP, ZB+A.PLINTH_B), 'conc', .018)
    for y0, y1 in ((1.7, YP-.05), (YM+.05, -1.7)): b.merge(rail((12.0, y0, ZB+A.PLINTH_B), (12.0, y1, ZB+A.PLINTH_B), .85))
    b.merge(hvac_big(r, at=Tm((7.6, 3.95, ZB))), Tm((7.6, 3.95, ZB))); b.merge(ac_unit(r, 1.0, .40, .8), Tm((9.6, 4.45, ZB))@Rzm(-1.57)); b.merge(ac_unit(r, 1.0, .40, .8), Tm((9.6, 4.45, ZB+.92))@Rzm(-1.57))
    sx0, sx1, sy0, sy1 = 7.0, 9.4, -4.3, -2.9; b.cbox((sx0, sy0, ZB), (sx1, sy1, ZB+.32), 'conc', .02)
    for i in range(4):
        a, c = sx0+.06+(sx1-sx0-.12)*i/4, sx0+.06+(sx1-sx0-.12)*(i+1)/4; b.quad((a+.03, sy0+.06, ZB+.36), (c-.03, sy0+.06, ZB+.36), (c-.03, sy1-.06, ZB+.52), (a+.03, sy1-.06, ZB+.52), 'lamp', glow=2.4); b.box((a-.02, sy0+.05, ZB+.32), (a+.03, sy1-.05, ZB+.55), 'metal_g')
    b.box((sx0+.05, sy1-.07, ZB+.30), (sx1-.05, sy1-.03, ZB+.55), 'metal_g')
    for x, y in ((6.6, -1.9), (10.1, -2.2), (6.5, 2.3)): b.merge(turbine(r, .19, .42, at=Tm((x, y, ZB))), Tm((x, y, ZB)))
    b.merge(goose(.8, .07), Tm((10.3, 3.4, ZB))@Rzm(2.2)); b.merge(dish(.5), Tm((11.45, 3.1, ZB+A.PLINTH_B))@Rzm(-.6)); b.merge(dish(.36), Tm((11.4, 4.1, ZB+A.PLINTH_B))@Rzm(-.3)); b.merge(yagi(3.4), Tm((11.5, -3.4, ZB+A.PLINTH_B))@Rzm(.9))
    b.merge(planter(r, .9, .30, .28, 60, .6), Tm((6.5, -4.7, ZB))@Rzm(1.57)); b.merge(planter(r, .7, .30, .26, 48, .5), Tm((10.4, -4.8, ZB))@Rzm(1.57)); b.merge(crate(r), Tm((10.0, -4.2, ZB))@Rzm(.5)); b.merge(bucket(), Tm((6.5, 3.0, ZB)))
    b.merge(duct((6.3, 4.45, ZB), (6.35, 2.9, ZB), .36, .30)); b.cyl((6.2, -5.05, ZB+.12), (10.8, -5.05, ZB+.12), .04, 'pipe', seg=10); b.cyl((6.2, -4.95, ZB+.10), (10.8, -4.95, ZB+.10), .025, 'pipe', seg=10)
    b.merge(wire((6.2, 4.7, ZB+3.4), (12.0, -3.3, ZB+3.9), .5, bulbs=16, glow=22)); b.merge(wire((12.0, 4.7, ZB+3.2), (12.0, -5.1, ZB+3.6), .6, bulbs=16, glow=22))
    # ---- roof C
    b.cbox((17.12, YM, ZC-.02), (17.42, -1.35, ZC+.26), 'conc', .018); b.cbox((17.12, 1.45, ZC-.02), (17.42, YP, ZC+.26), 'conc', .018); rc = MB(); rc.merge(rail((17.27, YM+.05, ZC+.26), (17.27, -1.5, ZC+.26), .80)); rc.bake('railC', M, C); b.merge(rail((17.27, 1.6, ZC+.26), (17.27, YP-.05, ZC+.26), .80))
    b.merge(ac_unit(r), Tm((18.6, 4.45, ZC))@Rzm(-1.57)); b.merge(ac_unit(r), Tm((19.7, 4.45, ZC))@Rzm(-1.57)); b.merge(planter(r, 1.0, .32, .30, 70, .62), Tm((18.3, -4.75, ZC))@Rzm(1.57)); b.merge(planter(r, .7, .30, .26, 46, .50), Tm((19.4, -4.8, ZC))@Rzm(1.57)); b.merge(turbine(r, at=Tm((18.1, 3.3, ZC))), Tm((18.1, 3.3, ZC))); b.merge(goose(.7), Tm((18.2, -3.4, ZC))@Rzm(1.0))
    b.box((22.6, YM, ZC), (25.4, -3.0, ZC+2.5), 'w_dark'); b.cbox((22.4, YM, ZC+2.5), (25.6, -2.8, ZC+2.62), 'conc', .02); b.cbox((22.55, -4.6, ZC+.05), (22.6, -3.7, ZC+2.05), 'awn_r', .01); b.merge(spot_lamp('lamp', 60), Tm((22.6, -4.1, ZC+2.3))@Rzm(np.pi)); b.merge(tank(r, .8, 1.6, 1.1), Tm((24.6, 3.5, ZC))); b.merge(yagi(3.4), Tm((24.0, -3.8, ZC+2.6))@Rzm(.4)); b.cbox((26.9, YM, ZC-.02), (27.2, YP, ZC+.22), 'conc', .02)
    b.cyl((17.09, YM+.1, ZC-.16), (17.09, YP-.1, ZC-.16), .022, 'n_teal', seg=8, glow=9); b.cyl((12.18, YM+.1, ZB+.12), (12.18, YP-.1, ZB+.12), .022, 'n_mag', seg=8, glow=9)
    b.merge(wire((17.27, 4.6, ZC+2.7), (24.0, -2.9, ZC+3.0), .5, bulbs=18, glow=22))
    b.bake('dressing', M, C); SPINNERS.clear()
    for q, at, ax, sp in kit.SPIN: o = q.bake('spin', M, C); o.matrix_world = Matrix(at); SPINNERS.append((o, np.array(at), sp))
    kit.SPIN.clear()
    # ---- neighbours on both sides of the valley and the two canyons
    B = lambda *a, **k: building(*a, M=M, coll=C, **k)
    T, L_, O = 'ten', 'bal', 'off'
    B('A2', -10, 0, YP, 21, 9.3, {'-y': (T, dict(z0=0, p=.62)), '+x': (T, dict(p=.60))}, seed=1, wall='w_pink'); B('B2', 6, 12.12, YP, 19.5, 14.5, {'-y': (L_, dict(z0=ZB)), '-x': (T, dict(p=.55)), '+x': (T, dict(lod=1))}, seed=2, wall='w_teal')
    B('C2', 17.15, 28, YP, 20, 7.6, {'-y': (T, dict(z0=ZC, p=.62)), '-x': (L_, dict(lod=1))}, seed=3, wall='w_cream')
    B('A3', -10, 0, -20, YM, 12.4, {'+y': (T, dict(z0=0, p=.6)), '+x': (T, dict(lod=1))}, seed=4, wall='w_grey'); B('B3', 6, 12.12, -18, YM, 3.4, {'+y': (T, dict(z0=ZB, p=.62)), '+x': (T, dict()), '-x': (T, dict(lod=1))}, seed=5, wall='w_brick'); B('C3', 17.15, 28, -21, YM, 10.6, {'+y': (L_, dict(z0=ZC)), '-x': (T, dict(p=.60))}, seed=6, wall='w_cream')
    B('A2b', -12, -.2, 21.4, 40, 17, {'+x': (O, dict(strip='n_cyan')), '-y': (O, dict(z0=9))}, seed=7, wall='w_dark'); B('B2b', 6.2, 20, 20, 37, 10, {'-x': (T, dict(lod=1)), '-y': (T, dict(z0=8, lod=1))}, seed=8, wall='w_brick'); B('A2c', -14, -.6, 41, 62, 27, {'+x': (T, dict(lod=1, p=.6))}, seed=9, wall='w_grey'); B('B2c', 6.6, 22, 38, 60, 22, {'-x': (O, dict(strip='n_mag'))}, seed=10, wall='w_dark')
    B('N1', -22, 5.2, 74, 90, 20, {'-y': (T, dict(lod=2, p=.65))}, seed=11, wall='w_cream'); B('N2', 5.8, 34, 76, 92, 36, {'-y': (O, dict(p=.6))}, seed=12, wall='w_dark')
    B('B3b', -2, 11.9, -38, -18.6, 13, {'+x': (T, dict(lod=1)), '+y': (T, dict(z0=3, lod=1))}, seed=13, wall='w_teal'); B('C3b', 17.4, 31, -41, -21.6, 21, {'-x': (O, dict(strip='n_amber')), '+y': (O, dict(z0=10))}, seed=14, wall='w_dark'); B('B3c', -4, 11.6, -60, -39, 24, {'+x': (T, dict(lod=1, p=.6))}, seed=15, wall='w_grey'); B('C3c', 17.8, 33, -62, -42, 15, {'-x': (T, dict(lod=1, p=.6))}, seed=16, wall='w_pink')
    B('S1', -10, 14.4, -90, -74, 26, {'+y': (T, dict(lod=2, p=.65))}, seed=17, wall='w_cream'); B('S2', 15, 44, -92, -76, 38, {'+y': (O, dict(p=.6))}, seed=18, wall='w_dark'); B('A3b', -14, -.4, -40, -20.6, 20, {'+x': (T, dict(lod=1)), '+y': (T, dict(z0=12, lod=1))}, seed=19, wall='w_pink'); B('C2b', 17.6, 32, 20.6, 40, 19, {'-x': (T, dict(lod=1)), '-y': (O, dict(z0=7))}, seed=20, wall='w_grey')
    B('W1', -34, -18, -13, 4, -1.2, {'+x': (T, dict(p=.6))}, seed=21, wall='w_cream'); B('W2', -36, -18.4, 5, 22, 6.5, {'+x': (L_, dict(lod=1))}, seed=22, wall='w_brick'); B('W3', -38, -18.6, -32, -14, 11, {'+x': (T, dict(lod=1)), '+y': (T, dict(lod=1, z0=-2))}, seed=23, wall='w_teal'); B('E1', 36, 52, -14, 8, -3, {'-x': (T, dict(lod=1, p=.6))}, seed=24, wall='w_brick'); B('E2', 37, 54, 9, 28, 9, {'-x': (O, dict(strip='n_teal'))}, seed=25, wall='w_dark'); B('E3', 36, 54, -34, -15, 13, {'-x': (T, dict(lod=1, p=.6)), '+y': (T, dict(lod=1, z0=-3))}, seed=26, wall='w_grey')
    # ---- signs: projecting boxes down the canyons
    s = MB(); r = np.random.default_rng(9); vk = [k for k in SG if k[0] == 'v']; nd = list(NEON)
    sign_shops.hang(s, M)                         # the three shops asked for by name
    vsign(s, 'v0', (0, 10.5, 3.4), 1, 1.6, nd='n_amber', glow=2.8); vsign(s, 'v3', (0, 8.6, -4.6), 1, 1.3, glow=2.0); vsign(s, 'v8', (0, 13.5, -2.2), 1, 1.5, nd='n_green', glow=2.6)
    vsign(s, 'v5', (6, 9.4, -1.8), -1, 1.15, glow=2.6); vsign(s, 'v11', (6, 12.6, 4.6), -1, 1.7, nd='n_red', glow=2.6); vsign(s, 'v15', (6, 15.5, -5.2), -1, 1.4, glow=2.4)
    def cascade(xw, side, ys, zlo, zhi, n, far, seed, swap={}):
        q = np.random.default_rng(seed)
        for i in range(n):
            y = ys[0]+(ys[1]-ys[0])*(i+q.uniform(.1, .9))/n; k = q.choice(vk); w = q.uniform(1.0, 2.1)*(1+abs(y)/90); a = dict(p=(xw, y, q.uniform(zlo, zhi)), glow=q.uniform(2.0, 3.6), nd=q.choice(nd) if q.random() < .5 else None); k = swap.get(i, k)
            if k: vsign(s, k, a['p'], side, w, far=far, glow=a['glow'], nd=a['nd'], fr=8)
    cascade(0, 1, (16, 72), -17, 11, 26, True, 1); cascade(6, -1, (17, 72), -17, 9, 26, True, 2); cascade(0, 1, (6, 34), -20, -8, 9, True, 3); cascade(6, -1, (6, 34), -20, -8, 9, True, 4)
    vsign(s, 'v16', (17.15, -6.3, 1.6), -1, 1.15, nd='n_teal', glow=2.8); vsign(s, 'v18', (17.15, -9.8, 3.6), -1, 1.5, nd='n_amber', glow=2.6); vsign(s, 'v9', (17.15, -8.0, -3.8), -1, 1.2, nd='n_green', glow=2.4); vsign(s, 'v10', (12.12, -7.0, .1), 1, 1.0, nd='n_violet', glow=2.8); vsign(s, 'v21', (12.12, -10.6, -2.6), 1, 1.25, glow=2.4); vsign(s, 'v2', (12.12, -14.0, .8), 1, 1.4, nd='n_red', glow=2.2)
    cascade(17.15, -1, (-13, -72), -17, 9, 26, True, 5); cascade(12.12, 1, (-16, -72), -17, 8, 24, True, 6); cascade(17.15, -1, (-6, -34), -20, -8, 9, True, 7); cascade(12.12, 1, (-6, -34), -20, -8, 9, True, 8)
    cascade(0, 1, (-7, -60), -14, 9, 16, True, 9); cascade(6, -1, (-7, -60), -14, 3, 14, True, 10); cascade(12.12, 1, (7, 60), -14, 11, 16, True, 11, {1: 'v7'}); cascade(17.15, -1, (7, 60), -14, 6, 16, True, 12, {1: None})
    cascade(27.15, 1, (7, 66), -17, 5, 22, True, 13); cascade(36, -1, (10, 66), -17, 6, 22, True, 14, {0: None}); cascade(27.15, 1, (-7, -66), -17, 7, 22, True, 15); cascade(36, -1, (-16, -66), -17, 8, 20, True, 16); cascade(27.15, 1, (-5, 5), -19, -7, 5, True, 17); cascade(36, -1, (-7, 7), -19, -7, 6, True, 18)
    vsign(s, 'v13', (27.15, 5.9, .6), 1, 1.2, nd='n_amber', glow=2.6); vsign(s, 'v0', (27.15, -6.6, .8), 1, 1.3, nd='n_red', glow=2.6)
    # signs over the valley, facing along x
    vsign(s, 'v6', (-2.6, YP, 6.2), -1, 1.0, nd='n_cyan', glow=2.8, along='y'); vsign(s, 'v12', (-7.6, YP, 6.6), -1, 1.0, glow=2.4, along='y'); vsign(s, 'v19', (-6.3, YM, 3.7), 1, 1.0, nd='n_red', glow=2.4, along='y'); vsign(s, 'v13', (-1.4, YM, 5.0), 1, 1.0, nd='n_amber', glow=2.6, along='y')
    vsign(s, 'v7', (6.9, YP, 4.4), -1, 1.0, nd='n_cyan', glow=2.6, along='y'); vsign(s, 'v17', (8.55, YP, 4.7), -1, .95, nd='n_red', glow=2.6, along='y'); vsign(s, 'v20', (18.4, YP, 3.6), -1, 1.0, nd='n_teal', glow=2.4, along='y'); vsign(s, 'v14', (19.2, YM, 3.8), 1, 1.0, glow=2.4, along='y'); vsign(s, 'v1', (23.0, YM, 5.0), 1, 1.0, nd='n_mag', glow=2.8, along='y')
    hsign(s, 'h3', (3.0, 73.6, 6), 11, (0, -1), True, 3.2, 'n_pink'); hsign(s, 'h4', (15, -73.6, 7), 11, (0, 1), True, 3.2, 'n_amber'); hsign(s, 'h2', (28.0, 16.0, 9.4), 6.0, (-1, 0), True, 2.6); hsign(s, 'led3', (-3, YP-.02, 7.6), 4.2, (0, -1), False, 2.6)
    hsign(s, 'h1', (9.1, YP-.12, 7.4), 4.4, (0, -1), False, 2.4, 'n_red'); hsign(s, 'h5', (22, YM+.12, 6.4), 3.2, (0, 1), False, 2.2); hsign(s, 'h7', (9.0, YM+.12, 2.2), 3.4, (0, 1), False, 2.0)
    # the two shops asked for by name, left and right of the slow-motion flip (sh090)
    hsign(s, 'x1', (10.92, YP-1.24, 3.95), .98, (0, -1), False, 3.0, 'n_amber', 7); [s.box((10.92+q-.02, YP-1.05, z-.02), (10.92+q+.02, YP-.02, z+.02), 'metal_d') for q in (-.40, .40) for z in (2.0, 3.95, 5.9)]; vsign(s, 'x0', (17.15, YP-.18, 3.98), -1, 1.15, nd='n_cyan', glow=2.6, fr=10); [s.box((17.11, YP-.21, z-.03), (17.17, YP+.02, z+.03), 'metal_d') for z in (3.98-1.69, 3.98+1.69)]
    s.bake('signs', M, C)
    # ---- hero roof sign behind roof A
    k = MB(); X0, yc, zc = -17.2, -1.9, 2.95; sig = basis((X0, yc, zc), [0, 1., 0], [0, 0, 1.], [1., 0, 0]); text_obj('hero_face', '霓虹', 'ZenMaruGothic-Black.ttf', 4.1, m_switch('hero_face', (1.0, .012, .20)), sig, C, extrude=.12, glow=.9); text_obj('hero_back', '霓虹', 'ZenMaruGothic-Black.ttf', 4.1, M['metal_d'], np.array(sig)@Tm((0, 0, -.14)), C, extrude=.13, bevel=.05)
    text_obj('hero_tube', '霓虹', 'ZenMaruGothic-Black.ttf', 4.1, M['hero_tube'], np.array(sig)@Tm((0, 0, .20)), C, extrude=0, bevel=.040, fill=False, offset=-.05, glow=13)
    for z in (.35, .55): k.tube([(X0+.1, yc-4.6, z), (X0+.1, yc+4.6, z)], .045, 'n_cyan', 8, glow=12)
    k.tube(_round([(-4.75, -2.35), (4.75, -2.35), (4.75, 2.35), (-4.75, 2.35)], .5, lambda u, v: (X0+.05, yc+u, zc+v+.05), 8), .045, 'n_cyan', 8, closed=True, glow=10)
    for i in range(9): y = yc-4.6+9.2*i/8; k.cyl((X0-.45, y, -1.2), (X0-.45, y, 5.4), .05, 'metal_d', seg=6); k.cyl((X0-2.2, y, -1.2), (X0-.45, y, 3.6), .04, 'metal_d', seg=6)
    for z in np.arange(-.6, 5.5, .95): k.cyl((X0-.45, yc-4.7, z), (X0-.45, yc+4.7, z), .035, 'metal_d', seg=6)
    for i in range(6): air((X0+.4, yc-3.4+6.8*i/5, zc), (1.0, .10, .42), 7.0, 1.5)
    for i in range(5): air((X0+.3, yc-4.4+8.8*i/4, .5), (.05, .70, 1.0), 3.0, 1.0); air((X0+.3, yc-4.4+8.8*i/4, zc+2.3), (.05, .70, 1.0), 2.4, 1.0)
    k.bake('hero', M, C); CTRL['opus'] = extra.opus(M, C); CTRL['led'] = extra.led_wall(M, C); CTRL['sig'] = extra.signature(M, C); CTRL['title'] = extra.greeting(M, C); extra.roof_c(M, C); sign_blender.build(M, C); CTRL['harbour'] = extra.harbour(M, C); CTRL['moon'] = extra.moon(M, C)
    # ---- cables and lanterns across the canyons
    w = MB(); r = np.random.default_rng(4)
    for i in range(20):
        y = r.uniform(5.5, 40); z = r.uniform(-9, 8.5); w.merge(wire((0, y, z), (6, y+r.uniform(-3, 3), z+r.uniform(-1.5, 1.5)), r.uniform(.3, .9), .010, bulbs=9 if i % 4 == 0 else 0, glow=20))
        y = -r.uniform(6.0, 40); w.merge(wire((12.12, y, z), (17.15, y+r.uniform(-3, 3), z+r.uniform(-1.5, 1.5)), r.uniform(.3, .9), .010, bulbs=9 if i % 4 == 1 else 0, glow=20)); y = r.choice([-1, 1])*r.uniform(2.5, 40); z = r.uniform(-15, -4); w.merge(wire((27.15, y, z), (36, y+r.uniform(-3, 3), z+r.uniform(-1.5, 1.5)), r.uniform(.4, 1.1), .010, bulbs=11 if i % 2 else 0, glow=20))
    for x0, x1, y, z in ((-10, 6, -4.8, 7.8), (6, 17.15, 4.4, 9.0), (0, 6, 5.0, 5.4), (0, 6, 5.1, 6.0), (12.12, 17.15, -5.4, 5.6)): w.merge(wire((x0, y, z), (x1, y+.4, z+.4), .6, .012))
    w.bake('wires', M, C)
    for x0 in (3.0, 14.6, 31.6):
        for y in np.arange(-66, 67, 11.0): air((x0, y, ZS+4), ((1.0, .46, .20), (1.0, .20, .42), (.95, .60, .32))[int(abs(y)) % 3], 30.0, 4.5)
    for x, y, z in ((-7.2, 3.2, 2.2), (22.3, -4.1, ZC+2.2)): air((x, y, z), (1.0, .60, .28), 1.6, .25)
    street(M, C); far(M, C); save_air()
    return C

def car(b, x, y, d, r):
    M_ = Tm((x, y, ZS))@Rzm(0 if d[0] > 0 else np.pi if d[0] < 0 else np.pi/2*d[1]); c = r.choice(['black', 'cream_p', 'red_p', 'blue_p', 'steel']); b.cbox((-2.1, -.88, .35), (2.1, .88, .92), c, .12, M_); b.cbox((-1.3, -.78, .9), (.9, .78, 1.42), 'black', .2, M_)
    for s in (-.62, .62): b.box((2.08, s-.18, .60), (2.13, s+.18, .74), 'head_l', M_, glow=40); b.box((-2.13, s-.2, .62), (-2.08, s+.2, .76), 'tail_l', M_, glow=14)
CARS = []; SPINNERS = []
def street(M, C):
    b = MB(); b.quad((-140, -140, ZS), (Q.SHORE, -140, ZS), (Q.SHORE, 140, ZS), (-140, 140, ZS), 'street')
    r = np.random.default_rng(3)
    WAY = {3.0: (.02, 5.98), 14.6: (12.14, 17.13), 31.6: (27.17, 35.98)}
    for x0, (xl, xr) in WAY.items():               # shop fronts and lane marks
        for y in np.arange(-70, 72, 3.0): b.box((x0-.06, y, ZS+.004), (x0+.06, y+1.5, ZS+.01), 'cream_p')
        for sd, xw in ((1, xl), (-1, xr)):
            for y in np.arange(-70, 70, 3.4):
                if r.random() < .75: n = r.choice(['lamp', 'lamp', 'lamp_c', 'n_pink', 'n_teal']); b.box((xw, y+.3, ZS+.3), (xw+sd*.05, y+3.0, ZS+2.6), n, glow=r.uniform(1.5, 4) if n[0] == 'l' else 1.6); b.box((xw, y+.2, ZS+2.9), (xw+sd*.9, y+3.1, ZS+3.0), r.choice(['awn_r', 'awn_g', 'awn_b']))
    b.bake('street', M, C)
    for i in range(34):
        m = MB(); lane = i % 6; x = (1.75, 4.25, 13.4, 15.9, 29.7, 33.4)[lane]; d = (1 if lane % 2 else -1); car(m, 0, 0, (0, d), r); o = m.bake(f'car{i}', M, C); y0 = r.uniform(-65, 65); o['y0'] = y0; o['x0'] = x; o['v'] = d*r.uniform(5.5, 9); o.location = (x, y0, 0); CARS.append(o)
def far(M, C):
    b = MB(); r = np.random.default_rng(12); n = 0
    for ring, (r0, r1, cnt, h0, h1) in enumerate(((58, 95, 46, 10, 46), (100, 170, 64, 24, 95), (180, 330, 84, 40, 190))):
        for i in range(cnt):
            a = 2*np.pi*(i+r.uniform(-.35, .35))/cnt; d = r.uniform(r0, r1); x, y = 6+d*np.cos(a), d*np.sin(a); w, dp = r.uniform(9, 20)*(1+ring*.45), r.uniform(9, 20)*(1+ring*.45); h = r.uniform(h0, h1)*(1 if r.random() < .75 else 1.35)
            if ring == 0 and (abs(x-8) < 34 and abs(y) < 96): continue
            if x > Q.SHORE-14 and abs(np.arctan2(y, x-30)) < .86: continue                # open water
            if -14 < y < 9 and x < 0 and ring == 0: h *= .45
            k = r.integers(6); g = r.uniform(.5, 1.5)*(1.25 if ring else 1); M_ = Tm((x, y, ZS))@Rzm(r.choice([0, .0, .2, -.15, np.pi/4])); steps = r.integers(1, 4); zz = 0.; ww, dd = w, dp
            for q in range(steps):
                hh = h*((.62, .26, .12)[q] if steps == 3 else (.72, .28)[q] if steps == 2 else 1); m0 = (k+r.random()*.3)/6; du, dv = ww/62, hh/150
                for (p, qq) in (((-1, -1), (1, -1)), ((1, -1), (1, 1)), ((1, 1), (-1, 1)), ((-1, 1), (-1, -1))):
                    v = np.array([(p[0]*ww/2, p[1]*dd/2, zz), (qq[0]*ww/2, qq[1]*dd/2, zz), (qq[0]*ww/2, qq[1]*dd/2, zz+hh), (p[0]*ww/2, p[1]*dd/2, zz+hh)]); u0 = k/6+r.random()*max(0, 1/6-du*.16-.002); v0 = r.random()*.3; b.quads(v@M_[:3, :3].T+M_[:3, 3], [[0, 1, 2, 3]], 'tower', uv=[[(u0, v0), (u0+min(du*.16, .16), v0), (u0+min(du*.16, .16), v0+min(dv, .68)), (u0, v0+min(dv, .68))]], glow=g)
                b.box((-ww/2, -dd/2, zz+hh-.01), (ww/2, dd/2, zz+hh+.6), 'black', M_)
                if r.random() < .35: c = r.choice(list(NEON)); b.box((-ww/2-.15, -dd/2-.15, zz+hh-.9), (ww/2+.15, dd/2+.15, zz+hh-.5), c, M_, glow=3.0)
                zz += hh; ww *= .72; dd *= .72
            if r.random() < .55: t = r.uniform(5, 18); b.cyl((x, y, ZS+zz), (x, y, ZS+zz+t), .16+.1*ring, 'black', seg=5); b.box((x-.35-.25*ring, y-.35-.25*ring, ZS+zz+t), (x+.35+.25*ring, y+.35+.25*ring, ZS+zz+t+.7+.5*ring), 'red_l', glow=16)
            if r.random() < .16 and ring < 2: kk = r.choice(['led0', 'led1', 'led2', 'h0', 'h3']); fd = -np.array([np.cos(a), np.sin(a)]); hsign(b, kk, (x+fd[0]*w*.75, y+fd[1]*w*.75, ZS+zz*.62), w*.8, fd, True, 2.4)
            n += 1
    b.bake('far', M, C); print('towers', n)
def world(k=1.0):
    g = G('sky', True); g.surf(g.n('Background', Color=g.n('TexEnvironment', props=dict(image=load('sky.exr'))), Strength=k)); bpy.context.scene.world = g.mat; w = g.mat
    try: w.cycles.sampling_method = 'MANUAL'; w.cycles.sample_map_resolution = 512
    except Exception as e: print(e)
def lights(C):
    """soft key/rim sources that stand in for the big signs; hidden from reflections"""
    L = []
    def a(*q, **k): L.append(area(*q, coll=C, glossy=False, **k))
    a('hero_key', (-15.5, -1.9, 3.2), (0, 0, .5), 8.5, (1, .07, .40), 1500, size_y=4.2)
    a('led_key', (Q.LED['x']-.03, 0, Q.LED['z']), (Q.LED['x']-9, 0, Q.LED['z']), Q.LED['w'], (1, .27, .15), 2600, size_y=Q.LED['h'])
    return L

def light_rig(robot_coll):
    """key, two rims and a soft fill; positions are set per frame relative to camera and robot"""
    C = coll('RIG'); L = {}
    for n, col, pw, sz in (('key', (1.0, .74, .56), 26, 1.1), ('rimL', (1.0, .10, .45), 60, .9), ('rimR', (.08, .62, 1.0), 60, .9), ('top', (.45, .55, 1.0), 14, 1.6)):
        o = area('rig_'+n, (0, 0, 2), (0, 0, 0), sz, col, pw, coll=C); o.light_linking.receiver_collection = robot_coll; L[n] = o
    return L
RIGPOS = dict(key=(38, 24, 1.9), rimL=(-142, 20, 1.7), rimR=(138, 14, 1.7), top=(180, 74, 2.0))      # azimuth from camera, elevation, distance
def rig_place(L, robot, campos):
    d = campos-robot; az = math.atan2(d[1], d[0]); out = {}
    for n, (a, e, r) in RIGPOS.items():
        q = az+math.radians(a); e = math.radians(e); p = robot+r*np.array([math.cos(q)*math.cos(e), math.sin(q)*math.cos(e), math.sin(e)])
        out[n] = Matrix.LocRotScale(Vector(p), (Vector(robot)-Vector(p)).to_track_quat('-Z', 'Y'), None)
    return out
