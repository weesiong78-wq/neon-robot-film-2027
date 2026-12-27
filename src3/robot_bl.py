"""Robot materials and object assembly inside Blender."""
import bpy, numpy as np, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from bl import *
from robot_parts import PARTS, HC, TC
CACHE = os.path.join(os.path.dirname(__file__), '..', 'cache', 'robot')

def drops(g, p, dens=0.55):
    """rain beads left on the shell: returns height in metres"""
    hs = []
    for sc_, r0, r1, off in ((62.0, 0.12, 0.40, 0.0), (150.0, 0.10, 0.38, 3.7)):
        v = g.voro(g.vm('ADD', p, (off, off*1.3, off*.7)), sc_, out=None)
        rnd = g.xyz(v['Color'])
        r = g.smooth(rnd[0], 1-dens, 1.0, 0.0, r1, 'LINEAR')
        h = g.m('SQRT', g.m('MAXIMUM', g.sub(g.mul(r, r), g.mul(v['Distance'], v['Distance'])), 0.0))
        hs.append(g.mul(h, 0.62/sc_))
    return g.m('MAXIMUM', *hs)

PAL = {
 'O': dict(paint='#ffa41a', cream='#efe3cf', accent='#f2430d', stripe='#f3e6cf', eye=((.05, .62, 1.0), (.30, .95, 1.0)), ear=((1.0, .36, .05), 1.5), core=((.10, .75, 1.0), 4.0), pack=((1.0, .20, .04), 5.0), tip=((1.0, .13, .10), 14.0),
           scarf=((.52, .012, .020), (.78, .66, .46), (1, .55, .5)), flame=((1.0, .30, .05), (1.0, .78, .42)), trail=(1.0, .36, .07)),
 'B': dict(paint='#2f86ff', cream='#e6edf5', accent='#ffd028', stripe='#f2f7ff', eye=((1.0, .50, .06), (1.0, .80, .34)), ear=((.10, .85, 1.0), 1.6), core=((1.0, .60, .12), 4.0), pack=((.06, .55, 1.0), 5.0), tip=((.10, .75, 1.0), 14.0),
           scarf=((.74, .73, .69), (.03, .12, .46), (.9, .95, 1)), flame=((.06, .42, 1.0), (.62, .90, 1.0)), trail=(.07, .55, 1.0))}
def m_paint(name, col, stripe=None, wear=1.0, rough=0.34):
    g = G(name)
    p = g.tc('Object')
    rnd = g.t.nodes.new('ShaderNodeObjectInfo').outputs['Random']
    q = g.vm('ADD', p, g.vm('SCALE', (13.1, 7.7, 5.3), scale=rnd))
    curv, ao = g.attr('curv'), g.attr('ao')
    n1 = g.noise(q, 85, 5, 0.62); n2 = g.noise(q, 14, 3, 0.55); n3 = g.noise(q, 260, 2, 0.5)
    base = g.mix(g.smooth(n2, 0.35, 0.7), col, tuple(c*0.80 for c in col))
    if stripe:   # racing stripes over the crown: a twin pair, or one broad band with pinstripes
        s = g.xyz(p); ay = g.m('ABSOLUTE', s[1])
        if stripe[1] == 'twin': band = g.mul(g.smooth(ay, 0.0165, 0.0175), g.smooth(ay, 0.0395, 0.0405, 1, 0))
        else: band = g.m('MAXIMUM', g.smooth(ay, 0.0270, 0.0280, 1, 0), g.mul(g.smooth(ay, 0.0360, 0.0368), g.smooth(ay, 0.0420, 0.0428, 1, 0)))
        base = g.mix(g.mul(band, g.smooth(s[2], HC+0.05, HC+0.052)), base, stripe[0])
    # paint chipped on convex edges, showing dark primer with a bright metal core
    e = g.add(g.mul(curv, 0.36*wear), g.mul(g.sub(n1, 0.5), 1.5))
    chip = g.smooth(e, 0.60, 0.66); core = g.smooth(e, 0.78, 0.86)
    scr = g.smooth(g.noise(g.vm('MULTIPLY', q, (9, 9, 160)), 1.0, 3, 0.6), 0.715, 0.735)
    chip = g.m('MAXIMUM', chip, g.mul(scr, 0.55*wear))
    grime = g.mul(g.smooth(ao, 0.25, 0.92, 1, 0), g.smooth(n2, 0.2, 0.7, 0.55, 1))
    c = g.mix(chip, base, (0.030, 0.030, 0.034)); c = g.mix(core, c, (0.36, 0.35, 0.34))
    c = g.mix(g.mul(grime, 0.80), c, (0.018, 0.014, 0.012))
    # faint run-off streaks
    st = g.smooth(g.noise(g.vm('MULTIPLY', q, (60, 60, 3)), 1.0, 2, 0.5), 0.50, 0.75)
    c = g.mix(g.mul(st, 0.22), c, (0.05, 0.035, 0.02))
    h = drops(g, p)
    wet = g.smooth(h, 0.0, 0.0002)
    ro = g.add(g.mixf(chip, rough, 0.5), g.mul(g.sub(n1, 0.5), 0.18))
    nb = g.bump(g.sub(g.mul(n3, 0.00006), g.mul(chip, 0.00025)), 1.0, 0.7)
    nd = g.bump(h, 1.0, 1.0, nb)
    c = g.mix(g.mul(wet, 0.35), c, g.mix(1.0, c, c, 'MULTIPLY'))
    b = g.bsdf(Base_Color=c, Metallic=g.mul(core, 0.9), Roughness=ro, Normal=nb, Coat_Weight=g.mixf(chip, 1.0, 0.35),
               Coat_Roughness=g.mixf(wet, g.add(0.055, g.mul(g.sub(n1, 0.3), 0.12)), 0.02), Coat_Normal=nd, Coat_IOR=1.5)
    return g.surf(b)

def m_simple(name, col, rough, metal=0.0, coat=0.0, bump=0.0, wear=0.0, wetdrops=False):
    g = G(name); p = g.tc('Object'); ao = g.attr('ao'); curv = g.attr('curv')
    n1 = g.noise(p, 120, 4, 0.6); n2 = g.noise(p, 22, 3, 0.55)
    c = g.mix(g.smooth(n2, 0.3, 0.7), col, tuple(x*0.7 for x in col))
    if wear: c = g.mix(g.smooth(g.add(g.mul(curv, 0.35), g.mul(g.sub(n1, 0.5), 1.3)), 0.35, 0.6), c, tuple(min(1, x*3+0.06) for x in col))
    c = g.mix(g.mul(g.smooth(ao, 0.2, 0.9, 1, 0), 0.75), c, tuple(x*0.12 for x in col))
    kw = {}
    nb = g.bump(n1, 0.0004*bump, 0.6) if bump else None
    if wetdrops: nb = g.bump(drops(g, p), 1.0, 1.0, nb)
    return g.surf(g.bsdf(Base_Color=c, Metallic=metal, Roughness=g.add(rough, g.mul(g.sub(n1, 0.5), 0.22)), Normal=nb, Coat_Weight=coat, Coat_Roughness=0.08, **kw))

def m_glow(name, col, st, core=None):
    g = G(name)
    m = g.surf(g.bsdf(Base_Color=(0.02, 0.02, 0.02), Roughness=0.25, Emission_Color=col, Emission_Strength=g.value('glow', st)))
    return m

def m_visor(tag, eye):
    """black glass with LED eyes drawn from distance fields; value nodes are animated. 'text' swaps the eyes for a picture (the score)"""
    g = G('visor.'+tag); im = bpy.data.images.new('visor_text.'+tag, 256, 144, float_buffer=True, alpha=False); im.colorspace_settings.name = 'Non-Color'; p = g.tc('Object'); s = g.xyz(p)
    V = {k: g.value(k, v) for k, v in dict(open=1.0, gx=0.0, gz=0.0, happy=0.0, power=1.0, squint=0.0, wide=1.0, text=0.0, sad=0.0).items()}
    y = g.sub(s[1], V['gx']); z = g.sub(g.sub(s[2], HC-0.004), V['gz'])
    ay = g.sub(g.m('ABSOLUTE', y), 0.066)
    def rr(a, b, ha, hb, r):
        qa = g.sub(g.m('ABSOLUTE', a), ha-r); qb = g.sub(g.m('ABSOLUTE', b), hb-r)
        o = g.m('SQRT', g.add(g.m('POWER', g.m('MAXIMUM', qa, 0), 2), g.m('POWER', g.m('MAXIMUM', qb, 0), 2)))
        return g.sub(g.add(o, g.m('MINIMUM', g.m('MAXIMUM', qa, qb), 0)), r)
    zo = g.m('DIVIDE', z, g.m('MAXIMUM', V['open'], 0.05))
    d1 = g.mul(rr(g.m('DIVIDE', ay, V['wide']), g.m('DIVIDE', zo, V['wide']), 0.0290, 0.0400, 0.0270), g.m('MAXIMUM', V['open'], 0.25))
    # squint: slanted lid cutting the upper edge
    lid = g.sub(g.add(z, g.mul(ay, g.mixf(V['sad'], -0.38, 0.45))), g.mixf(V['squint'], 0.06, 0.010))
    d1 = g.m('MAXIMUM', d1, lid)
    ring = g.sub(g.m('ABSOLUTE', g.sub(g.m('SQRT', g.add(g.mul(ay, ay), g.m('POWER', g.add(z, 0.016), 2))), 0.031)), 0.0085)
    d2 = g.m('MAXIMUM', ring, g.sub(-0.006, z))
    d = g.mixf(V['happy'], d1, d2)
    # the score: picture mapped over the glass, 0.5 = outline
    tu = g.add(g.m('DIVIDE', s[1], 0.288), 0.5); tv = g.add(g.m('DIVIDE', g.sub(s[2], HC-0.004), 0.162), 0.5); tx = g.xyz(g.img(im, g.vec(tu, tv, 0), interp='Cubic', ext='EXTEND'))[0]
    d = g.mixf(V['text'], d, g.mul(g.sub(0.5, tx), 0.120))
    mask = g.smooth(d, -0.0012, 0.0012, 1, 0)
    halo = g.mul(g.m('EXPONENT', g.mul(g.m('MAXIMUM', d, 0), -95.0)), 0.075)
    # LED matrix and a soft vertical gradient
    cell = 0.0034
    fy = g.sub(g.m('FRACT', g.m('DIVIDE', s[1], cell)), 0.5); fz = g.sub(g.m('FRACT', g.m('DIVIDE', s[2], cell)), 0.5)
    led = g.smooth(g.m('SQRT', g.add(g.mul(fy, fy), g.mul(fz, fz))), 0.30, 0.56, 1.0, 0.42)
    # catchlight
    cl = g.smooth(g.m('SQRT', g.add(g.m('POWER', g.add(ay, 0.010), 2), g.m('POWER', g.sub(z, 0.020), 2))), 0.0065, 0.0085, 1, 0)
    cl = g.mul(g.mul(cl, g.sub(1.0, V['happy'])), g.sub(1.0, V['text']))
    grad = g.smooth(z, -0.045, 0.045, 1.15, 0.75, 'LINEAR')
    body = g.mix(g.smooth(d, -0.020, -0.004, 1, 0), eye[0], eye[1])
    col = g.mix(cl, body, (1.0, 1.0, 1.0))
    st = g.mul(g.add(g.mul(g.mul(mask, led), g.mul(grad, 3.6)), g.add(g.mul(halo, 5.0), g.mul(g.mul(cl, mask), 5.0))), V['power'])
    st = g.mul(st, g.smooth(s[0], 0.04, 0.06))
    n1 = g.noise(p, 40, 3, 0.6)
    b = g.bsdf(Base_Color=(0.006, 0.007, 0.009), Roughness=g.add(0.035, g.mul(g.smooth(n1, 0.45, 0.8), 0.10)), IOR=1.52,
               Normal=g.bump(drops(g, p, 0.30), 1.0, 1.0), Emission_Color=col, Emission_Strength=st)
    return g.surf(b)

def materials(tag='O'):
    p = PAL[tag]; c = {k: srgb(p[k]) for k in ('paint', 'cream', 'accent', 'stripe')}; N = lambda n: n+'.'+tag
    return dict(paint=m_paint(N('paint'), c['paint']), paint_head=m_paint(N('paint_head'), c['paint'], stripe=(c['stripe'], 'twin' if tag == 'O' else 'band')), cream=m_paint(N('cream'), c['cream'], wear=0.8, rough=0.38),
        orange=m_simple(N('accent'), c['accent'], 0.36, coat=0.8, wear=0.3, wetdrops=True), dark=m_simple(N('dark'), (0.022, 0.023, 0.027), 0.42, coat=0.3, bump=1, wear=0.4),
        rubber=m_simple(N('rubber'), (0.014, 0.014, 0.016), 0.55, coat=0.15, bump=1.5), metal=m_simple(N('metal'), (0.56, 0.56, 0.58), 0.28, metal=1.0, bump=1),
        visor=m_visor(tag, p['eye']), glow_eye=m_glow(N('glow_ear'), *p['ear']), glow_core=m_glow(N('glow_core'), *p['core']), glow_pack=m_glow(N('glow_pack'), *p['pack']), glow_tip=m_glow(N('glow_tip'), *p['tip']))
HEAD = ('head_shell', 'head_inner', 'head_visor', 'ear_ring', 'ear_glow', 'ear_hub', 'ant_base')
# antennas: (root in head space, sideways tilt, length). Orange has one, blue has a pair of short ones
ANT = {'O': ((np.array([-0.035, 0.112, HC+0.163]), 0.0, 0.105),), 'B': ((np.array([-0.035, 0.112, HC+0.163]), 0.30, 0.074), (np.array([-0.035, -0.112, HC+0.163]), -0.30, 0.074))}
NSEG = 9
def antenna(coll, M, tag, k):
    """thin rod in segments so it can whip; returns list of segment objects and the tip lamp"""
    seg = []; L_ = ANT[tag][k][2]; N = NSEG
    for i in range(N):
        a = np.linspace(0, 2*np.pi, 13)[:-1]; r0 = 0.0036-0.0014*i/N; r1 = 0.0036-0.0014*(i+1)/N; h = L_/N*1.06; n = f'{tag}.ant{k}{i}'
        v = np.concatenate([np.stack([r0*np.cos(a), r0*np.sin(a), 0*a], 1), np.stack([r1*np.cos(a), r1*np.sin(a), 0*a+h], 1)])
        f = [[k_, (k_+1) % 12, 12+(k_+1) % 12, 12+k_] for k_ in range(12)]
        seg.append(obj(n, np_mesh(n, v, f, attrs=dict(ao=np.ones(24), curv=np.zeros(24))), coll, M['metal']))
    r = .0150 if tag == 'O' else .0125; nu, nv = 40, 20; u = np.linspace(0, 2*np.pi, nu, endpoint=False)[:, None]; v = np.linspace(0, np.pi, nv)[None]
    P = np.stack([r*np.sin(v)*np.cos(u), r*np.sin(v)*np.sin(u), r*np.cos(v)*np.ones_like(u)], -1).reshape(-1, 3); i = np.arange(nu)[:, None]*nv; j = ((np.arange(nu)+1) % nu)[:, None]*nv; q = np.arange(nv-1)[None]
    t = obj(f'{tag}.tip{k}', np_mesh(f'{tag}.tip{k}', P, np.stack([i+q, i+q+1, j+q+1, j+q], -1).reshape(-1, 4)), coll, M['glow_tip']); return seg, t
_ME = {}
def assemble(coll=None, tag='O'):
    M = materials(tag); O = {}; c = coll or bpy.context.scene.collection
    for n, (_, _, _, _, m) in PARTS.items():
        if n not in _ME:
            z = np.load(f'{CACHE}/{n}.npz'); _ME[n] = np_mesh(n, z['v'], z['f'], z['n'], dict(curv=z['curv'], ao=z['ao'])); me = _ME[n]
        else: me = _ME[n].copy()
        me.name = f'{tag}.{n}'; me.materials.clear(); me.materials.append(M['paint_head'] if n == 'head_shell' else M[m])
        paired = n in ('shoulder', 'upper_arm', 'forearm', 'cuff', 'hand', 'hip', 'thigh', 'thigh_guard', 'shin', 'knee_cap', 'boot', 'boot_toe', 'boot_sole', 'ankle')
        for s in (('.L', '.R') if paired else ('',)): O[n+s] = obj(f'{tag}.{n}{s}', me, c)
        if n == 'ant_base' and tag == 'B': O['ant_base2'] = obj('B.ant_base2', me, c)
    O['_ant'] = [antenna(c, M, tag, k) for k in range(len(ANT[tag]))]
    return O, M
def score_image(tag, txt, k=1.0):
    """digits as a soft-edged height map (0.5 on the outline) for the visor; k squeezes them like a slot reel"""
    from PIL import Image, ImageDraw, ImageFont; import cv2
    S = 4; W, H = 256*S, 144*S; im = Image.new('L', (W, H)); d = ImageDraw.Draw(im); f = ImageFont.truetype(os.path.join(os.path.dirname(__file__), '../fonts/DelaGothicOne-Regular.ttf'), int(118*S*(1 if len(txt) < 3 else .80))); d.text((W/2, H/2), txt, font=f, fill=255, anchor='mm')
    a = np.asarray(im, np.uint8); a = cv2.warpAffine(a, np.array([[1, 0, 0], [0, k, H/2*(1-k)]], np.float32), (W, H)); q = (a > 127).astype(np.uint8)
    s = cv2.distanceTransform(q, cv2.DIST_L2, 5)-cv2.distanceTransform(1-q, cv2.DIST_L2, 5); s = cv2.resize(s/S, (256, 144), interpolation=cv2.INTER_AREA)*(.288/256)      # signed distance in metres
    v = np.clip(.5+s/.120, 0, 1)[::-1].astype(np.float32); b = np.ones((144, 256, 4), np.float32); b[..., :3] = v[..., None]; m = bpy.data.images['visor_text.'+tag]; m.pixels.foreach_set(b.ravel()); m.update(); m.update_tag()
