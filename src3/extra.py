"""Set pieces added for the race: the OPUS 5.6 sign, the big LED sunset with its walkway and top beam, lamp-rope zip line,
pipe rack, harbour and the real moon."""
import bpy, numpy as np, math
from city import *; from city import _round
import geo as Q, title_v
from mathutils import Matrix
R_ = Q.R_
def text_mesh(name, body, fontfile, size, mat, M, coll, extrude=.1, bevel=0., fill=True, offset=0., res=6, glow=1.0, align='CENTER'):
    cu = bpy.data.curves.new(name, 'FONT'); cu.body = body; cu.font = bpy.data.fonts.load(f'{R_}/fonts/{fontfile}', check_existing=True); cu.size = size; cu.align_x = align; cu.align_y = 'BOTTOM_BASELINE' if align == 'LEFT' else 'CENTER'; cu.extrude = extrude; cu.bevel_depth = bevel; cu.bevel_resolution = 2; cu.offset = offset; cu.resolution_u = res; cu.fill_mode = 'BOTH' if fill else 'NONE'
    o = bpy.data.objects.new(name, cu); coll.objects.link(o); dg = bpy.context.evaluated_depsgraph_get(); me = bpy.data.meshes.new_from_object(o.evaluated_get(dg)); bpy.data.objects.remove(o); me.materials.clear(); me.materials.append(mat)
    a = me.attributes.new('glow', 'FLOAT', 'FACE'); a.data.foreach_set('value', np.full(len(me.polygons), glow, np.float32)); q = bpy.data.objects.new(name, me); coll.objects.link(q); q.matrix_world = Matrix(M); return q
# ------------------------------------------------------------------ OPUS 5.6
CORAL, HOT = (1.0, .20, .045), (1.0, .42, .15)
def m_letter(k):
    """acrylic face and glass tube of one letter; the value node 'on' switches it"""
    g = G(f'opus_face{k}'); on = g.value('on', 1.0); s = g.xyz(g.geo('Position')); fall = g.smooth(g.noise(g.geo('Position'), 1.7, 2, .5), .3, .7, .78, 1.10); f = g.surf(g.bsdf(Base_Color=(.30, .055, .020), Roughness=.22, Coat_Weight=.6, Coat_Roughness=.06, Emission_Color=CORAL, Emission_Strength=g.mul(g.mul(on, 1.25), fall))); f.cycles.emission_sampling = 'FRONT'
    g = G(f'opus_tube{k}'); on = g.value('on', 1.0); t = g.surf(g.bsdf(Base_Color=(.50, .44, .40), Roughness=.10, Coat_Weight=1.0, Emission_Color=HOT, Emission_Strength=g.mul(on, 9.0))); t.cycles.emission_sampling = 'NONE'
    return f, t
def opus(M, C):
    """channel letters with a neon outline, each on its own switch, on a steel frame along the edge of roof A"""
    o = Q.OPUS; ctrl = []; zc = o['z0']; b = MB(); y = o['y']
    for k, g in enumerate(Q.GLYPH):
        f, t = m_letter(k); bas = basis((0, y, zc), [1., 0, 0], [0, 0, 1.], [0, -1., 0])
        objs = [text_mesh(f'opus_f{k}', g['c'], o['font'], o['size'], f, bas@Tm((0, 0, .02)), C, extrude=.10, align='LEFT'), text_mesh(f'opus_b{k}', g['c'], o['font'], o['size'], M['metal_d'], bas@Tm((0, 0, -.13)), C, extrude=.07, bevel=.035, align='LEFT'), text_mesh(f'opus_t{k}', g['c'], o['font'], o['size'], t, bas@Tm((0, 0, .175)), C, extrude=0, bevel=.026, fill=False, offset=-.045, align='LEFT')]
        v = np.array([p.co[:] for p in objs[0].data.vertices]); dx = g['x']-(v[:, 0].min()+v[:, 0].max())/2
        for q in objs: q.matrix_world = Matrix(Tm((dx, 0, 0))@np.array(q.matrix_world))
        l = area(f'opus_l{k}', (g['x'], y-.30, zc+o['cap']/2), (g['x'], y-3, zc+o['cap']/2-.35), max(g['w'], .3), (1.0, .30, .10), 100, size_y=o['cap'], coll=C, glossy=False); ctrl.append((f.node_tree.nodes['on'], t.node_tree.nodes['on'], l, 95.0*(g['w']/1.0)))
        for zz in (.35, .8): air((g['x'], y-.3, zc+o['cap']*zz), (1.0, .26, .07), 2.0*g['w'], .6)
    x0, x1, z0, z1 = o['x0']-.34, o['x1']+.34, zc-.27, zc+o['cap']+.27; F = lambda d: (lambda u, v: (u, y+d, v))
    b.tube(_round([(x0, z0), (x1, z0), (x1, z1), (x0, z1)], .30, F(-.02), 8), .026, 'n_cyan', 8, closed=True, glow=9); b.tube(_round([(x0+.10, z0+.10), (x1-.10, z0+.10), (x1-.10, z1-.10), (x0+.10, z1-.10)], .22, F(-.02), 8), .013, 'n_violet', 8, closed=True, glow=8)
    for z in (z0, z0+.62, z1-.62, z1): b.cyl((x0, y+.24, z), (x1, y+.24, z), .024, 'metal_d', seg=8)
    n = 9
    for i in range(n):
        x = x0+(x1-x0)*i/(n-1); b.cyl((x, y+.24, 0), (x, y+.24, z1+.05), .030, 'metal_d', seg=8); b.cyl((x, y+.24, 0), (x, y+.24, .02), .08, 'metal_d', seg=10); b.cyl((x, y+.24, z1-.5), (x, y+.95, .02), .022, 'metal_d', seg=6)
        if i < n-1: b.cyl((x, y+.24, .10), (x+(x1-x0)/(n-1), y+.24, z0), .014, 'metal_d', seg=6)
    for g in Q.GLYPH: b.cyl((g['x'], y+.24, zc+.25), (g['x'], y+.10, zc+.25), .02, 'metal_d', seg=6); b.tube([(g['x']+.1, y+.12, zc+.3), (g['x']+.16, y+.26, zc-.1), (g['x']+.05, y+.27, z0-.02)], .009, 'cable', 5)
    b.cbox((x0+.35, y+.27, .32), (x0+.80, y+.47, .92), 'metal_g', .01); b.box((x0+.55, y+.262, .72), (x0+.60, y+.27, .77), 'n_green', glow=5)
    b.bake('opus_frame', M, C); air((0.5*(x0+x1), y-.1, z0), (.05, .70, 1.0), 2.4, 2.6); air((0.5*(x0+x1), y-.1, z1), (.05, .70, 1.0), 2.0, 2.6); return ctrl
# ------------------------------------------------------------------ LED wall
LW, LH = 752, 424
MIDNIGHT = 52.0                                                        # film seconds when the year turns
_led = {}
def _glyphs(txt, font, px, cx, cy, sx=1.0):
    """text as an anti-aliased mask on the LED raster (centre in metres from the middle / from the bottom)"""
    k = (txt, font, px, round(cx, 3), round(cy, 3))
    if k not in _led:
        from PIL import Image, ImageDraw, ImageFont
        im = Image.new('L', (LW*3, LH*3)); d = ImageDraw.Draw(im); m = LW/Q.LED['w']; d.text(((LW/2+cx*m)*3, (LH-cy*m)*3), txt, font=ImageFont.truetype(f'{R_}/fonts/{font}', int(px*3)), fill=255, anchor='mm'); a = np.asarray(im.resize((LW, LH), Image.LANCZOS), np.float32)/255
        if len(_led) > 60: [_led.pop(q) for q in [q for q in _led if isinstance(q, tuple)][:30]]
        _led[k] = a
    return _led[k]
def led_frame(t):
    """the picture on the wall at film time t (linear RGB, one value per LED): a 24-hour sunset with the New Year countdown on it, then the party"""
    import cv2; from scipy.ndimage import gaussian_filter1d as gf
    if 'c1' not in _led:
        r = np.random.default_rng(4)
        for k_, sx, sy in (('c1', 70, 3.2), ('c2', 22, 1.7)): n = gf(gf(r.standard_normal((LH, LW*2)).astype(np.float32), sx, axis=1, mode='wrap'), sy, axis=0); _led[k_] = n/n.std()
    y, x = np.mgrid[0:LH, 0:LW].astype(np.float32); X = (x/LW-.5)*Q.LED['w']; Z = (1-(y+.5)/LH)*Q.LED['h']; hz = 1.70; sm = lambda a, b, v: np.clip((v-a)/(b-a), 0, 1)**2*(3-2*np.clip((v-a)/(b-a), 0, 1)); left = MIDNIGHT-t
    over = lambda c, m, col, k=1.0: c*(1-m[..., None])+m[..., None]*np.array(col, np.float32)*k
    if left > 0:
        u = np.clip((Z-hz)/(Q.LED['h']-hz), 0, 1); st = [(0, (1.0, .42, .07)), (.22, (1.0, .15, .13)), (.48, (.72, .045, .30)), (.75, (.20, .022, .36)), (1, (.035, .016, .20))]; c = np.stack([np.interp(u, [a for a, _ in st], [b[i] for _, b in st]) for i in range(3)], -1).astype(np.float32)
        cl = np.roll(_led['c1'], int(t*7), 1)[:, :LW]+.45*np.roll(_led['c2'], int(t*13), 1)[:, :LW]; cl = sm(.75, 1.9, cl)*np.clip(1.35-u, 0, 1); c = c*(1-.55*cl[..., None])+cl[..., None]*np.array([1.0, .30, .22], np.float32)*.75
        zc, R = 2.75, 2.45; r = np.hypot(X, Z-zc); gap = ((Z-zc+t*.10) % .46)/.46; w = np.clip((zc+1.35-Z)/3.6, 0, .62); sun = (r < R)&((gap > w)|(Z > zc+1.35)); g = np.clip((Z-hz)/4.2, 0, 1)[..., None]; s = np.array([1.0, .34, .05], np.float32)*(1-g)+np.array([1.0, .80, .26], np.float32)*g; c = np.where(sun[..., None], s*1.35, c+np.exp(-np.maximum(r-R, 0)/.85)[..., None]*np.array([.38, .10, .03], np.float32))
        d = np.clip((hz-Z)/hz, 0, 1); wt = Z < hz; k = 5/(.10+d); q = np.sin(k*9+t*2.2+1.6*np.sin(X*1.1+t*.7))+.8*np.sin(k*21-t*3.1+2.2*np.sin(X*2.3-t*.9)); band = np.exp(-(X/(.9+2.3*d))**2); gl = sm(.35-.9*band, 1.5, q)*(.16+1.0*band); wa = np.array([.055, .018, .16], np.float32)+d[..., None]*np.array([.02, .02, .08], np.float32)+gl[..., None]*np.array([1.0, .40, .10], np.float32); c = np.where(wt[..., None], wa, c)
        n = int(np.ceil(left-1e-6)); f = n-left                       # seconds shown, time since the last tick
        if n > 10:
            m = _glyphs(f'00:{n:02d}', 'DelaGothicOne-Regular.ttf', 150, 0, 5.55); hd = _glyphs('跨年煙花倒數', 'ZenMaruGothic-Black.ttf', 40, 0, 7.62)
        else:
            p = 1+.22*np.exp(-f/.09)*np.cos(f*30); m = _glyphs(str(n), 'DelaGothicOne-Regular.ttf', 318, 0, 4.15); m = cv2.warpAffine(m, cv2.getRotationMatrix2D((LW/2, LH*(1-4.15/Q.LED['h'])), 0, float(p)), (LW, LH)); hd = m*0; c = c*(.62+.55*np.exp(-f/.16))
        sh = np.clip(cv2.GaussianBlur(np.maximum(m, hd), (0, 0), 9)*1.5, 0, 1); c = c*(1-.72*sh[..., None]); big = n <= 10; g = np.clip((Z-(1.55 if big else 4.3))/(5.2 if big else 2.5), 0, 1)[..., None]; col = np.array([1.0, .50, .14], np.float32)*(1-g)+np.array([1.0, .93, .80], np.float32)*g
        c = c*(1-m[..., None])+m[..., None]*col*((.88 if big else 1.25)+.9*np.exp(-f/.10)); c = over(c, hd, (1.0, .88, .78), 1.25); return np.clip(c, 0, 2.6)
    s = -left; r = np.hypot(X*.75, Z-4.2); c = np.stack([.30*np.exp(-r/3.4)+.035, .030*np.exp(-r/3.0)+.004, .070*np.exp(-r/4.5)+.035], -1).astype(np.float32); a = np.arctan2(Z-4.0, X); ray = sm(.55, .95, .5+.5*np.sin(a*14+s*.9))*np.exp(-r/6.5); c += ray[..., None]*np.array([.34, .085, .02], np.float32)
    rg = np.random.default_rng(12); n = 420; px, vz, ph, sz, ci = rg.uniform(0, LW, n), rg.uniform(38, 120, n), rg.uniform(0, LH+60, n), rg.uniform(1.0, 2.7, n), rg.integers(0, 5, n); C = np.array([(1.0, .62, .10), (1.0, .16, .10), (1.0, .85, .55), (.10, .75, 1.0), (1.0, .20, .55)], np.float32)      # confetti
    for i in range(n): yy = (ph[i]+vz[i]*s) % (LH+60)-30; xx = px[i]+9*np.sin(s*2.2+ph[i]); h = max(1, int(sz[i]*(1.2+abs(np.sin(s*6+ph[i])))*1.3)); w_ = max(1, int(sz[i]*1.4)); y0, x0 = int(yy), int(xx); c[max(y0, 0):max(y0+h, 0), max(x0, 0):max(x0+w_, 0)] = C[ci[i]]*1.35
    p = 1+.16*np.exp(-s/.10)*np.cos(s*24); m = _glyphs('2027', 'DelaGothicOne-Regular.ttf', 196, 0, 3.55); m = cv2.warpAffine(m, cv2.getRotationMatrix2D((LW/2, LH*(1-3.55/Q.LED['h'])), 0, float(p)), (LW, LH)); hd = _glyphs('新年快樂', 'ZenMaruGothic-Black.ttf', 74, 0, 6.72); sh = np.clip(cv2.GaussianBlur(np.maximum(m, hd), (0, 0), 7)*1.6, 0, 1); c = c*(1-.85*sh[..., None]); g = np.clip((Z-1.9)/3.4, 0, 1)[..., None]; gold = np.array([1.0, .42, .06], np.float32)*(1-g)+np.array([1.0, .88, .46], np.float32)*g
    c = c*(1-m[..., None])+m[..., None]*gold*2.0; c = over(c, hd, (1.0, .93, .84), 1.8); return np.clip(c*(1+.7*np.exp(-s/.12))+.22*np.exp(-s/.06), 0, 2.8).astype(np.float32)
def led_mat():
    g = G('led'); im = bpy.data.images.new('led_img', LW, LH, float_buffer=True, alpha=False); im.colorspace_settings.name = 'Linear Rec.709'; uv = g.tc('UV'); s = g.xyz(uv); t = g.img(im, uv, interp='Closest', ext='EXTEND')
    fx = g.sub(g.m('FRACT', g.mul(s[0], LW)), .5); fy = g.sub(g.m('FRACT', g.mul(s[1], LH)), .5); r = g.m('SQRT', g.add(g.mul(fx, fx), g.mul(fy, fy))); dot = g.mul(g.smooth(r, .27, .43, 1, 0), 1/.385)
    dist = g.n('CameraData', out='View Distance'); m = g.mixf(g.smooth(dist, 5.0, 10.0), dot, 1.0); on = g.value('led', 1.0)
    mt = g.surf(g.bsdf(Base_Color=(.006, .006, .007), Roughness=.55, Emission_Color=t, Emission_Strength=g.mul(g.mul(m, on), 1.55))); mt.cycles.emission_sampling = 'NONE'; return mt, im
def set_led(im, t): a = np.ones((LH, LW, 4), np.float32); a[..., :3] = led_frame(t)[::-1]; im.pixels.foreach_set(a.ravel()); im.update(); im.update_tag()
def led_wall(M, C):
    L = Q.LED; M['led'], im = led_mat(); b = MB(); x, y, z, w, h = L['x'], L['y'], L['z'], L['w'], L['h']; z0, z1 = L['bot'], L['top']
    b.quad((x, y+w/2, z0), (x, y-w/2, z0), (x, y-w/2, z1), (x, y+w/2, z1), 'led', uvr=(0, 0, 1, 1)); b.cbox((x+.004, y-w/2-.10, z0-.10), (x+.24, y+w/2+.10, z1+.02), 'metal_d', .02)
    for s in (-1, 1): b.cbox((x-.06, y+s*(w/2+.06)-.06, z0-.12), (x+.10, y+s*(w/2+.06)+.06, z1+.10), 'metal_d', .015)
    b.cbox((x-.06, y-w/2-.12, z0-.13), (x+.10, y+w/2+.12, z0-.01), 'metal_d', .015)
    B = Q.BEAM; b.cbox((B['x0'], y-w/2-.14, B['z']-.15), (B['x1'], y+w/2+.14, B['z']), 'metal_g', .022)          # the seat
    for i in range(24): yy = y-w/2+w*(i+.5)/24; b.cyl((B['x0']+.05, yy, B['z']), (B['x0']+.05, yy, B['z']+.006), .013, 'steel', seg=6); b.cyl((B['x1']-.05, yy, B['z']), (B['x1']-.05, yy, B['z']+.006), .013, 'steel', seg=6)
    for i in range(7): yy = -7+14*i/6; b.cyl((x+.34, yy, -3), (x+.34, yy, z1), .10, 'metal_d', seg=8); b.cyl((40, yy, -3), (x+.34, yy, 7), .07, 'metal_d', seg=6)
    for zz in np.arange(.8, z1, 1.25): b.cyl((x+.30, y-w/2, zz), (x+.30, y+w/2, zz), .045, 'metal_d', seg=6)
    b.tube(_round([(-w/2-.16, z0-.18), (w/2+.16, z0-.18), (w/2+.16, z1+.02), (-w/2-.16, z1+.02)], .16, lambda u, v: (x-.03, u, v)), .020, 'n_violet', 6, closed=True, glow=7)
    b.bake('ledscreen', M, C); b = MB()                 # own object: a shot may fly the wall out and shoot from behind it
    # walkway: bearing bars you can see the street through, kick plates, railing with a gap where the rope arrives
    c = Q.CAT; n = int((c['y1']-c['y0'])/.075)
    for i in range(n+1): yy = c['y0']+(c['y1']-c['y0'])*i/n; b.box((c['x0']+.05, yy-.004, c['z']-.030), (c['x1'], yy+.004, c['z']), 'metal_g')
    for xx in np.arange(c['x0']+.05, c['x1'], .16): b.box((xx-.004, c['y0'], c['z']-.016), (xx+.004, c['y1'], c['z']-.002), 'metal_g')
    b.cbox((c['x0'], c['y0']-.05, c['z']-.13), (c['x0']+.05, c['y1']+.05, c['z']+.012), 'metal_g', .008); b.cbox((c['x1']-.05, c['y0']-.05, c['z']-.13), (c['x1'], c['y1']+.05, c['z']-.03), 'metal_d', .008)
    for yy in np.linspace(c['y0'], c['y1'], 9): b.cbox((c['x0']+.05, yy-.035, c['z']-.13), (c['x1']+.4, yy+.035, c['z']-.032), 'metal_d', .008); b.cyl((c['x0']+.1, yy, c['z']-.1), (36.3, yy, c['z']-1.5), .03, 'metal_d', seg=6)
    for y0, y1 in ((c['y0'], -1.75), (1.75, c['y1'])): b.merge(rail((c['x0']+.03, y0, c['z']), (c['x0']+.03, y1, c['z']), .80, 'metal_g'))
    for i, yy in enumerate((-6.4, -4.2, 4.2, 6.4)): b.box((c['x0']-.012, yy-.55, c['z']-.10), (c['x0'], yy+.55, c['z']-.03), 'n_amber' if i % 2 else 'n_cyan', glow=6)
    b.cyl(tuple(Q.ZIP1+[.28, 0, 0]), tuple(Q.ZIP1+[-.05, 0, 0]), .022, 'steel', seg=10); b.cbox(tuple(Q.ZIP1+[.12, -.09, -.09]), tuple(Q.ZIP1+[.26, .09, .09]), 'metal_g', .01)
    b.bake('ledwall', M, C)
    for i in range(6):
        for zz, cc in ((1.0, (1.0, .30, .08)), (3.2, (1.0, .42, .10)), (5.6, (.85, .10, .25)), (7.6, (.25, .04, .36))): air((x-.5, -6+12*i/5, zz), cc, 16.0, 1.6)
    return im
def card_image(name, path):
    """lettering painted on a transparent ground, as light: linear, premultiplied"""
    from PIL import Image; a = np.asarray(Image.open(path).convert('RGBA'), np.float32)/255; c = np.where(a[..., :3] <= .04045, a[..., :3]/12.92, ((a[..., :3]+.055)/1.055)**2.4)*a[..., 3:]; a = np.concatenate([c, a[..., 3:]], -1)[::-1]; h, w = a.shape[:2]
    im = bpy.data.images.new(name, w, h, float_buffer=True, alpha=True); im.colorspace_settings.name = 'Linear Rec.709'; im.alpha_mode = 'CHANNEL_PACKED'; im.pixels.foreach_set(np.ascontiguousarray(a, np.float32).ravel()); im.update(); im.pack(); return im, w/h
def m_card(name, im, cover, k, tint, order=None):
    """glowing lettering. 'reveal' runs 0..1 along the line and writes it, 'glint' is a highlight travelling over it"""
    g = G(name); uv = g.tc('UV'); x = g.xyz(uv); nd = g.n('TexImage', out=None, props=dict(image=im, interpolation='Cubic', extension='CLIP'), Vector=uv); c, a = g.mix(1.0, nd.outputs[0], tint, 'MULTIPLY'), nd.outputs[1]; pw, rv, gl = g.value('power', 0.0), g.value('reveal', 2.0), g.value('glint', -1.0)
    d = g.sub(rv, order(g, x) if order else x[0]); on = g.smooth(d, 0.0, .09); q = g.mul(g.sub(d, .035), 1/.040); front = g.m('EXPONENT', g.mul(g.mul(q, q), -1.0)); s = g.add(x[0], g.mul(x[1], .10)); q = g.mul(g.sub(s, gl), 1/.030); band = g.m('EXPONENT', g.mul(g.mul(q, q), -1.0)); e = g.add(on, g.add(g.mul(front, 2.2), g.mul(band, 1.9)))
    m = g.surf(g.adds(g.emit(c, g.mul(g.mul(e, pw), k)), g.n('BsdfTransparent', Color=g.sub(1.0, g.mul(g.mul(a, on), g.mul(cover, g.m('MINIMUM', pw, 1.0))))))); m.cycles.emission_sampling = 'NONE'; return m
def card(name, path, C, cover, k, tint=(1, 1, 1), order=None):
    im, ar = card_image(name, path); m = m_card(name, im, cover, k, tint, order); me = np_mesh(name, np.array([(0, .5, -.5), (0, -.5, -.5), (0, -.5, .5), (0, .5, .5)], np.float32), np.array([(0, 1, 2, 3)]), uv=np.array([(0, 0), (1, 0), (1, 1), (0, 1)], np.float32), mats=[m]); o = bpy.data.objects.new(name, me); C.objects.link(o); o.visible_shadow = o.visible_diffuse = False; o.hide_render = True; return o, m.node_tree.nodes, ar
def set_card(c, centre, width, power, reveal=2.0, glint=-1.0):
    """place a card facing -x; power 0 takes it off the stage"""
    o, n, ar = c; o.hide_render = power <= 1e-3; o.location = centre; o.scale = (1, width, width/ar); n['power'].outputs[0].default_value = power; n['reveal'].outputs[0].default_value = reveal; n['glint'].outputs[0].default_value = glint
SIGC, SIGW = (36.12, 0.0, 8.272), 1.92                                 # the maker's name: neon script under the seat
def signature(M, C):
    c = card('credit', R_+'/title/C1.png', C, .0, 2.6); l = area('sig_light', (SIGC[0]-.05, 0, SIGC[2]+.05), (SIGC[0]-3, 0, SIGC[2]+.35), SIGW*.8, (1.0, .50, .30), 0.0, size_y=.2, coll=C, glossy=False); return c, l
TITLE = 'A1.png'
def greeting(M, C): return card('title', R_+'/title/'+TITLE, C, .90, 1.25, (1.0, .80, .46), title_v.order_nodes if TITLE == 'V1.png' else None)
# ------------------------------------------------------------------ roof C extras: rope post, pipe rack
def roof_c(M, C):
    b = MB(); P = Q.ZIP0; zc = Q.ZC; b.cyl((P[0], 0, zc), (P[0], 0, P[2]+.10), .045, 'metal_g', seg=14); b.cyl((P[0], 0, zc), (P[0], 0, zc+.03), .14, 'metal_g', seg=16); k = MB(); k.cbox((P[0]-.10, -.10, P[2]-.10), (P[0]+.06, .10, P[2]+.10), 'metal_g', .012); k.bake('clampA', M, C)
    for a in (2.2, 4.1): b.cyl((P[0], 0, P[2]-.3), (P[0]+1.1*np.cos(a), 1.1*np.sin(a), zc), .007, 'cable', seg=5)
    b.merge(wire((P[0], 0, P[2]), (24.0, -2.9, zc+3.0), .25, bulbs=6, glow=22, fine=True)); b.merge(wire((P[0], 0, P[2]), (24.6, 3.5, zc+2.6), .25, bulbs=6, glow=22, fine=True))
    r = Q.RACK; x, z, y = r['x'], r['z'], r['y']; b.cyl((x, -y, z+.05), (x, y, z+.05), .05, 'pipe', seg=14); b.cyl((x+.16, -y, z+.04), (x+.16, y, z+.04), .035, 'metal_g', seg=12); b.cyl((x+.27, -y, z+.03), (x+.27, y, z+.03), .025, 'pipe', seg=10)
    for i in range(24): yy = -y+.1+(2*y-.2)*i/23; b.cyl((x, yy, z+.05), (x, yy+.09, z+.05), .0515, 'n_amber' if False else ('black' if i % 2 else 'taxi'), seg=14, caps=False)
    for s in (-1, 1):
        b.cyl((x+.05, s*y, zc), (x+.05, s*y, z+.12), .035, 'metal_g', seg=10); b.cyl((x+.24, s*y, zc), (x+.24, s*y, z+.12), .035, 'metal_g', seg=10); b.cbox((x-.08, s*y-.05, z-.06), (x+.36, s*y+.05, z), 'metal_g', .008)
        b.cyl((x, s*y, z+.05), (x-1.9, s*(y+1.2), z-.45), .05, 'pipe', seg=12); b.cyl((x+.05, s*y, z+.14), (x+.05, s*y, z+.24), .05, 'n_red', seg=12, glow=7); air((x, s*y, z+.2), (1, .05, .03), .6, .2)
    b.bake('roofc', M, C)
# ------------------------------------------------------------------ harbour behind the wall
def m_sea():
    g = G('sea'); p = g.geo('Position'); w = g.value('seat', 0.0); d = g.n('CameraData', out='View Distance'); q = g.vm('MULTIPLY', p, (1.0, .55, 1.0)); far_ = g.smooth(d, 80, 1500, 0, 1, 'LINEAR')
    h = g.add(g.mul(g.noise(q, .22, 3, .6, dim='4D', w=w), .55), g.add(g.mul(g.noise(q, .9, 3, .6, dim='4D', w=g.mul(w, 1.7)), .16), g.mul(g.noise(q, 3.6, 2, .5, dim='4D', w=g.mul(w, 2.6)), .035)))
    return g.surf(g.bsdf(Base_Color=(.0015, .0030, .0060), Roughness=g.mixf(far_, .10, .24), IOR=1.33, Normal=g.bump(h, 1.0, g.mixf(far_, .85, .55))))
def harbour(M, C):
    M['sea'] = m_sea(); x0 = Q.SHORE; b = MB(); z = Q.ZS-1.2; b.quad((x0, -14000, z), (22000, -14000, z), (22000, 14000, z), (x0, 14000, z), 'sea'); b.box((x0-3, -260, z-3), (x0, 260, Q.ZS+.25), 'conc'); r = np.random.default_rng(6)
    for y in np.arange(-250, 251, 7.5): b.cyl((x0-1.0, y, Q.ZS), (x0-1.0, y, Q.ZS+3.4), .06, 'metal_d', seg=5); b.box((x0-1.18, y-.16, Q.ZS+3.4), (x0-.82, y+.16, Q.ZS+3.7), 'lamp', glow=14)
    for i in range(170):                                 # city on the far side of the bay
        a = r.uniform(-1.05, 1.05); k = np.clip((abs(a)-.10)/.5, 0, 1); d = r.uniform(2600, 3600); w = r.uniform(30, 90); h = r.uniform(14, 55)*(.6+3.4*k)*(1 if r.random() < .8 else 1.6); x, y = 30+d*np.cos(a), d*np.sin(a); t = r.integers(6); u0 = t/6+r.random()*.05; v0 = r.random()*.4; du = min(.11, w*.0014); dv = min(.5, h*.0022)
        b.quad((x, y+w/2, z), (x, y-w/2, z), (x, y-w/2, z+h), (x, y+w/2, z+h), 'tower', uvr=(u0, v0, u0+du, v0+dv), glow=r.uniform(.5, 1.6))
        if r.random() < .12: b.box((x-3, y-2.0, z+h), (x, y+2.0, z+h+4), 'red_l', glow=10)
    for i in range(9):                                   # boats riding at anchor
        x, y = r.uniform(170, 900), r.uniform(-260, 260); y += np.sign(y)*30; s = r.uniform(.8, 1.6); b.box((x-2.2*s, y-7*s, z), (x+2.2*s, y+7*s, z+1.8*s), 'black'); b.box((x-1.5*s, y-2*s, z+1.8*s), (x+1.5*s, y+3*s, z+4.2*s), 'black'); b.box((x-1.55*s, y-1.6*s, z+2.6*s), (x-1.5*s, y+2.6*s, z+3.4*s), 'lamp', glow=5); b.cyl((x, y, z+4*s), (x, y, z+9*s), .08*s, 'black', seg=5); b.box((x-.2, y-.2, z+9*s), (x+.2, y+.2, z+9*s+.4), 'lamp', glow=60)
    return b.bake('harbour', M, C)
def moon(M, C):
    """disc, halo and drifting cloud bands on one additive card far away; hidden until the robots have climbed the wall"""
    P, R = Q.MOON['pos'], Q.MOON['R']; g = G('moon'); s = g.xyz(g.tc('UV')); U = 9.0; V = 4.2; px = g.mul(g.sub(s[0], .5), 2*U); pz = g.add(g.mul(s[1], 2*V), -1.35); r = g.m('SQRT', g.add(g.mul(px, px), g.mul(pz, pz)))       # units: moon radii
    im = load('moon.exr'); d = g.img(im, g.vec(g.add(g.m('DIVIDE', px, 2.04), .5), g.add(g.m('DIVIDE', pz, 2.04), .5), 0), interp='Cubic', ext='CLIP'); dr = g.value('drift', 0.0)
    def cl(sx, sy, ox, oy, k, lo, hi): t = g.xyz(g.img(load('clouds.exr', True), g.vec(g.add(g.mul(px, sx), g.add(ox, g.mul(dr, k))), g.add(g.mul(pz, sy), oy), 0), interp='Cubic')); return g.smooth(g.add(t[0], g.mul(t[1], .38)), lo, hi)
    c1 = g.mul(cl(.055, .100, .10, .30, 1.0, .35, 2.1), .92); c2 = g.mul(cl(.082, .17, .62, .55, 1.7, .55, 2.3), .70); low = g.smooth(pz, -1.7, .3, 1.0, .55); c = g.m('MINIMUM', g.mul(g.add(c1, g.mul(c2, .8)), low), 1.0); tr = g.sub(1.0, g.mul(c, .90))
    halo = g.add(g.mul(g.m('EXPONENT', g.mul(g.m('MAXIMUM', g.sub(r, 1.0), 0), -2.6)), .115), g.mul(g.m('EXPONENT', g.mul(r, -.42)), .070)); lit = g.mul(c, g.add(g.mul(g.m('EXPONENT', g.mul(g.m('MAXIMUM', g.sub(r, .9), 0), -1.25)), .50), .012))
    e = g.mix(1.0, g.mix(1.0, g.mix(1.0, d, g.vec(tr, tr, tr), 'MULTIPLY'), g.mix(1.0, (.62, .74, 1.0), g.vec(halo, halo, halo), 'MULTIPLY'), 'ADD'), g.mix(1.0, (1.0, .90, .78), g.vec(lit, lit, lit), 'MULTIPLY'), 'ADD'); pw = g.value('power', 1.0)
    fade = g.mul(g.smooth(g.m('ABSOLUTE', px), U*.62, U*.98, 1, 0), g.smooth(pz, -1.35, -.95)); fade = g.m('MAXIMUM', fade, g.smooth(r, 1.02, 1.2, 1, 0)); fade = g.mul(fade, g.smooth(pz, 4.4, 6.8, 1, 0)); em = g.emit(e, g.mul(g.mul(pw, fade), 2.6)); M['moon'] = g.surf(g.adds(em, g.transp())); M['moon'].cycles.emission_sampling = 'NONE'
    b = MB(); lo, hi = -1.35, -1.35+2*V; b.quad((P[0], U*R, P[2]+lo*R), (P[0], -U*R, P[2]+lo*R), (P[0], -U*R, P[2]+hi*R), (P[0], U*R, P[2]+hi*R), 'moon', uvr=(0, 0, 1, 1)); o = b.bake('moon_card', M, C); o.visible_shadow = False; o.visible_diffuse = False; o.hide_render = True
    l = bpy.data.lights.new('moonlight', 'SUN'); l.color = (.74, .84, 1.0); l.energy = 0.0; l.angle = math.radians(3.0); so = bpy.data.objects.new('moonlight', l); C.objects.link(so); from mathutils import Vector; so.rotation_euler = Vector((-math.cos(.32), .10, -math.sin(.32))).to_track_quat('-Z', 'Y').to_euler(); return o, l
