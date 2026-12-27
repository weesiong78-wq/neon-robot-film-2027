"""Three shop signs asked for by name: 美嘉五金店, 國昌五金店 and 合風汽車與冷氣維修中心.
`python src3/sign_shops.py` draws the artwork (tex3/shops.jpg + shops.json); the set calls mats() and hang()."""
import numpy as np, os, json
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
MJ, GC, HF = '美嘉五金店', '國昌五金店', '合風汽車與冷氣維修中心'
# ---------------------------------------------------------------- artwork
def _rot(P, a, c):
    a = np.radians(a); p = np.array(P, float); return [tuple(q) for q in p@np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])+np.array(c)]
def _bar(d, p, q, w, col):
    d.line([tuple(p), tuple(q)], fill=col, width=int(w)); [d.ellipse((x-w/2, y-w/2, x+w/2, y+w/2), fill=col) for x, y in (p, q)]
def tools(d, cx, cy, s, col, bg):
    """hammer and spanner crossed"""
    c = (cx, cy); a = _rot([(0, -s*.62), (0, s*.95)], 42, c); _bar(d, *a, s*.24, bg); _bar(d, *a, s*.20, col)
    d.polygon(_rot([(-.62*s, -.98*s), (.30*s, -.98*s), (.62*s, -.80*s), (.62*s, -.70*s), (.30*s, -.56*s), (-.62*s, -.56*s)], 42, c), fill=col)
    a = _rot([(0, -s*.55), (0, s*.62)], -42, c); _bar(d, *a, s*.34, bg); _bar(d, *a, s*.20, col)
    for y, r, n in ((-.78, .36, -1), (.80, .27, 1)):
        x_, y_ = _rot([(0, y*s)], -42, c)[0]; d.ellipse((x_-r*s, y_-r*s, x_+r*s, y_+r*s), fill=col); k = r*.44
        d.polygon(_rot([(-k*s, (y+n*r*1.15)*s), (k*s, (y+n*r*1.15)*s), (k*s, (y+n*r*.02)*s), (0, (y-n*r*.22)*s), (-k*s, (y+n*r*.02)*s)], -42, c), fill=bg)
def car(d, cx, cy, s, col, bg):
    f = lambda P: [(cx+x*s, cy+y*s) for x, y in P]
    d.polygon(f([(-1.02, .34), (-1.02, -.02), (-.90, -.13), (-.62, -.18), (-.34, -.52), (-.22, -.58), (.30, -.58), (.44, -.52), (.72, -.16), (.96, -.08), (1.04, .04), (1.04, .34)]), fill=col)
    d.polygon(f([(-.46, -.17), (-.25, -.44), (-.03, -.44), (-.03, -.17)]), fill=bg); d.polygon(f([(.06, -.17), (.06, -.44), (.29, -.44), (.36, -.41), (.55, -.17)]), fill=bg)
    for x in (-.56, .58): d.ellipse((cx+(x-.29)*s, cy+.05*s, cx+(x+.29)*s, cy+.63*s), fill=bg); d.ellipse((cx+(x-.215)*s, cy+.125*s, cx+(x+.215)*s, cy+.555*s), fill=col); d.ellipse((cx+(x-.085)*s, cy+.255*s, cx+(x+.085)*s, cy+.425*s), fill=bg)
def snow(d, cx, cy, s, col, w=.13):
    for k in range(6):
        u = np.array([np.cos(np.radians(30+60*k)), np.sin(np.radians(30+60*k))]); v = np.array([-u[1], u[0]]); c = np.array([cx, cy]); _bar(d, c, c+u*s, w*s, col)
        for q, l in ((.46, .30), (.72, .24)):
            for g in (-1, 1): _bar(d, c+u*s*q, c+u*s*(q+l*.62)+v*s*l*.78*g, w*s*.86, col)
def lit(im, rng):
    """tubes behind acrylic: a little darker toward the rim, faint streaks and clouds"""
    from PIL import Image
    a = np.asarray(im, np.float32)/255; h, w = a.shape[:2]; yy, xx = np.mgrid[0:h, 0:w].astype(np.float32); m = min(h, w); e = np.minimum(np.minimum(xx, w-1-xx), np.minimum(yy, h-1-yy))/m
    n = lambda r, c: np.asarray(Image.fromarray((rng.random((max(r, 4), max(c, 4)))*255).astype(np.uint8)).resize((w, h), Image.BICUBIC), np.float32)/255
    g = (.80+.20*np.clip(e/.22, 0, 1)**.7)*(.93+.10*n(h//90, w//90))*(1-.10*np.clip(n(5, w//12)-.55, 0, 1)*2)
    return Image.fromarray((np.clip(a*g[..., None]*1.04, 0, 1)*255).astype(np.uint8))
def art():
    from PIL import Image, ImageDraw
    import tex_signs as T
    S = 2; q = lambda v: int(round(v*S*1.5)); rng = np.random.default_rng(2027); out = {}
    def slab(w, h, a, b, horizontal=False):
        t = np.linspace(0, 1, w if horizontal else h)[:, None]; c = np.array([int(a[i:i+2], 16) for i in (1, 3, 5)])*(1-t)+np.array([int(b[i:i+2], 16) for i in (1, 3, 5)])*t
        return Image.fromarray(np.broadcast_to(c[None] if horizontal else c[:, None], (h, w, 3)).astype(np.uint8).copy())
    def text(im, c, f, x, y, fill, bold=0, under=None):
        d = ImageDraw.Draw(im)
        if under: d.text((x+q(4), y+q(5)), c, font=f, fill=under, anchor='mm', stroke_width=q(bold+1.2), stroke_fill=under)
        d.text((x, y), c, font=f, fill=fill, anchor='mm', stroke_width=q(bold), stroke_fill=fill)
    for key, txt, f, a, b, ink, line, small, bold, size, under in (
            ('mj', MJ, 'maru', '#07298c', '#04175a', '#fff6da', '#ffc31f', 'HARDWARE', 0, 222, '#041350'),
            ('gc', GC, 'kai', '#5a0612', '#33030c', '#ffd35c', '#ffb638', 'SINCE 1988', 2.6, 232, '#1c0106')):
        assert T.has(f, txt); W, cell, top, foot = q(300), q(247), q(158), q(50 if key == 'mj' else 50); H = top+len(txt)*cell+foot; im = slab(W, H, a, b); d = ImageDraw.Draw(im)
        d.rounded_rectangle((q(11), q(11), W-q(11), H-q(11)), q(26), outline=line, width=q(7)); d.rounded_rectangle((q(26), q(26), W-q(26), H-q(26)), q(15), outline=line, width=q(2.6))
        tools(d, W/2, q(100), q(50), line, a)
        for k, c in enumerate(txt): text(im, c, T.font(f, q(size)), W/2, top+(k+.5)*cell, ink, bold, under)
        out[key] = im
    # the long board: warm on the car side, cold on the air-conditioning side
    H, cell, x0 = q(300), q(228), q(280); W = 2*x0+len(HF)*cell; im = slab(W, H, '#062068', '#031344'); d = ImageDraw.Draw(im)
    for y in (q(30), H-q(30)):
        t = np.linspace(0, 1, 400)
        for i, t_ in enumerate(t): x = q(26)+(W-q(52))*i/400; c = tuple(int(v) for v in np.array([255, 138, 30])*(1-t_)+np.array([70, 226, 255])*t_); d.rectangle((x, y-q(5), x+(W-q(52))/400+2, y+q(5)), fill=c)
    car(d, q(156), q(152), q(98), '#ff9d1c', '#05195a'); snow(d, W-q(154), H/2, q(88), '#5fe2ff'); f = T.font('sans', q(196))
    for k, c in enumerate(HF): text(im, c, f, x0+(k+.5)*cell, H/2-q(4), {2: '#ffa21c', 3: '#ffa21c', 5: '#55deff', 6: '#55deff'}.get(k, '#ffffff'), 0, '#03113f')
    out['hf'] = im
    out = {k: lit(v.resize((v.width//S, v.height//S), Image.LANCZOS), rng) for k, v in out.items()}
    A = Image.new('RGB', (max(out['hf'].width+16, 1200), out['mj'].height+out['hf'].height+24)); pos = dict(hf=(8, 8), mj=(8, out['hf'].height+16), gc=(out['mj'].width+24, out['hf'].height+16)); J = {}
    for k, (x, y) in pos.items():
        w, h = out[k].size; A.paste(out[k].resize((w+8, h+8)), (x-4, y-4)); A.paste(out[k], (x, y)); c = np.asarray(out[k], np.float32)/255; c = np.where(c <= .04045, c/12.92, ((c+.055)/1.055)**2.4).reshape(-1, 3).mean(0)
        J['shop_'+k] = dict(uv=(x/A.width, 1-(y+h)/A.height, (x+w)/A.width, 1-y/A.height), ar=w/h, col=[float(v) for v in c])
    A.save(R+'/tex3/shops.jpg', quality=94, subsampling=0); json.dump(J, open(R+'/tex3/shops.json', 'w')); print('shops', A.size, {k: round(v['ar'], 4) for k, v in J.items()})
# ---------------------------------------------------------------- set
def hang(b, M):
    """the two hardware shops left and right of the first gap, the garage on the wall above the OPUS 5.6 sign"""
    from city import vsign, hsign, YP
    M.update(mats()); k = dict(mat='sign_shop')
    vsign(b, 'shop_mj', (0, 5.2, 2.30), 1, .832, nd='n_mag', glow=3.0, gap=.88, **k); vsign(b, 'shop_gc', (6, 6.6, 2.72), -1, .98, nd='n_cyan', glow=3.2, **k)
    for z in (.95, 3.65): b.cyl((.02, 5.2, z+.55), (.95, 5.2, z+.02), .012, 'steel', seg=6)                     # stays of the long arms
    x, y, z, w = -4.52, YP-.64, 3.335, 8.45; hsign(b, 'shop_hf', (x, y, z), w, (0, -1), False, 2.7, 'n_amber', 7, **k)
    for q in np.linspace(-.46, .46, 7):
        for u in (-.27, .27): b.box((x+q*w-.022, y+.19, z+u-.022), (x+q*w+.022, YP+.02, z+u+.022), 'metal_d')
def mats():
    """the light-box material of the street signs, with its own picture"""
    import bpy, city
    from city import G, load
    g = G('sign_shop'); im = bpy.data.images.get('shops.jpg') or load('shops.jpg'); t = g.img(im, g.tc('UV'), ext='EXTEND')
    m = g.surf(g.bsdf(Base_Color=(.02, .02, .02), Roughness=.16, Emission_Color=t, Emission_Strength=g.attr('glow'))); m.cycles.emission_sampling = 'FRONT'
    city.tile_color('v0')
    for k, v in json.load(open(R+'/tex3/shops.json')).items(): city.SG[k] = v; city._mc[k] = np.array(v['col'], np.float32)
    return dict(sign_shop=m)
if __name__ == '__main__': art()
