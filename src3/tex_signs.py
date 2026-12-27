"""Sign artwork: light boxes and LED boards, packed in one atlas. All shop names are invented."""
import numpy as np, os, json, random
from PIL import Image, ImageDraw, ImageFont, ImageFilter
R = os.path.join(os.path.dirname(__file__), '..'); FD = R+'/fonts/'
FT = dict(dela='DelaGothicOne-Regular.ttf', maru='ZenMaruGothic-Black.ttf', marub='ZenMaruGothic-Bold.ttf', lub='WDXLLubrifontTC-Regular.ttf', kai='LXGWWenKaiTC-Bold.ttf', mono='Monoton-Regular.ttf',
          sans='NotoSansTC[wght].ttf', serif='NotoSerifTC[wght].ttf', orb='Orbitron[wght].ttf', yus='YuseiMagic-Regular.ttf')
def font(n, s):
    f = ImageFont.truetype(FD+FT[n], s)
    if '[' in FT[n]:
        try: f.set_variation_by_axes([900])
        except Exception: pass
    return f
from fontTools.ttLib import TTFont
_cm = {}
def has(n, txt):
    if n not in _cm: _cm[n] = set(TTFont(FD+FT[n], fontNumber=0).getBestCmap())
    return all(ord(c) in _cm[n] for c in txt if not c.isspace())
def pick(prefs, txt):
    for n in prefs:
        if has(n, txt): return n
    return 'sans'
def glyph(d, c, f, cx, cy, fill, **k): d.text((cx, cy), c, font=f, fill=fill, anchor='mm', **k)
# (text, style, background, ink, border, small text)
V = [('夜市', 'dela', '#b3061c', '#ffe9b0', '#ffcf4a', '24H'), ('電波酒店', 'lub', '#0a1030', '#5ff0ff', '#ff3fa4', 'HOTEL'), ('麵', 'dela', '#fff3d6', '#c3101c', '#c3101c', 'NOODLE'),
     ('月光大廈', 'serif', '#f7f2e6', '#10346e', '#10346e', ''), ('星河戲院', 'dela', '#1b0633', '#ff5fd0', '#59e6ff', 'CINEMA'), ('茶室', 'kai', '#0e5a3c', '#f8f0cf', '#e8c65a', 'TEA'),
     ('未來電器', 'lub', '#0b49b8', '#ffffff', '#ffe04a', ''), ('冰室', 'maru', '#e9fbff', '#0a7f9c', '#e5304a', 'COFFEE'), ('藥房', 'sans', '#0a8a4a', '#ffffff', '#ffffff', '＋'),
     ('桌球', 'dela', '#052e1c', '#74ffb0', '#ffd23f', 'POOL'), ('卡拉永夜', 'dela', '#2a0030', '#ff8af0', '#ffd23f', 'SING'), ('粥麵飯', 'kai', '#d81a1a', '#ffe88a', '#ffe88a', ''),
     ('鐘錶', 'serif', '#101010', '#ffd98a', '#ffd98a', 'WATCH'), ('旅館', 'maru', '#ff7a1a', '#fff6e0', '#fff6e0', 'INN'), ('雨後書店', 'kai', '#f4ecd8', '#3b2a1a', '#b3061c', 'BOOKS'),
     ('修理', 'lub', '#ffcf1a', '#141414', '#141414', 'FIX'), ('理髮', 'sans', '#f5f7ff', '#c3101c', '#1540a8', 'CUT'), ('當', 'serif', '#b3061c', '#ffffff', '#1fae62', ''),
     ('海鮮火鍋', 'dela', '#ff3b1a', '#fff2c4', '#ffffff', 'HOT POT'), ('針灸', 'kai', '#ffffff', '#0d6b3f', '#0d6b3f', ''), ('機械診所', 'lub', '#e8fff8', '#d0122a', '#0a8a8a', 'CLINIC'), ('糖水', 'maru', '#ff5a8a', '#fff7ef', '#fff7ef', 'SWEET')]
HZ = [('霓虹夜市', 'dela', '#12021f', '#ff4fb8', '#46e2ff'), ('大排檔', 'dela', '#c30f1a', '#ffe9b0', '#ffe9b0'), ('通宵營業', 'sans', '#fff7e0', '#d0122a', '#d0122a'), ('電子遊戲', 'lub', '#101a5c', '#7af7ff', '#ff5fd0'),
      ('金魚街', 'kai', '#ffefe0', '#e5401a', '#e5401a'), ('洗衣', 'maru', '#dff6ff', '#1254b8', '#1254b8'), ('蒸氣浴場', 'maru', '#0d4a6e', '#eafcff', '#ffb84a'), ('便利店', 'sans', '#ffffff', '#0a8a4a', '#ff7a1a')]
def shade(im, tubes, rng, k=1.0):
    """uneven back light, dirt and age of an acrylic light box"""
    a = np.asarray(im.convert('RGB'), np.float32)/255; h, w = a.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    g = np.zeros((h, w), np.float32)
    long_ = h >= w; n = max(1, tubes)
    for i in range(n):
        c = (i+.5)/n*(w if long_ else h); d = (xx if long_ else yy)-c
        g += np.exp(-(d/((w if long_ else h)/n*.42))**2)
    g = .62+.48*g/g.max()
    edge = np.minimum(np.minimum(xx, w-1-xx), np.minimum(yy, h-1-yy)); g *= .72+.28*np.clip(edge/(min(h, w)*.07), 0, 1)
    nz = np.asarray(Image.fromarray((rng.random((max(4, h//40), max(4, w//40)))*255).astype(np.uint8)).resize((w, h), Image.BICUBIC), np.float32)/255
    st = np.asarray(Image.fromarray((rng.random((6, max(6, w//10)))*255).astype(np.uint8)).resize((w, h), Image.BICUBIC), np.float32)/255
    g *= .86+.14*nz; g *= 1-.16*np.clip(st-.55, 0, 1)*2
    return Image.fromarray((np.clip(a*g[..., None]*k, 0, 1)*255).astype(np.uint8))
def icon(d, kind, cx, cy, s, col):
    w = max(3, int(s*.10))
    if kind == 'moon': d.ellipse((cx-s, cy-s, cx+s, cy+s), outline=col, width=w); d.arc((cx-s*.3, cy-s, cx+s*1.7, cy+s), 100, 260, fill=col, width=w)
    elif kind == 'bowl':
        d.chord((cx-s, cy-s*.6, cx+s, cy+s*1.1), 0, 180, fill=col); d.rectangle((cx-s*1.1, cy+s*.17, cx+s*1.1, cy+s*.30), fill=col)
        for q in (-.45, 0, .45): d.arc((cx+q*s-s*.18, cy-s*.9, cx+q*s+s*.18, cy-s*.2), 270, 90, fill=col, width=w); 
    elif kind == 'star':
        p = [(cx+np.sin(i*np.pi/5)*(s if i % 2 == 0 else s*.42), cy-np.cos(i*np.pi/5)*(s if i % 2 == 0 else s*.42)) for i in range(10)]; d.polygon(p, fill=col)
    elif kind == 'fish':
        d.ellipse((cx-s, cy-s*.45, cx+s*.55, cy+s*.45), outline=col, width=w); d.polygon([(cx+s*.45, cy), (cx+s*1.1, cy-s*.5), (cx+s*1.1, cy+s*.5)], outline=col, width=w); d.ellipse((cx-s*.65, cy-s*.15, cx-s*.45, cy+s*.05), fill=col)
    elif kind == 'cup':
        d.rounded_rectangle((cx-s*.7, cy-s*.4, cx+s*.5, cy+s*.7), int(s*.25), outline=col, width=w); d.arc((cx+s*.2, cy-s*.2, cx+s, cy+s*.45), 270, 90, fill=col, width=w)
    elif kind == 'ring': d.ellipse((cx-s, cy-s, cx+s, cy+s), outline=col, width=w); d.ellipse((cx-s*.6, cy-s*.6, cx+s*.6, cy+s*.6), outline=col, width=w)
def build():
    rng = np.random.default_rng(5); random.seed(5); tiles = {}
    icons = ['moon', 'bowl', 'star', 'fish', 'cup', 'ring']
    for i, (txt, f, bg, ink, bd, small) in enumerate(V):
        f = pick([f, 'sans'], txt); n = len(txt); W = 300; cell = 262; top = 230 if n < 4 else 60
        Hh = top+n*cell+(110 if small else 40); im = Image.new('RGB', (W, Hh), bg); d = ImageDraw.Draw(im)
        d.rounded_rectangle((12, 12, W-13, Hh-13), 26, outline=bd, width=9)
        if n < 4: icon(d, icons[i % 6], W/2, top/2+22, 68, ink)
        ft = font(f, 226 if f not in ('kai', 'serif') else 236)
        for k, c in enumerate(txt): glyph(d, c, ft, W/2, top+(k+.5)*cell, ink)
        if small:
            s = 74
            while True:
                fs = font('sans', s); 
                if d.textlength(small, font=fs) < W-60 or s < 24: break
                s -= 3
            glyph(d, small, fs, W/2, Hh-66, bd)
        tiles[f'v{i}'] = shade(im, 2, rng)
    for i, (txt, f, bg, ink, bd) in enumerate(HZ):
        f = pick([f, 'sans'], txt); n = len(txt); Hh = 280; W = n*236+70; im = Image.new('RGB', (W, Hh), bg); d = ImageDraw.Draw(im)
        d.rounded_rectangle((12, 12, W-13, Hh-13), 26, outline=bd, width=9); ft = font(f, 200)
        for k, c in enumerate(txt): glyph(d, c, ft, 35+(k+.5)*236, Hh/2, ink)
        tiles[f'h{i}'] = shade(im, 2, rng)
    # LED boards: abstract animated-looking graphics
    def led(fn, W=768, Hh=432):
        y, x = np.mgrid[0:Hh, 0:W].astype(np.float32); a = np.clip(fn(x/W, y/Hh), 0, 1); 
        gx, gy = np.abs((x % 6)-2.5)/2.5, np.abs((y % 6)-2.5)/2.5; g = np.clip(1.25-np.maximum(gx, gy)*.75, .25, 1)
        return Image.fromarray((a*g[..., None]*255).astype(np.uint8))
    def sunset(x, y):
        c = np.stack([.95-.2*y, .15+.35*y, .55-.35*y], -1); r = np.hypot((x-.5)*1.78, y-.52); s = (r < .30)&((np.sin(y*70) > -.2)|(y < .5)); c[s] = [1, .86, .35]
        w = y > .74+.03*np.sin(x*18); c[w] = np.stack([.1+.2*np.sin(x*40+y*90)**2, .1+0*x, .45+.3*np.sin(x*30-y*60)**2], -1)[w]; return c
    def waves(x, y): 
        c = np.zeros(x.shape+(3,), np.float32)
        for k in range(9):
            yy = .12+k*.095+.05*np.sin(x*7+k*.9)+.02*np.sin(x*17-k); g = np.exp(-((y-yy)/.013)**2); c += g[..., None]*np.array([.1+.1*k, .95-.08*k, 1.0-.04*k])
        return c+np.stack([.03+.05*y, .02+0*y, .12+.1*y], -1)
    def eye(x, y):
        xx, yy = (x-.5)*1.78, y-.5; r = np.hypot(xx, yy*1.0); c = np.zeros(x.shape+(3,), np.float32); lid = np.abs(yy) < .34*np.cos(np.clip(xx/.86, -1, 1)*np.pi/2)
        an = np.arctan2(yy, xx); iris = (r < .30)*(.45+.55*np.sin(an*34+r*40)**2); c[..., 0] = .05+iris*.1; c[..., 1] = .05+iris*.75; c[..., 2] = .18+iris*1.0
        c[r < .12] = 0; c[np.hypot(xx+.09, yy+.1) < .045] = 1; c[~lid] = [.35, .02, .22]; c[(np.abs(np.abs(yy)-.34*np.cos(np.clip(xx/.86, -1, 1)*np.pi/2)) < .012)] = [1, .35, .75]; return c
    for i, fn in enumerate((sunset, waves, eye)): tiles[f'led{i}'] = led(fn)
    im = Image.new('RGB', (900, 300), '#050008'); d = ImageDraw.Draw(im); ft = font('dela', 230)
    for k, c in enumerate('雨停了'): glyph(d, c, ft, 150+k*300, 150, ('#46e2ff', '#ff4fb8', '#ffd23f')[k])
    tiles['led3'] = im
    # the two hero signs of the flip shot, asked for by name; own random stream so every other tile stays as it was
    rx = np.random.default_rng(77); S = 1.5; q = lambda v: int(round(v*S))
    for key, txt, f, bg, ink, bd, small, ic in (('x0', '偉雄戲院', 'marub', '#160428', '#ff86dd', '#59e6ff', 'CINEMA', 'star'), ('x1', '兄弟幫茶室', 'kai', '#0b5638', '#fbf3d2', '#ecc85a', 'TEA', 'cup')):
        assert has(f, txt); n = len(txt); W = q(300); cell = q(250); top = q(118); Hh = top+n*cell+q(104); im = Image.new('RGB', (W, Hh), bg); d = ImageDraw.Draw(im)
        d.rounded_rectangle((q(11), q(11), W-q(11), Hh-q(11)), q(26), outline=bd, width=q(8))
        if key == 'x0':                    # marquee bulbs between two lines
            d.rounded_rectangle((q(35), q(35), W-q(35), Hh-q(35)), q(14), outline=bd, width=q(3)); m = q(24)
            for u in np.linspace(m+q(18), W-m-q(18), 9): [d.ellipse((u-q(5), v-q(5), u+q(5), v+q(5)), fill='#fff0c0') for v in (m, Hh-m)]
            for v in np.linspace(m+q(18), Hh-m-q(18), int((Hh-2*m)/q(32))): [d.ellipse((u-q(5), v-q(5), u+q(5), v+q(5)), fill='#fff0c0') for u in (m, W-m)]
        else: d.rounded_rectangle((q(26), q(26), W-q(26), Hh-q(26)), q(16), outline=bd, width=q(3))
        icon(d, ic, W/2, q(82), q(36), bd if key == 'x1' else '#ffd86a'); ft = font(f, q(212 if key == 'x0' else 222))
        for k, c in enumerate(txt): glyph(d, c, ft, W/2, top+(k+.5)*cell, ink)
        fs = font('sans', q(46 if key == 'x0' else 58)); glyph(d, small, fs, W/2, Hh-q(70), bd); tiles[key] = shade(im, 2, rx)
    # shelf-pack
    AW = 4096; x = y = row = 0; pos = {}; 
    for k, im in sorted(tiles.items(), key=lambda q: -q[1].height):
        if x+im.width+8 > AW: x = 0; y += row+8; row = 0
        pos[k] = (x+4, y+4, im.width, im.height); x += im.width+8; row = max(row, im.height+8)
    AH = ((y+row)//256+1)*256; A = Image.new('RGB', (AW, AH))
    for k, (px, py, w, h) in pos.items():
        A.paste(tiles[k].resize((w+8, h+8)), (px-4, py-4)); A.paste(tiles[k], (px, py))
    A.save(R+'/tex3/signs.png'); json.dump({k: dict(uv=(p[0]/AW, 1-(p[1]+p[3])/AH, (p[0]+p[2])/AW, 1-p[1]/AH), ar=p[2]/p[3]) for k, p in pos.items()}, open(R+'/tex3/signs.json', 'w'))
    print('atlas', A.size); A.resize((AW//3, AH//3), Image.LANCZOS).save(R+'/out3/signs_prev.jpg', quality=88)
if __name__ == '__main__': build()
