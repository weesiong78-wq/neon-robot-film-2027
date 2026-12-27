"""Where things are. Shared by choreography, simulation and set; needs only numpy."""
import numpy as np, os
from fontTools.ttLib import TTFont
R_ = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
ZA, ZB, ZC, ZS = 0.0, -1.0, -0.72, -26.0
YP, YM = 4.8, -5.2
# ---- the OPUS 5.6 roof sign on roof A; glyph centres run left to right as seen from the running side
OPUS = dict(y=3.75, z0=.98, cap=1.42, font='ZenMaruGothic-Black.ttf', text='OPUS 5.6', x0=-7.95, x1=-.35)
def _glyphs():
    f = TTFont(f"{R_}/fonts/{OPUS['font']}"); cm, hm, up = f.getBestCmap(), f['hmtx'], f['head'].unitsPerEm; gs = f.getGlyphSet(); from fontTools.pens.boundsPen import BoundsPen
    bp = BoundsPen(gs); gs[cm[ord('P')]].draw(bp); size = OPUS['cap']/((bp.bounds[3]-bp.bounds[1])/up); x = 0; out = []
    for c in OPUS['text']:
        w = hm[cm[ord(c)]][0]/up
        if c == ' ': x += w*.55; continue
        b = BoundsPen(gs); gs[cm[ord(c)]].draw(b); b = b.bounds; out.append([c, x+(b[0]+b[2])/2/up, (b[2]-b[0])/up, x]); x += w*(1.0 if c != '.' else .92)
    lo = out[0][1]-out[0][2]/2; hi = out[-1][1]+out[-1][2]/2; k = (OPUS['x1']-OPUS['x0'])/((hi-lo)*size)      # letter spacing opened up to fill the board
    return size, [dict(c=c, x=OPUS['x0']+((m-lo)*size)*k, w=w*size) for c, m, w, _ in out]
OPUS['size'], GLYPH = _glyphs()
# ---- LED wall, its top beam and the service walkway in front of it
LED = dict(x=36.40, y=0.0, z=4.22, w=15.0, h=8.4375); LED['bot'], LED['top'] = LED['z']-LED['h']/2, LED['z']+LED['h']/2
BEAM = dict(x0=36.20, x1=36.72, z=LED['top']+.16)                     # they sit on this
CAT = dict(x0=34.25, x1=36.10, z=-.32, y0=-7.4, y1=7.4)
# ---- rope of lamps used as a zip line, pipe rack for the knee slide
ZIP0, ZIP1 = np.array([26.75, 0.0, 2.20]), np.array([36.15, 0.0, 1.62])
RACK = dict(x=22.05, z=ZC+.80, y=2.7)
# ---- the real moon: direction seen from the top of the wall
MOON = dict(dist=900.0, el=np.radians(5.4), r=np.radians(5.3), az=0.0, z0=9.2, x0=30.0)
MOON['pos'] = np.array([MOON['x0']+MOON['dist']*np.cos(MOON['el']), 0.0, MOON['z0']+MOON['dist']*np.sin(MOON['el'])]); MOON['R'] = MOON['dist']*np.tan(MOON['r'])
SHORE = 74.0                                                           # the harbour begins here
if __name__ == '__main__': print(OPUS['size'], [(g['c'], round(g['x'], 2), round(g['w'], 2)) for g in GLYPH]); print(LED, BEAM, MOON['pos'], MOON['R'])
