"""Upright framing, shot by shot (see vert.py). WIN: hand-set windows [(t, W, cx, cy), ...] that win over vert_keys.json;
CAM: cameras of their own; FOCUS: focus distance for those; OVER: other settings of a shot; TITLE, SIG: where the lettering of the end goes."""
import numpy as np, film as F, geo as Q, fireworks as FW
from anim import Tr
from film import cam, ss
from act import cam_matrix
import title_v
WIN, CAM, FOCUS, OVER = {}, {}, {}, {}
# ---- close-ups: centred between the eyes
WIN['sh020'] = [(0, .56, -.108, -.055), (.625, .55, -.118, -.040)]
WIN['sh030'] = [(0, .56, .112, -.055), (.625, .55, .135, -.040)]
WIN['sh175'] = [(0, .54, -.130, .055), (1.0, .53, -.148, .065)]
# ---- the big sign stays whole until it has come on, then closer to the two
WIN['sh010'] = [(0, .62, -.062, .035), (1.25, .60, -.060, .010), (2.1, .48, .025, -.050), (2.75, .46, .040, -.065)]
WIN['sh140'] = [(0, .47, -.070, .015), (.75, .45, -.065, .010)]
WIN['sh190'] = [(0, .82, .010, -.02), (.7, .74, .005, -.01), (1.45, .52, .0, .01), (3.5, .50, .02, .06)]
WIN['sh215'] = [(0, .60, .020, -.030), (.4, .60, -.004, -.030), (2.0, .62, .010, -.015)]
WIN['sh220'] = [(0, .42, 0, .022)]
# ---- the slip on the ledge: orange turns round, and we look where he looks
CAM['sh155'] = cam([(0, (36.08, -1.86, .20)), (.34, (36.02, -1.84, .18)), (.66, (35.56, -1.44, .10)), (1.5, (35.40, -1.30, .06))], [(0, (35.74, .15, .20)), (.34, (35.86, .12, .20)), (.66, (34.04, -.22, -.26)), (1.5, (34.03, -.24, -.27))], [(0, 47), (.34, 50), (.66, 56), (1.5, 62)], [(0, 2), (.34, 1), (.66, -4), (1.5, -2)], 'p')
WIN['sh155'] = [(0, 1.0, 0, 0)]
FOCUS['sh155'] = lambda t: float(np.interp(t, [0, .34, .66, 1.5], [2.02, 1.97, 1.98, 1.76]))
OVER['sh155'] = dict(fstop=3.8)
# ---- fireworks: same bursts at the same beats, placed for a tall sky. x, y: centre on the wide picture plane, r: size there, d: distance
def _relay(id, show, P, seed):
    S = F.SHOTS[id]; out = []
    for q, (x, y, r, d) in zip(show.raw, P):
        pos, tgt, fl, ro = S.cam_(float(np.clip(q['t']+.3, 0, S.dur))); m = cam_matrix(np.asarray(pos, float), np.asarray(tgt, float), ro*np.pi/180); k = 36/fl; out.append(dict(q, p=np.asarray(pos)+m[:3, :3]@np.array([x*k, y*k, -1.0])*d, R=r*k*d))
    return out
P215 = [(.02, .19, .150, 314), (-.17, .29, .100, 334), (.20, .30, .100, 323), (-.21, .12, .060, 342), (.27, .14, .070, 341), (.10, .39, .120, 313), (-.11, .43, .080, 314), (.25, .26, .080, 332), (-.17, .24, .140, 334), (.19, .32, .140, 333), (.02, .14, .100, 314), (-.06, .35, .090, 304), (.08, .24, .110, 314), (-.21, .41, .090, 333), (.02, .45, .100, 314)]
P220 = [(-.125, .165, .100, 540), (.125, .185, .105, 540), (-.165, .020, .055, 444), (.165, .030, .055, 444), (-.150, .352, .055, 520), (.145, .350, .050, 520), (-.168, .070, .075, 445), (.168, .080, .075, 445), (-.158, -.010, .045, 435), (.160, -.005, .045, 435), (.020, .368, .055, 540), (-.085, .372, .050, 540), (-.185, .330, .045, 520), (.185, .330, .045, 520), (-.170, .062, .040, 455), (.170, .070, .040, 455)]
MORE = [dict(t=2.0, kind='willow', c=('gold', 'gold'), b=1.6, at=(.172, .055, .070, 445)), dict(t=2.5, kind='willow', c=('gold', 'amber'), b=1.6, at=(-.030, .368, .080, 540)), dict(t=2.5, kind='mum', c=('red', 'gold'), b=1.4, at=(-.172, .060, .070, 445)),
        dict(t=3.0, kind='peony', c=('cyan', 'white'), b=1.5, at=(.150, .355, .060, 520)), dict(t=3.25, kind='mum', c=('gold', 'pink'), b=1.5, at=(-.150, .352, .070, 520)), dict(t=3.5, kind='willow', c=('gold', 'gold'), b=1.7, at=(.050, .380, .090, 540)), dict(t=3.5, kind='mum', c=('gold', 'red'), b=1.6, at=(-.170, .052, .080, 445)), dict(t=3.62, kind='mum', c=('gold', 'violet'), b=1.6, at=(.172, .058, .080, 445))]      # the tall sky has room for a richer last chord, on the same beats
def _place(id, L):
    """more bursts, given by their place in the picture"""
    S = F.SHOTS[id]; out = []
    for q in L: q = dict(q); x, y, r, d = q.pop('at'); pos, tgt, fl, ro = S.cam_(float(np.clip(q['t']+.3, 0, S.dur))); m = cam_matrix(np.asarray(pos, float), np.asarray(tgt, float), ro*np.pi/180); k = 36/fl; out.append(dict(q, p=np.asarray(pos)+m[:3, :3]@np.array([x*k, y*k, -1.0])*d, R=r*k*d))
    return out
def late():
    """needs the finished shot list"""
    OVER['sh215'] = dict(fire=FW.Show(_relay('sh215', F.FW215, P215, 5), 5)); _p = _relay('sh220', F.FW220, P220, 11); _p += _place('sh220', MORE)
    src = [tuple(q['p']) for q in _p[:2]]+[tuple(np.asarray(q['p'])*[1, .8, 1.05]) for q in _p[:2]]
    OVER['sh220'] = dict(fire=FW.Show(_p, 11), words=FW.Lettering(Q.R_+'/title/V1.png', TITLE_C, TITLE_W, -.15, src, n=3600, order=title_v.order), title=lambda t: (TITLE_C, TITLE_W, *F._title(t)[2:]))
    OVER['sh217'] = dict(paper=FW.Confetti((35.2, 38.4, -1.6, 1.6, 8.4, 11.4), 390, -2.0, 6))
# ---- lettering of the last picture
TITLE_C, TITLE_W = (31.2+480, 0.0, 8.74+480*np.tan(np.radians(16.4))), 178.0
SIG = ((36.12, 0.0, 8.392), 1.50)
SIGN_Z = 2.47                                                          # the BLENDER sign hangs half a metre lower here, so that the lamp rope passes above its letters
