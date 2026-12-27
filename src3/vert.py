"""The 9:16 version of the film (1080x1920 for stories and TikTok): same story, same moves, same music, but every shot is framed anew.
A shot either looks through its own upright window on the wide camera's picture plane - (W, cx, cy) in widths of the wide picture, so
lens, blur, light and haze stay what they were - or it gets a camera of its own (CAM; its lens is measured against the narrow side)."""
import numpy as np, json, os
import film as F
from anim import Tr
HERE = os.path.dirname(os.path.abspath(__file__)); done = False
def window(keys):
    q = Tr([(k[0], k[1:4]) for k in keys]) if len(keys) > 1 else None; return (lambda t: tuple(map(float, q(t)))) if q else (lambda t, k=tuple(map(float, keys[0][1:4])): k)
def apply():
    """switch the shot list to the upright version; called by the renderer and the grading when a picture is taller than wide"""
    global done
    if done: return
    done = True; K = json.load(open(HERE+'/vert_keys.json'))
    import vert_shots as V; V.late()
    for id, S in F.SHOTS.items():
        if id in V.CAM: S.cam_ = V.CAM[id]
        S.k.update(V.OVER.get(id, {})); w = V.WIN.get(id) or K.get(id)
        if w: S.k['win'] = window(w)
        if id in V.FOCUS: S.focus = V.FOCUS[id]
