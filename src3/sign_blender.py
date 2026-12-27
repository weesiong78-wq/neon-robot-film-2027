"""The BLENDER blade sign on the far side of the street beside the big screen: stacked neon letters in the manner of the OPUS 5.6 sign,
orange on a deep blue light box, with the cube every new Blender file starts with on top."""
import numpy as np
from city import *; from city import _round
from extra import text_mesh
import geo as Q
from mathutils import Matrix
X, Y, Z, W, H = 34.88, 11.95, 3.02, 1.62, 6.70                          # centre and size of the board; it is read from the -y side
WORD, CAP, STEP, TOP = 'BLENDER', .665, .782, .965                      # letter height, distance from letter to letter, from the top edge to the first letter
def _face(name, col, k, rough=.22):
    g = G(name); fall = g.smooth(g.noise(g.geo('Position'), 1.3, 2, .5), .3, .7, .82, 1.08); m = g.surf(g.bsdf(Base_Color=tuple(.25*c for c in col), Roughness=rough, Coat_Weight=.6, Coat_Roughness=.06, Emission_Color=col, Emission_Strength=g.mul(k, fall))); m.cycles.emission_sampling = 'NONE'; return m
def build(M, C):
    y = Y-.14; b = MB(); font = 'ZenMaruGothic-Black.ttf'; size = Q.OPUS['size']*CAP/Q.OPUS['cap']
    face, tube, board = _face('blender_face', (1.0, .185, .006), 2.7), _face('blender_tube', (1.0, .345, .050), 5.2, .10), _face('blender_board', (.008, .050, .27), .95, .16)
    b.cbox((X-W/2-.06, Y-.13, Z-H/2-.06), (X+W/2+.06, Y+.13, Z+H/2+.06), 'metal_d', .02)
    q = MB(); q.quad((X-W/2, y+.004, Z-H/2), (X+W/2, y+.004, Z-H/2), (X+W/2, y+.004, Z+H/2), (X-W/2, y+.004, Z+H/2), 'n_white'); o = q.bake('blender_board', M, C); o.data.materials.clear(); o.data.materials.append(board)
    for k, c in enumerate(WORD):
        zb = Z+H/2-TOP-CAP-k*STEP; bas = basis((0, y, zb), [1., 0, 0], [0, 0, 1.], [0, -1., 0])
        L = [text_mesh(f'blender_f{k}', c, font, size, face, bas@Tm((0, 0, .055)), C, extrude=.045, align='LEFT'), text_mesh(f'blender_b{k}', c, font, size, M['metal_d'], bas@Tm((0, 0, .012)), C, extrude=.03, bevel=.018, align='LEFT'), text_mesh(f'blender_t{k}', c, font, size, tube, bas@Tm((0, 0, .118)), C, extrude=0, bevel=.017, fill=False, offset=-.024, align='LEFT')]
        v = np.array([p.co[:] for p in L[0].data.vertices]); s = 1.34; m = (v[:, 0].min()+v[:, 0].max())/2
        for a in L: a.matrix_world = Matrix(Tm((X-m*s, 0, 0))@np.array(a.matrix_world)@np.diag([s, 1, 1, 1.]))
        air((X, y-.3, zb+CAP/2), (1.0, .24, .03), .62, .5)
    F = lambda d: (lambda u, v: (u, y+d, v)); a, d = W/2+.02, H/2+.02
    b.tube(_round([(X-a, Z-d), (X+a, Z-d), (X+a, Z+d), (X-a, Z+d)], .20, F(-.045), 8), .024, 'n_cyan', 8, closed=True, glow=8); a -= .095; d -= .095; b.tube(_round([(X-a, Z-d), (X+a, Z-d), (X+a, Z+d), (X-a, Z+d)], .14, F(-.03), 8), .012, 'n_violet', 8, closed=True, glow=8)
    # the cube, drawn with three glass tubes
    cz, r = Z+H/2-.530, .335; P = [(X+r*np.sin(i*np.pi/3), cz+r*np.cos(i*np.pi/3)) for i in range(6)]
    b.tube(_round([P[i] for i in range(6)], .05, F(-.06), 5), .018, 'n_white', 8, closed=True, glow=8)
    for i in (1, 3, 5): b.tube([F(-.06)(X, cz), F(-.06)(*(np.array(P[i])*.93+np.array((X, cz))*.07))], .018, 'n_white', 8, glow=8)
    for zz in (-.40, 0, .40): b.box((X+W/2, Y-.04, Z+zz*H-.04), (37.05, Y+.04, Z+zz*H+.04), 'metal_d')
    b.bake('blender_frame', M, C); air((X, y-.1, Z+H/2), (.05, .70, 1.0), 1.0, 1.2); air((X, y-.1, Z-H/2), (.05, .70, 1.0), 1.0, 1.2)
