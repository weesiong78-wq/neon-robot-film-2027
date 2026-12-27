"""both robots side by side"""
import sys, os, math, time
sys.path.insert(0, os.path.dirname(__file__))
from bl import *; import robot_bl, rig
from mathutils import Matrix, Vector
W, H, SPP, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; az = [float(a) for a in sys.argv[5].split(',')]; txt = sys.argv[6] if len(sys.argv) > 6 else ''
reset(); sc = cycles(W, H, SPP)
for tag, y, yaw in (('O', .32, -.25), ('B', -.32, .25)):
    O, M = robot_bl.assemble(tag=tag); P = rig.rest(0, y, 0); P['rot'] = (yaw, .02, 0); P['foot'] = {k: (rig.Rz(yaw)[:3, :3]@(np.array(v[0])-[0, y, 0])+[0, y, 0], rig.Rz(yaw)[:3, :3]@v[1]) for k, v in P['foot'].items()}; X = rig.solve(P)
    for n, m in X.items():
        if n in O: O[n].matrix_world = Matrix(m)
    if tag == 'B': O['ant_base2'].matrix_world = Matrix(X['_head']@np.diag([1, -1, 1, 1.]))
    for (root, tilt, L_), (seg, tip) in zip(robot_bl.ANT[tag], O['_ant']):
        a = X['_head']@rig.T(root)@rig.Rx(-tilt)
        for g in seg: g.matrix_world = Matrix(a); a = a@rig.T([0, 0, L_/9])@rig.Ry(-.035)
        tip.matrix_world = Matrix(a)
    if txt: robot_bl.score_image(tag, txt.split(',')[0 if tag == 'O' else 1]); M['visor'].node_tree.nodes['text'].outputs[0].default_value = 1.0
g = G('floor'); p = g.geo('Position'); n = g.noise(p, 1.1, 4, .55); pud = g.smooth(n, .47, .52)
obj('fl', np_mesh('fl', [(-15, -15, 0), (15, -15, 0), (15, 15, 0), (-15, 15, 0)], [(0, 1, 2, 3)]), mat=g.surf(g.bsdf(Base_Color=(.02, .02, .023), Roughness=g.mixf(pud, .28, .02), Normal=g.bump(g.mul(g.noise(p, 60, 4, .6), g.sub(1, pud)), .01, .5))))
area('mag', (-1.5, 3.6, 2.6), (0, 0, .5), 2.2, (1, .06, .42), 420, 1.6); area('cyn', (-0.8, -3.6, 2.2), (0, 0, .5), 2.2, (.05, .62, 1), 380, 1.6); area('amb', (3.8, 0.4, 3.2), (0, 0, .5), 2.0, (1, .80, .60), 190)
wd = G('w', True); wd.surf(wd.n('Background', Color=(.012, .016, .035, 1), Strength=1.0)); sc.world = wd.mat
cam = bpy.data.cameras.new('c'); co = obj('c', cam); sc.camera = co; cam.lens = 50; dist = 3.2
for a in az:
    r = math.radians(a); tg = Vector((0, 0, .48)); co.location = tg+Vector((math.cos(r)*dist, math.sin(r)*dist, dist*0.10)); co.rotation_euler = (tg-co.location).to_track_quat('-Z', 'Y').to_euler()
    sc.render.filepath = f'{out}_{int(a)}.png'; t = time.time(); bpy.ops.render.render(write_still=True); print('az', a, round(time.time()-t, 1))
