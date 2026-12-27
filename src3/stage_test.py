"""static looks at the set: stage_test.py W H SPP out view view ..."""
import sys, os, time; sys.path.insert(0, os.path.dirname(__file__)); a = sys.argv[1:]; sys.argv = ['x']
from scene import *; import extra
VIEW = dict(  # camera, target, lens, roll, robots [(tag, x, y, z, yaw)], moon, led time
 opus=((-4.4, -2.9, .42), (-4.05, 1.0, 1.02), 25, 0, [('O', -4.2, .45, 0, 0), ('B', -5.0, -.45, 0, 0)], 0),
 start=((-5.4, -.2, .36), (-9, -.3, .98), 27, 0, [('O', -8.6, .45, 0, 0), ('B', -8.6, -.45, 0, 0)], 0),
 goal=((-10.6, .1, 1.25), (5, 0, 1.6), 48, 0, [('O', -8.6, .45, 0, 0), ('B', -8.6, -.45, 0, 0)], 0),
 led=((31.0, -1.0, .5), (36, 0, 1.0), 32, 0, [('O', 35.2, .42, -.32, -1.57), ('B', 35.2, -.42, -.32, 1.57)], 0),
 zip=((29.6, -3.2, .9), (32.6, .4, .7), 24, 0, [('O', 32.2, .0, .8, 0), ('B', 31.0, .0, .85, 0)], 0),
 down=((34.0, .1, 2.6), (34.1, 0, -1), 24, 0, [('O', 34.9, .1, -.32, 3.1)], 0),
 moon=((26.4, 0, 9.35), (36.4, 0, 9.95), 50, 0, [('O', 36.45, .36, 8.60-.12, 0), ('B', 36.45, -.36, 8.60-.12, 0)], 1),
 back=((39.4, .1, 8.95), (36.4, 0, 9.05), 40, 0, [('O', 36.45, .36, 8.60-.12, 0), ('B', 36.45, -.36, 8.60-.12, 0)], 1))
W, H, SPP, out = int(a[0]), int(a[1]), int(a[2]), a[3]; os.makedirs(out, exist_ok=True); t0 = time.time(); reset(); sc = cycles(W, H, SPP, bounces=(6, 2, 3, 4, 0, 8)); E = materials(); C = build_set(E); world(); L = lights(C); sc.cycles.use_light_tree = False; print('set', round(time.time()-t0, 1), flush=True)
RB = {t: (coll('R_'+t), ) for t in 'OB'}; OB = {t: robot_bl.assemble(RB[t][0], t) for t in 'OB'}; RG = {t: light_rig(RB[t][0]) for t in 'OB'}; print('robots', round(time.time()-t0, 1), flush=True)
cam = bpy.data.cameras.new('c'); co = obj('c', cam); sc.camera = co; cam.sensor_width = 36; cam.clip_start = .02; cam.clip_end = 40000; cam.dof.use_dof = True; cam.dof.aperture_fstop = 1.8
sc.view_layers[0].use_pass_mist = True; ms_ = sc.world.mist_settings; ms_.start, ms_.depth, ms_.falloff = 0, 300, 'LINEAR'; im = sc.render.image_settings; im.media_type = 'MULTI_LAYER_IMAGE'; im.file_format = 'OPEN_EXR_MULTILAYER'; im.color_depth = '16'; im.exr_codec = 'ZIP'
for v in a[4:]:
    pos, tgt, fl, ro, rb, mn = VIEW[v]; pos, tgt = np.array(pos, float), np.array(tgt, float); co.matrix_world = Matrix(A_cam(pos, tgt, ro)) if 'A_cam' in globals() else Matrix(rig.T(pos)@np.block([[np.stack([rig.unit(np.cross(tgt-pos, [0, 0, 1.])), np.cross(rig.unit(np.cross(tgt-pos, [0, 0, 1.])), rig.unit(tgt-pos)), -rig.unit(tgt-pos)], 1), np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]])); cam.lens = fl
    for t in 'OB':
        q = next((r for r in rb if r[0] == t), None); RB[t][0].hide_render = q is None
        if q is None: continue
        O, M = OB[t]; P = rig.rest(0, 0, 0); X = rig.solve(P); S = rig.T(q[1:4])@rig.Rz(q[4])
        for n, m in X.items():
            if n in O: O[n].matrix_world = Matrix(S@m)
        if t == 'B': O['ant_base2'].matrix_world = Matrix(S@X['_head']@np.diag([1, -1, 1, 1.]))
        for (root, tilt, L_), (seg, tip) in zip(robot_bl.ANT[t], O['_ant']):
            m = S@X['_head']@rig.T(root)@rig.Rx(-tilt)
            for g in seg: g.matrix_world = Matrix(m); m = m@rig.T([0, 0, L_/9])
            tip.matrix_world = Matrix(m)
        for n, m in rig_place(RG[t], np.array(q[1:4])+[0, 0, .6], pos).items(): RG[t][n].matrix_world = m
    for (f, tb, l, pw) in CTRL['opus']: l.data.energy = pw if v != 'start' else 0; f.outputs[0].default_value = tb.outputs[0].default_value = 0.0 if v == 'start' else 1.0
    cam.dof.focus_distance = float(np.linalg.norm(np.array(rb[0][1:4])+[0, 0, .7]-pos))-.12; extra.set_led(CTRL['led'], 3.0); mo, ml = CTRL['moon']; mo.hide_render = not mn; ml.energy = 1.6 if mn else 0
    if mn: 
        for t in 'OB':
            for n in RG[t]: RG[t][n].data.energy *= .15
    sc.render.filepath = f'{out}/{v}.exr'; t1 = time.time(); bpy.ops.render.render(write_still=True); print(v, round(time.time()-t1, 1), flush=True); np.save(f'{out}/{v}.npy', np.array([*pos, *tgt, fl, ro]))
