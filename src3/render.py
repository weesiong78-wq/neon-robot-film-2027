"""Shot renderer. usage: render.py W H SPP outdir shot[:f0-f1[:step]] ... [--gpu] [--fast] [--exr=ZIP]
One EXR per frame, named by film frame (f0001 .. f1440); frames that exist are skipped, so it can be stopped and restarted."""
import sys, os, time, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scene import *
import mathutils, scene as SC, film as F, fx, act, extra, geo as Q
CA = Q.R_+'/cache3/'
def m_scarf(tag):
    c0, c1, sh = robot_bl.PAL[tag]['scarf']; g = G('scarf.'+tag); uv = g.xyz(g.tc('UV')); u, v = uv[0], uv[1]; st = g.mul(g.smooth(v, .800, .806), g.smooth(v, .846, .852, 1, 0)); st = g.add(st, g.mul(g.smooth(v, .886, .892), g.smooth(v, .932, .938, 1, 0)))
    c = g.mix(st, c0, c1); n = g.noise(g.tc('Object'), 60, 3, .6); c = g.mix(g.smooth(n, .35, .7), c, g.mix(1.0, c, (.62, .55, .55), 'MULTIPLY')); wa, wb = g.m('SINE', g.mul(u, 2*math.pi*26)), g.m('SINE', g.mul(v, 2*math.pi*150)); h = g.add(g.mul(wa, .5), g.mul(wb, .5))
    b = g.bsdf(Base_Color=c, Roughness=.72, Sheen_Weight=.55, Sheen_Roughness=.35, Sheen_Tint=sh, Normal=g.bump(h, .0008, .6)); t = g.n('BsdfTranslucent', Color=c); return g.surf(g.mixs(.22, b, t))
def m_water(name, white):
    """clear drops, a little milky so that lamps catch them, and here and there a sharp glint"""
    g = G(name); deep = g.m('GREATER_THAN', g.n('LightPath', out='Transmission Depth'), 3.5); p = g.tc('Object'); milk = g.adds(g.n('BsdfTranslucent', Color=(.80, .86, .92)), g.n('BsdfDiffuse', Color=(.50, .55, .60)))
    n = g.smooth(g.noise(p, 34, 1, .5), .60, .70); c = g.mix(g.smooth(g.noise(p, 7, 1, .5), .42, .58), (1.0, .80, .62), (.50, .86, 1.0)); f = g.n('LayerWeight', out='Facing', Blend=.35); e = g.emit(c, g.mul(g.mul(n, g.add(.25, f)), 2.2 if name == 'water' else 1.0))
    m = g.surf(g.mixs(deep, g.adds(g.mixs(white, g.n('BsdfGlass', Color=(1, 1, 1), Roughness=0.0, IOR=1.33), milk), e), g.transp())); m.cycles.emission_sampling = 'NONE'; return m
def m_glowfade(name, cols, k):
    """additive light: colour by attribute 'ci', brightness by attribute 'heat'"""
    g = G(name); h = g.attr('heat'); c = g.mix(g.attr('ci'), cols[0], cols[1]); hot = g.mix(g.smooth(h, .55, 1.0), c, (1.0, .93, .80)); m = g.surf(g.adds(g.emit(hot, g.mul(g.m('POWER', h, 1.6), k)), g.transp())); m.cycles.emission_sampling = 'NONE'; return m
def m_add(name, k=1.0):
    """pure added light, colour per vertex: fireworks and the greeting"""
    g = G(name); m = g.surf(g.adds(g.emit(g.attr('col', 'Color'), k), g.transp())); m.cycles.emission_sampling = 'NONE'; return m
def m_paper():
    g = G('paper'); c = g.attr('col', 'Color'); return g.surf(g.mixs(.35, g.bsdf(Base_Color=c, Roughness=.38, Coat_Weight=.5, Emission_Color=c, Emission_Strength=.05), g.n('BsdfTranslucent', Color=c)))
PAPER = np.array([(1.0, .55, .08), (1.0, .10, .08), (.95, .92, .85), (.08, .55, 1.0), (1.0, .16, .45)], np.float32)
def m_flame(tag):
    c0, c1 = robot_bl.PAL[tag]['flame']; g = G('flame.'+tag); uv = g.xyz(g.tc('UV')); w = g.value('t', 0.0); p = g.tc('Object'); n = g.noise(g.vec(g.mul(g.xyz(p)[0], 1), g.mul(g.xyz(p)[1], 1), g.add(g.mul(g.xyz(p)[2], .35), w)), 34, 2, .6)
    f = g.n('LayerWeight', out='Facing', Blend=.5); edge = g.smooth(f, .05, .95, 1.0, 0.0); l = uv[1]; a = g.mul(g.mul(g.smooth(l, .15, 1.0, 1.0, 0.0), edge), g.add(.55, g.mul(n, .9))); core = g.smooth(l, .0, .45, 1.0, 0.0); c = g.mix(core, c0, c1); m = g.surf(g.adds(g.emit(c, g.mul(g.mul(a, g.add(5.0, g.mul(core, 22.0))), g.value('jet', 0.0))), g.transp())); m.cycles.emission_sampling = 'NONE'; return m
def neck_wrap(mat, C, tag):
    """soft folded loop around the collar, rigid with the torso"""
    nu, nv = 120, 18; b = []; rng = np.random.default_rng(2 if tag == 'O' else 9); ph = rng.uniform(0, 6.28, 6)
    for turn, (z0, r0, th, hh) in enumerate(((.300, .086, .019, .024), (.324, .081, .018, .022))):
        u = np.linspace(0, 2*np.pi, nu, endpoint=False)[:, None]; v = np.linspace(0, 2*np.pi, nv, endpoint=False)[None]; w = .0045*np.sin(u*5+ph[turn])+.003*np.sin(u*9+ph[turn+2]); rr = r0+.008*np.cos(u*2+.4+turn)+th*np.cos(v)*(1+.16*np.sin(u*7+ph[turn+1])); zz = z0+w+hh*np.sin(v)*(1+.12*np.sin(u*6+ph[turn+3]))+.010*np.cos(u+2.6)
        P = np.stack([rr*np.cos(u)*1.0-.004, rr*np.sin(u)*1.08, np.broadcast_to(zz, rr.shape)], -1).reshape(-1, 3); i = np.arange(nu)[:, None]*nv; j = ((np.arange(nu)+1) % nu)[:, None]*nv; k = np.arange(nv)[None]; k1 = (k+1) % nv; f = np.stack([i+k, j+k, j+k1, i+k1], -1).reshape(-1, 4); UV = np.stack([np.tile(np.arange(nv)/nv, nu), np.repeat(np.arange(nu)/nu*.7, nv)], 1); b.append(obj(f'{tag}.wrap{turn}', np_mesh(f'{tag}.wrap{turn}', P, f, uv=UV[f].reshape(-1, 2)), C, mat))
    a = np.linspace(0, 2*np.pi, 28, endpoint=False)[:, None]; t = np.linspace(0, np.pi, 14)[None]; r = 1+.10*np.sin(a*3+1)*np.sin(t); sy = 1 if tag == 'O' else -1; P = np.stack([-.101+.021*r*np.sin(t)*np.cos(a), sy*(.030+.027*r*np.sin(t)*np.sin(a)), .313+.026*np.cos(t)*np.ones_like(a)], -1).reshape(-1, 3); i = np.arange(28)[:, None]*14; j = ((np.arange(28)+1) % 28)[:, None]*14; k = np.arange(13)[None]; f = np.stack([i+k, i+k+1, j+k+1, j+k], -1).reshape(-1, 4); f = f if sy > 0 else f[:, ::-1]; b.append(obj(f'{tag}.knot', np_mesh(f'{tag}.knot', P, f, uv=np.full((f.size, 2), .3)), C, mat)); return b
def cached(name, path, mat, C, solid=0, sub=0):
    z = np.load(path+'.npz'); me = np_mesh(name, z['v'], z['f'], uv=z['uv'] if 'uv' in z.files else None); o = obj(name, me, C, mat); m = o.modifiers.new('mc', 'MESH_CACHE'); m.cache_format = 'PC2'; m.filepath = os.path.abspath(path+'.pc2'); m.frame_start = 0; m.interpolation = 'LINEAR'
    if sub: s = o.modifiers.new('ss', 'SUBSURF'); s.levels = s.render_levels = sub
    if solid: s = o.modifiers.new('so', 'SOLIDIFY'); s.thickness = solid; s.offset = 0
    return o
def hook_mesh(M, C, tag):
    """bent steel bar with a grooved wheel: hand at the origin, rope at z = HOOK"""
    b = MB(); H = F.HOOK; a = np.linspace(0, np.pi, 12); r = .034; b.tube(np.concatenate([[(0, 0, -.035)], [(0, 0, H*.5)], [(0, .012, H-.055)], np.stack([0*a, r*(1-np.cos(a))-r, H-.02+.052*np.sin(a)], 1)[2:-1], [(0, r, H-.045)]]), .0085, 'steel', 10); b.cyl((0, 0, -.045), (0, 0, .055), .0165, 'red_p' if tag == 'O' else 'blue_p', seg=14); b.cyl((0, -.012, H+.012), (0, .012, H+.012), .022, 'metal_g', seg=20); o = b.bake('hook.'+tag, M, C); return o
def gpu():
    pr = bpy.context.preferences.addons['cycles'].preferences; pr.compute_device_type = 'METAL'; pr.get_devices(); on = []
    for d in pr.devices: d.use = d.type == 'METAL'; on += [d.name] if d.use else []
    bpy.context.scene.cycles.device = 'GPU'; bpy.context.scene.cycles.denoising_use_gpu = True; print('devices', on, flush=True)
class Stage:
    def __init__(s, W, H, spp, blur=True, metal=False, codec='ZIP', fast=False):
        s.up = H > W
        if s.up: import vert, vert_shots; vert.apply(); (extra.SIGC, extra.SIGW), extra.TITLE = vert_shots.SIG, 'V1.png'; SC.sign_blender.Z = vert_shots.SIGN_Z
        reset(); s.sc = sc = cycles(W, H, spp, bounces=(3, 1, 2, 2, 0, 6) if fast else (4, 1, 3, 3, 0, 8)); s.E = materials(); s.C = build_set(s.E); world(); s.L = lights(s.C); s.ctrl = SC.CTRL; sc.cycles.use_light_tree = False; s.spp = spp; s.fast = fast
        if metal: gpu()
        s.RC, s.O, s.M, s.LR, s.wrap, s.ms, s.hook, s.jet = {}, {}, {}, {}, {}, {}, {}, {}
        for t in 'OB':
            C = s.RC[t] = coll('ROBOT_'+t); s.O[t], s.M[t] = robot_bl.assemble(C, t); s.LR[t] = light_rig(C); s.ms[t] = m_scarf(t); s.wrap[t] = neck_wrap(s.ms[t], C, t); s.hook[t] = hook_mesh(s.E, C, t); fm = m_flame(t); fl = []
            for sd in (1, -1):
                b = MB(); u = np.linspace(0, 1, 22); r = .024*(1-u)**.55*(1+1.6*u*(1-u))+.001; a = np.arange(20)*2*np.pi/20; v = np.stack([r[:, None]*np.cos(a), r[:, None]*np.sin(a), np.broadcast_to(-u[:, None], (22, 20))], -1).reshape(-1, 3); i = np.arange(21)[:, None]*20; k0 = np.arange(20)[None]; k1 = (k0+1) % 20; q = np.stack([i+k0, i+k1, i+20+k1, i+20+k0], -1).reshape(-1, 4); uv = np.repeat(u, 20); fl.append(obj(f'{t}.jet{sd}', np_mesh(f'{t}.jet{sd}', v, q[:, ::-1], uv=np.stack([uv*0, uv], 1)[q[:, ::-1]].reshape(-1, 2)), C, fm)); fl[-1].visible_shadow = False
            l = bpy.data.lights.new(f'{t}.jetlight', 'POINT'); l.color = robot_bl.PAL[t]['trail']; l.shadow_soft_size = .06; l.energy = 0; lo = bpy.data.objects.new(f'{t}.jetlight', l); C.objects.link(lo); lo.visible_glossy = False; s.jet[t] = (fl, fm, lo)
        s.FX = coll('FX'); s.mw = m_water('water', .16); s.md = m_water('drops', .34); s.dyn = {k: obj(k, bpy.data.meshes.new(k+'0'), s.FX) for k in ('splash', 'wire', 'sparks', 'trail', 'fire', 'words', 'paper')}; s.mk = m_glowfade('spark', ((1.0, .30, .035), (.30, .62, 1.0)), 15.0); s.mt = m_glowfade('trail', (robot_bl.PAL['O']['trail'], robot_bl.PAL['B']['trail']), 5.5)
        s.mf, s.mp = m_add('firework'), m_paper(); s.fwl = []
        for i in range(3): l = bpy.data.lights.new(f'flash{i}', 'SUN'); l.energy = 0; l.angle = .12; lo = bpy.data.objects.new(f'flash{i}', l); s.FX.objects.link(lo); lo.hide_render = True; lo.visible_glossy = False; s.fwl.append(lo)
        for k in ('sparks', 'trail', 'fire', 'words'): s.dyn[k].visible_shadow = False
        for t in 'OB':                                                 # the robots' own lamps also light the spray around them
            lk = bpy.data.collections.new('LINK_'+t); lk.children.link(s.RC[t]); lk.objects.link(s.dyn['splash'])
            for l in s.LR[t].values(): l.light_linking.receiver_collection = lk
        s.cam = cam = bpy.data.cameras.new('c'); s.co = co = obj('c', cam); sc.camera = co; cam.sensor_fit = 'HORIZONTAL'; cam.sensor_width = 36; cam.clip_start = .02; cam.clip_end = 40000; cam.dof.use_dof = True; cam.dof.aperture_blades = 7; cam.dof.aperture_rotation = .3
        sc.render.use_motion_blur = blur; sc.render.motion_blur_position = 'CENTER'; bpy.context.preferences.edit.keyframe_new_interpolation_type = 'LINEAR'; vl = sc.view_layers[0]; vl.use_pass_mist = True; ms_ = sc.world.mist_settings; ms_.start, ms_.depth, ms_.falloff = 0, 300, 'LINEAR'; im = sc.render.image_settings; im.media_type = 'MULTI_LAYER_IMAGE'; im.file_format = 'OPEN_EXR_MULTILAYER'; im.color_depth = '16'; im.exr_codec = codec; sc.render.use_file_extension = True
        s.prev = {}; s.buf = np.zeros((1024, 1024, 4), np.float32); s.last = {}; s.shot = None; s.tmp = []
    def key(s, o, M, f):
        o.rotation_mode = 'QUATERNION'; l, q, sc_ = (M if isinstance(M, Matrix) else Matrix(np.asarray(M))).decompose(); p = s.prev.get(o.name)
        if p is not None and p.dot(q) < 0: q.negate()
        s.prev[o.name] = q.copy(); o.location, o.rotation_quaternion, o.scale = l, q, sc_
        for a in ('location', 'rotation_quaternion', 'scale'): o.keyframe_insert(a, frame=f)
    def load(s, id, f0, f1):
        """bring one shot on stage; f0, f1 are local frames"""
        S = s.shot = F.SHOTS[id]; s.prev = {}
        for a in list(bpy.data.actions): bpy.data.actions.remove(a)
        for o in s.tmp: d = o.data; bpy.data.objects.remove(o); bpy.data.meshes.remove(d)
        s.tmp = []; s.rip = fx.Ripples(S); s.spk = fx.Sparks(S); p = CA+id+'/'; on = {t: t in S.perf for t in 'OB'}
        for t in 'OB':
            s.RC[t].hide_render = not on[t]
            for l in s.LR[t].values(): l.hide_render = not on[t]
            if not on[t]: continue
            for k in (1, 2):
                if os.path.exists(f'{p}scarf_{t}{k}.npz'): s.tmp.append(cached(f'{t}.scarf{k}', f'{p}scarf_{t}{k}', s.ms[t], s.RC[t], .0075, 1 if s.fast else 2))
            s.hook[t].hide_render = not S.k.get('hook'); jets = S.k.get('jets', {}).get(t)
            for o in s.jet[t][0]+[s.jet[t][2]]: o.hide_render = jets is None
        if os.path.exists(p+'drops.npz'): s.tmp.append(cached('drops', p+'drops', s.md, s.FX))
        s.ant = {t: (np.load(f'{p}ant_{t}.npy') if os.path.exists(f'{p}ant_{t}.npy') else np.zeros((len(robot_bl.ANT[t]), S.n+2, 2))) for t in 'OB' if on[t]}
        for q in ('railC', 'E2', 'clampA'): bpy.data.objects[q].hide_render = q in S.k.get('hide', ())      # a railing the camera flies through, a roof that would cut into the bay
        bpy.data.objects['ledscreen'].visible_camera = not S.k.get('flywall'); mo, ml = s.ctrl['moon']; mo.hide_render = not S.k.get('moon'); ml.energy = S.k.get('moonlight', 1.6) if S.k.get('moon') else 0.0; bpy.data.objects['moonlight'].rotation_euler = mathutils.Vector((-math.cos(.32), S.k.get('moonside', .10), -math.sin(.32))).to_track_quat('-Z', 'Y').to_euler()
        s.wrist = act.unflip(S)
        for f in range(f0-1, f1+2): s.pose(f)
    def pose(s, f):
        S = s.shot; t = (f-1)/F.FPS; tau = S.tau(t); p, g, fl, ro = S.cam(max(min(t, S.dur), 0)) if S.k.get('camclamp', False) else S.cam(t); s.key(s.co, act.cam_matrix(p, g, ro), f); s.cam.lens = fl; s.cam.keyframe_insert('lens', frame=f); hd = {}; W_, cx, cy = S.win(max(min(t, S.dur), 0)); s.cam.sensor_width, s.cam.shift_x, s.cam.shift_y = 36*W_, cx/W_, cy/W_; [s.cam.keyframe_insert(q, frame=f) for q in ('sensor_width', 'shift_x', 'shift_y')]
        for tg, perf in S.perf.items():
            P = perf(tau); X = rig.solve(P); O = s.O[tg]
            for h in ('hand.L', 'hand.R'):
                if (tg, h, f) in s.wrist: X[h] = X[h].copy(); X[h][:3, :3] = s.wrist[tg, h, f]
            for n, m in X.items():
                if n in O: s.key(O[n], m, f)
            if 'ant_base2' in O: s.key(O['ant_base2'], X['_head']@np.diag([1, -1, 1, 1.]), f)
            for o in s.wrap[tg]: s.key(o, X['_body'], f)
            for k, ((root, tilt, L_), (seg, tip)) in enumerate(zip(robot_bl.ANT[tg], O['_ant'])):
                a = X['_head']@rig.T(root)@rig.Rx(-tilt); q = s.ant[tg][k]; bx, by = q[np.clip(f, 0, len(q)-1)]/9
                for o in seg: s.key(o, a, f); a = a@rig.T([0, 0, L_/9])@rig.Ry(bx)@rig.Rx(-by)
                s.key(tip, a, f)
            c = P['root']+act.rotm(P)@np.array([0, 0, .32]); hf = [(X['_head']@np.array([x, 0, .165, 1]))[:3] for x in (.12, -.12)]; hd[tg] = min(np.linalg.norm(h-p) for h in hf)+.02
            for n, m in rig_place(s.LR[tg], c, p).items(): s.key(s.LR[tg][n], m, f)
            if S.k.get('hook'): s.key(s.hook[tg], S.k['hook'](tg, tau, X), f)
            j = S.k.get('jets', {}).get(tg)
            if j:
                vv = j(tau); vv = vv if isinstance(vv, tuple) else (vv, vv)      # left and right burner
                for o, sd, v in zip(s.jet[tg][0], (1, -1), vv): L_ = (.10+.42*v)*(1+.13*np.sin(f*2.9+(0 if tg == 'O' else 1))+.08*np.sin(f*5.3)) if v > .01 else 1e-3; s.key(o, X['_body']@rig.T([-.137, sd*.128, .068])@np.diag([.75+.35*v, .75+.35*v, L_, 1.0]), f)
                s.key(s.jet[tg][2], X['_body']@rig.T([-.16, 0, -.03]), f)
        s.prevhd = hd; fo = S.focus; fd = hd[fo] if fo in hd else min(hd.values()) if fo == 'near' else float(np.mean(list(hd.values()))) if fo == 'mid' else fo(t); s.cam.dof.focus_distance = float(fd); s.cam.dof.keyframe_insert('focus_distance', frame=f); s.cam.dof.aperture_fstop = S.get('fstop', t, 1.5); s.cam.dof.keyframe_insert('aperture_fstop', frame=f)
        for o, at, sp in SC.SPINNERS: s.key(o, at@Rzm(2*np.pi*sp*tau), f)
        T_ = tau+S.f0/F.FPS*.8
        for o in SC.CARS: y = (o['y0']+o['v']*T_+75) % 150-75; s.key(o, Tm((o['x0'], y, 0)), f)
    def swap(s, k, data):
        """dynamic objects get a new mesh every frame"""
        o = s.dyn[k]; old = o.data; o.data = data if data is not None else bpy.data.meshes.new('none'); bpy.data.meshes.remove(old); o.hide_render = data is None
    def frame(s, f, path):
        S = s.shot; t = (f-1)/F.FPS; tau = S.tau(t); rate = S.ramp.rate(t); k_ = s.sc.cycles
        for tg, perf in S.perf.items():
            vn = s.M[tg]['visor'].node_tree.nodes; e = perf(tau)['eyes']; tx = S.k.get('text', {}).get(tg); q = tx(t) if tx else None
            for k in F.EYES: vn[k].outputs[0].default_value = e.get(k, 0.0)
            vn['text'].outputs[0].default_value = 1.0 if q else 0.0
            if q: robot_bl.score_image(tg, *q)
            kp, rp = S.get('key', t, 20), S.get('rim', t, 60); LR = s.LR[tg]; LR['key'].data.energy = kp; LR['rimL'].data.energy = LR['rimR'].data.energy = rp; LR['top'].data.energy = S.get('top', t, 14)
            for n, c in S.k.get('rigcol', {}).items(): LR[n].data.color = c
            j = S.k.get('jets', {}).get(tg)
            if j: v = j(tau); v = max(v) if isinstance(v, tuple) else v; n = s.jet[tg][1].node_tree.nodes; n['jet'].outputs[0].default_value = v; n['t'].outputs[0].default_value = tau*7.0; s.jet[tg][2].data.energy = 26.0*v*(1+.2*np.sin(f*2.9))
        if not S.k.get('rigcol'):
            for tg in S.perf:
                for n, c in (('key', (1.0, .74, .56)), ('rimL', (1.0, .10, .45)), ('rimR', (.08, .62, 1.0)), ('top', (.45, .55, 1.0))): s.LR[tg][n].data.color = c
        k = extra_flick(t) if S.k.get('hero') == 'flick' else 1.0; s.E['hero_tube'].node_tree.nodes['flick'].outputs[0].default_value = k; bpy.data.materials['hero_face'].node_tree.nodes['on'].outputs[0].default_value = k; s.L[0].data.energy = 1500*(.25+.75*k)*S.get('heropow', t, 1.0); s.L[1].data.energy = 2600*S.get('ledpow', t, 1.0)*S.get('leddim', t, 1.0); s.L[1].data.color = S.get('ledcol', t, (1, .27, .15))
        o = S.get('opus', t, 1.0); o = [o]*7 if np.isscalar(o) else o
        for (a, b, l, pw), v in zip(s.ctrl['opus'], o): a.outputs[0].default_value = b.outputs[0].default_value = v; l.data.energy = pw*v
        T_ = tau+S.f0/F.FPS; extra.set_led(s.ctrl['led'], S.get('led', t, t+(S.f0-1)/F.FPS)); s.E['sea'].node_tree.nodes['seat'].outputs[0].default_value = T_*.10; s.E['moon'].node_tree.nodes['drift'].outputs[0].default_value = S.k.get('drift0', 0.0)+t*.0055; s.E['moon'].node_tree.nodes['power'].outputs[0].default_value = S.get('moonpow', t, 1.0)
        for r, im in RIP.items():
            h = s.rip(r, tau); on = np.abs(h).max() > 1e-4
            if on or s.last.get(r, False): s.buf[..., 0] = s.buf[..., 1] = s.buf[..., 2] = h; s.buf[..., 3] = 1; im.pixels.foreach_set(s.buf.ravel()); im.update(); im.update_tag()
            s.last[r] = on
        p = CA+f'{S.id}/splash/f{f:03d}.npz'; z = np.load(p) if os.path.exists(p) else None; s.swap('splash', None if z is None else np_mesh('splash', z['v'], z['f'], attrs={'velocity': z['u']}, mats=[s.mw]))
        w = S.k.get('wire'); s.swap('wire', None if w is None else wire_mesh(w, tau, rate, s.E, S.k.get('bulbs'), S.k.get('near')))
        z = s.spk(tau, .5*S.get('shut', t, .42)*rate/F.FPS+.004); s.swap('sparks', None if z is None else np_mesh('sparks', z[0], z[1], attrs=dict(heat=z[2], ci=z[3]), mats=[s.mk], smooth=False))
        r = S.k.get('trail'); s.swap('trail', None if r is None else r(tau, s.mt))
        pc, _, fl_, _ = S.cam(t); pxa = 36.0*S.win(t)[0]/fl_/(1080 if s.up else 1920); w = S.k.get('fire'); z = w.mesh(t, pc, pxa) if w else None; s.swap('fire', None if z is None else np_mesh('fire', z[0], z[1], attrs=dict(col=z[2]), mats=[s.mf], smooth=False)); fx_ = sorted(w.flash(t), key=lambda q: -q[2])[:3] if w else []
        for i, lo in enumerate(s.fwl):
            lo.hide_render = i >= len(fx_)
            if i < len(fx_): d = Vector((36.5, 0, 9.0))-Vector(fx_[i][0]); lo.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler(); lo.data.color = tuple(np.clip(fx_[i][1], 0, 1)); lo.data.energy = S.k.get('flashpow', 1.0)*fx_[i][2]
        w = S.k.get('words'); z = w.mesh(t, pc, pxa) if w else None; s.swap('words', None if z is None else np_mesh('words', z[0], z[1], attrs=dict(col=z[2]), mats=[s.mf], smooth=False))
        w = S.k.get('paper'); z = w.mesh(t) if w else None; s.swap('paper', None if z is None else np_mesh('paper', z[0], z[1], attrs=dict(col=PAPER[z[2]], velocity=z[3]), mats=[s.mp], smooth=False)); v = S.get('sig', t, 0.0); extra.set_card(s.ctrl['sig'][0], extra.SIGC, extra.SIGW, v); s.ctrl['sig'][1].data.energy = 4.0*v; w = S.k.get('title')
        if w: q = w(t); extra.set_card(s.ctrl['title'], *q)
        else: s.ctrl['title'][0].hide_render = True
        s.E['led'].node_tree.nodes['led'].outputs[0].default_value = S.get('leddim', t, 1.0)
        k_.samples = max(1, round(s.spp*S.get('q', t, 1.0))); s.sc.render.motion_blur_shutter = S.get('shut', t, .42); s.sc.frame_set(f); k_.seed = S.f0+f; tmp = path[:-4]+'_tmp.exr'; s.sc.render.filepath = tmp; bpy.ops.render.render(write_still=True); os.replace(tmp, path)
FLK = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0, 4: .10, 5: .75, 6: .12, 7: .05, 8: .05, 9: .55, 10: .9, 11: .20, 12: .12, 13: 1.0, 14: .45, 15: .9}
def extra_flick(t): return FLK.get(int(round(t*F.FPS)), 1.0)
def m_bulb():
    """lamp glass seen from close by: hot heart, amber rim, the street mirrored in it"""
    g = G('bulb_g'); f = g.n('LayerWeight', out='Facing', Blend=.5); core = g.smooth(f, .05, .80, 1.0, 0.0); m = g.surf(g.bsdf(Base_Color=(.03, .02, .012), Roughness=.05, IOR=1.5, Emission_Color=g.mix(core, (1.0, .26, .04), (1.0, .64, .30)), Emission_Strength=g.mul(g.attr('glow'), g.add(.10, g.mul(core, .95))))); m.cycles.emission_sampling = 'NONE'; return m
def wire_mesh(w, tau, rate, E, bulbs, near=None):
    """rope of lamps from a polyline function; vertices carry velocity for motion blur; near(b, tau, P) adds the parts of a close-up"""
    hq = near is not None
    if hq and 'bulb_g' not in E: E['bulb_g'] = m_bulb()
    def build(q):
        P = w(q); b = MB(); b.tube(P, .010, 'cable', 24 if hq else 6); L_ = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); a = np.linspace(0, np.pi, 30 if hq else 8)
        for i in range(24):
            s_ = .22+.42*i
            if s_ > L_[-1]-.02: s_ = L_[-1]-.02
            p = np.array([np.interp(s_, L_, P[:, k]) for k in range(3)]); v = bulbs(i, tau) if bulbs else 1.0; b.cyl(p, p-[0, 0, .055], .013, 'black', seg=28 if hq else 8); b.lathe([(.034*np.sin(c)*(1-.08*min(max((c-1.5)/.8, 0), 1) if hq else 1 if c < 1.9 else .92), -.095+.040*np.cos(c)) for c in a[::-1]], 'bulb_g' if hq else 'bulb', Tm(p), 48 if hq else 14, glow=22*(v*v if hq else v))
        if hq: near(b, q, P)
        return b
    b = build(tau); V0, V1 = np.concatenate(build(tau-.004).V), np.concatenate(build(tau+.004).V); me = np_mesh('wire', np.concatenate(b.V), np.concatenate(b.F), mat_idx=np.concatenate(b.MI), mats=[E[m] for m in b.mats], attrs=dict(glow=np.concatenate(b.GL), velocity=(V1-V0)/.008*rate))
    if hq: me.polygons.foreach_set('use_smooth', np.concatenate(b.SM))
    return me
if __name__ == '__main__':
    a = [q for q in sys.argv[1:] if not q.startswith('--')]; W, H, SPP, out = int(a[0]), int(a[1]), int(a[2]), a[3]; os.makedirs(out, exist_ok=True); codec = next((q[6:] for q in sys.argv if q.startswith('--exr=')), 'ZIP'); DONE = next((q[7:] for q in sys.argv if q.startswith('--done=')), None); t0 = time.time(); S = Stage(W, H, SPP, metal='--gpu' in sys.argv, codec=codec, fast='--fast' in sys.argv, blur='--noblur' not in sys.argv); print('built', round(time.time()-t0, 1), flush=True)
    for q in a[4:]:
        q = q.split(':'); sh = F.SHOTS[q[0]]; f0, f1 = (map(int, q[1].split('-')) if len(q) > 1 and q[1] else (1, sh.n)); st = int(q[2]) if len(q) > 2 else 1; fs = [f for f in range(f0, f1+1, st) if not (os.path.exists(f'{out}/f{sh.f0+f-1:04d}.exr') or (DONE and os.path.exists(f'{DONE}/f{sh.f0+f-1:04d}.png')))]
        if not fs: continue
        t0 = time.time()
        if st == 1: S.load(q[0], fs[0], fs[-1])
        else: S.load(q[0], fs[0], fs[0]); [S.pose(g) for f in fs[1:] for g in (f-1, f, f+1)]
        print(q[0], 'keyed', round(time.time()-t0, 1), flush=True)
        for f in fs: t1 = time.time(); S.frame(f, f'{out}/f{sh.f0+f-1:04d}.exr'); print(q[0], f, round(time.time()-t1, 1), flush=True)
