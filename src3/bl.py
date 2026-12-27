"""Blender helpers: numpy meshes, compact shader-graph building."""
import bpy, numpy as np, math

def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)

def np_mesh(name, v, f, n=None, attrs=None, uv=None, mats=None, mat_idx=None, smooth=True):
    v = np.asarray(v, np.float32); f = np.asarray(f, np.int32)
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(v)); me.vertices.foreach_set('co', v.ravel())
    me.loops.add(f.size); me.loops.foreach_set('vertex_index', f.ravel())
    me.polygons.add(len(f)); me.polygons.foreach_set('loop_start', np.arange(0, f.size, f.shape[1], dtype=np.int32))
    if mat_idx is not None: me.polygons.foreach_set('material_index', np.asarray(mat_idx, np.int32))
    me.polygons.foreach_set('use_smooth', np.full(len(f), bool(smooth)))
    if uv is not None:
        l = me.uv_layers.new(name='UVMap'); l.uv.foreach_set('vector', np.asarray(uv, np.float32).ravel())
    for k, a in (attrs or {}).items():
        a = np.asarray(a, np.float32)
        dom = 'POINT' if len(a) == len(v) else ('FACE' if len(a) == len(f) else 'CORNER')
        if a.ndim == 1:
            t = me.attributes.new(k, 'FLOAT', dom); t.data.foreach_set('value', a)
        elif a.shape[1] == 3:
            t = me.attributes.new(k, 'FLOAT_VECTOR', dom); t.data.foreach_set('vector', a.ravel())
        else:
            t = me.attributes.new(k, 'FLOAT_COLOR', dom); t.data.foreach_set('color', a.ravel())
    me.update(calc_edges=True)
    me.validate(clean_customdata=False)
    if n is not None: me.normals_split_custom_set_from_vertices(np.asarray(n, np.float32))
    for m in (mats or []): me.materials.append(m)
    return me

def obj(name, data, coll=None, mat=None, loc=None, M=None):
    o = bpy.data.objects.new(name, data)
    (coll or bpy.context.scene.collection).objects.link(o)
    if mat is not None: data.materials.clear(); data.materials.append(mat)
    if loc is not None: o.location = loc
    if M is not None: o.matrix_world = np.asarray(M).T
    return o
def coll(name, parent=None, exclude=False):
    c = bpy.data.collections.new(name)
    (parent or bpy.context.scene.collection).children.link(c)
    return c

class G:
    """shader graph builder. every helper returns an output socket"""
    def __init__(s, name, world=False):
        if world:
            s.mat = bpy.data.worlds.new(name); 
        else: s.mat = bpy.data.materials.new(name)
        s.t = s.mat.node_tree
        if s.t is None: s.mat.use_nodes = True; s.t = s.mat.node_tree
        s.t.nodes.clear(); s.world = world
        s.out = s.t.nodes.new('ShaderNodeOutputWorld' if world else 'ShaderNodeOutputMaterial')
    def n(s, typ, out=0, props=None, **inp):
        nd = s.t.nodes.new('ShaderNode'+typ)
        for k, v in (props or {}).items(): setattr(nd, k, v)
        for k, v in inp.items():
            key = int(k[1:]) if k[0] == '_' and k[1:].isdigit() else k.replace('_', ' ')
            s.put(nd.inputs[key], v)
        nd_out = nd.outputs[out] if out is not None else nd
        return nd_out
    def put(s, sock, v):
        if v is None: return
        if isinstance(v, bpy.types.NodeSocket): s.t.links.new(v, sock)
        elif isinstance(v, (tuple, list)):
            if sock.type == 'RGBA' and len(v) == 3: v = (*v, 1.0)
            sock.default_value = v
        else:
            if sock.type in ('RGBA',): v = (v, v, v, 1)
            elif sock.type == 'VECTOR': v = (v, v, v)
            sock.default_value = v
    def surf(s, sh): s.t.links.new(sh, s.out.inputs['Surface']); return s.mat
    def m(s, op, a, b=None, c=None, clamp=False):
        nd = s.t.nodes.new('ShaderNodeMath'); nd.operation = op; nd.use_clamp = clamp
        for i, v in enumerate((a, b, c)):
            if v is not None: s.put(nd.inputs[i], v)
        return nd.outputs[0]
    def add(s, a, b): return s.m('ADD', a, b)
    def sub(s, a, b): return s.m('SUBTRACT', a, b)
    def mul(s, a, b): return s.m('MULTIPLY', a, b)
    def vm(s, op, a, b=None, out=0, scale=None):
        nd = s.t.nodes.new('ShaderNodeVectorMath'); nd.operation = op
        s.put(nd.inputs[0], a)
        if b is not None: s.put(nd.inputs[1], b)
        if scale is not None: s.put(nd.inputs['Scale'], scale)
        return nd.outputs[out]
    def smooth(s, x, lo, hi, a=0.0, b=1.0, typ='SMOOTHSTEP'):
        nd = s.t.nodes.new('ShaderNodeMapRange'); nd.interpolation_type = typ
        for i, v in enumerate((x, lo, hi, a, b)): s.put(nd.inputs[i], v)
        return nd.outputs[0]
    def mix(s, f, a, b, blend='MIX', clamp=False):
        nd = s.t.nodes.new('ShaderNodeMix'); nd.data_type = 'RGBA'; nd.blend_type = blend; nd.clamp_result = clamp
        s.put(nd.inputs[0], f); s.put(nd.inputs[6], a); s.put(nd.inputs[7], b)
        return nd.outputs[2]
    def mixf(s, f, a, b):
        nd = s.t.nodes.new('ShaderNodeMix'); nd.data_type = 'FLOAT'
        s.put(nd.inputs[0], f); s.put(nd.inputs[2], a); s.put(nd.inputs[3], b)
        return nd.outputs[0]
    def xyz(s, v):
        nd = s.t.nodes.new('ShaderNodeSeparateXYZ'); s.put(nd.inputs[0], v); return nd.outputs
    def vec(s, x=0, y=0, z=0):
        nd = s.t.nodes.new('ShaderNodeCombineXYZ')
        for i, v in enumerate((x, y, z)): s.put(nd.inputs[i], v)
        return nd.outputs[0]
    def tc(s, which='Object'): return s.t.nodes.new('ShaderNodeTexCoord').outputs[which]
    def geo(s, which): return s.t.nodes.new('ShaderNodeNewGeometry').outputs[which]
    def attr(s, name, out='Fac', typ='GEOMETRY'):
        nd = s.t.nodes.new('ShaderNodeAttribute'); nd.attribute_name = name; nd.attribute_type = typ; return nd.outputs[out]
    def noise(s, vec, scale, detail=2.0, rough=0.5, dist=0.0, out=0, dim='3D', w=None):
        nd = s.t.nodes.new('ShaderNodeTexNoise'); nd.noise_dimensions = dim
        s.put(nd.inputs['Vector'], vec)
        for k, v in (('Scale', scale), ('Detail', detail), ('Roughness', rough), ('Distortion', dist)): s.put(nd.inputs[k], v)
        if w is not None: s.put(nd.inputs['W'], w)
        return nd.outputs[out]
    def voro(s, vec, scale, rnd=1.0, feature='F1', out='Distance', dim='3D'):
        nd = s.t.nodes.new('ShaderNodeTexVoronoi'); nd.feature = feature; nd.voronoi_dimensions = dim
        s.put(nd.inputs['Vector'], vec); s.put(nd.inputs['Scale'], scale)
        if 'Randomness' in nd.inputs: s.put(nd.inputs['Randomness'], rnd)
        return nd.outputs if out is None else nd.outputs[out]
    def bump(s, h, dist, strength=1.0, normal=None):
        nd = s.t.nodes.new('ShaderNodeBump')
        s.put(nd.inputs['Height'], h); s.put(nd.inputs['Distance'], dist); s.put(nd.inputs['Strength'], strength)
        if normal is not None: s.put(nd.inputs['Normal'], normal)
        return nd.outputs[0]
    def img(s, image, vec=None, interp='Linear', ext='REPEAT', proj='FLAT', out='Color'):
        nd = s.t.nodes.new('ShaderNodeTexImage'); nd.image = image; nd.interpolation = interp; nd.extension = ext; nd.projection = proj
        if vec is not None: s.put(nd.inputs['Vector'], vec)
        return nd.outputs if out is None else nd.outputs[out]
    def value(s, name, v):
        nd = s.t.nodes.new('ShaderNodeValue'); nd.name = nd.label = name; nd.outputs[0].default_value = v; return nd.outputs[0]
    def bsdf(s, **k):
        nd = s.t.nodes.new('ShaderNodeBsdfPrincipled')
        for key, v in k.items(): s.put(nd.inputs[key.replace('_', ' ')], v)
        return nd.outputs[0]
    def emit(s, col, st=1.0):
        nd = s.t.nodes.new('ShaderNodeEmission'); s.put(nd.inputs[0], col); s.put(nd.inputs[1], st); return nd.outputs[0]
    def mixs(s, f, a, b):
        nd = s.t.nodes.new('ShaderNodeMixShader'); s.put(nd.inputs[0], f); s.t.links.new(a, nd.inputs[1]); s.t.links.new(b, nd.inputs[2]); return nd.outputs[0]
    def adds(s, a, b):
        nd = s.t.nodes.new('ShaderNodeAddShader'); s.t.links.new(a, nd.inputs[0]); s.t.links.new(b, nd.inputs[1]); return nd.outputs[0]
    def transp(s, col=(1, 1, 1)):
        nd = s.t.nodes.new('ShaderNodeBsdfTransparent'); s.put(nd.inputs[0], col); return nd.outputs[0]

def srgb(h):
    if isinstance(h, str): h = tuple(int(h.lstrip('#')[i:i+2], 16)/255 for i in (0, 2, 4))
    return tuple(c/12.92 if c <= .04045 else ((c+.055)/1.055)**2.4 for c in h)

def area(name, loc, target, size, color, power, size_y=None, coll=None, spread=math.pi, glossy=True, camera=False):
    from mathutils import Vector
    l = bpy.data.lights.new(name, 'AREA'); l.color = color; l.energy = power; l.size = size; l.spread = spread
    if size_y: l.shape = 'RECTANGLE'; l.size_y = size_y
    o = bpy.data.objects.new(name, l); (coll or bpy.context.scene.collection).objects.link(o)
    o.location = loc; o.rotation_euler = (Vector(target)-Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    o.visible_glossy = glossy; o.visible_camera = camera
    return o

def cycles(w, h, spp, bounces=(5, 2, 4, 4, 0, 12), denoise=True, clamp=(0, 6), adaptive=None):
    sc = bpy.context.scene; r = sc.render; c = sc.cycles
    r.engine = 'CYCLES'; c.device = 'CPU'
    r.resolution_x, r.resolution_y, r.resolution_percentage = w, h, 100
    c.samples = spp; c.use_adaptive_sampling = adaptive is not None
    if adaptive: c.adaptive_threshold = adaptive; c.adaptive_min_samples = max(8, spp//4)
    c.max_bounces, c.diffuse_bounces, c.glossy_bounces, c.transmission_bounces, c.volume_bounces, c.transparent_max_bounces = bounces
    c.sample_clamp_direct, c.sample_clamp_indirect = clamp
    c.caustics_reflective = c.caustics_refractive = False
    c.use_denoising = denoise
    if denoise: c.denoiser = 'OPENIMAGEDENOISE'; c.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
    c.blur_glossy = 0.6
    r.use_persistent_data = True
    sc.view_settings.view_transform = 'AgX'
    return sc
