"""Small SDF modelling kit: evaluate -> sparse grid -> marching cubes -> mesh with
smooth normals plus curvature / occlusion attributes used for paint wear and grime."""
import numpy as np
from skimage.measure import marching_cubes

F = np.float32
def L(*a):
    s = 0
    for x in a: s = s + x*x
    return np.sqrt(s)
def smin(a, b, k):
    if k <= 0: return np.minimum(a, b)
    h = np.maximum(k-np.abs(a-b), 0)/k
    return np.minimum(a, b)-h*h*k*0.25
def smax(a, b, k): return -smin(-a, -b, k)
def rbox(x, y, z, hx, hy, hz, r):
    qx, qy, qz = np.abs(x)-(hx-r), np.abs(y)-(hy-r), np.abs(z)-(hz-r)
    return L(np.maximum(qx, 0), np.maximum(qy, 0), np.maximum(qz, 0)) + \
        np.minimum(np.maximum(qx, np.maximum(qy, qz)), 0)-r
def rrect(a, b, ha, hb, r):
    qa, qb = np.abs(a)-(ha-r), np.abs(b)-(hb-r)
    return L(np.maximum(qa, 0), np.maximum(qb, 0))+np.minimum(np.maximum(qa, qb), 0)-r
def ext(d2, h, half, r=0.0):
    """extrude a 2d distance by |h|<half with rounded edge r"""
    w1, w2 = d2+r, np.abs(h)-half+r
    return np.minimum(np.maximum(w1, w2), 0)+L(np.maximum(w1, 0), np.maximum(w2, 0))-r
def cyl(a, b, h, rad, half, r=0.0): return ext(L(a, b)-rad, h, half, r)
def sph(x, y, z, r): return L(x, y, z)-r
def capsule(x, y, z, a, b, r):
    a = np.asarray(a, F); b = np.asarray(b, F); ba = b-a
    px, py, pz = x-a[0], y-a[1], z-a[2]
    t = np.clip((px*ba[0]+py*ba[1]+pz*ba[2])/float(ba@ba), 0, 1)
    return L(px-ba[0]*t, py-ba[1]*t, pz-ba[2]*t)-r
def cone(a, b, h, r0, r1, h0, h1, r=0.0):
    """capped cone along h from h0 (radius r0) to h1 (radius r1)"""
    t = np.clip((h-h0)/(h1-h0), 0, 1)
    rad = r0+(r1-r0)*t
    sl = np.cos(np.arctan2(r1-r0, h1-h0))
    return ext((L(a, b)-rad)*sl, h-(h0+h1)/2, abs(h1-h0)/2, r)
def torus(a, b, h, R, r): return L(L(a, b)-R, h)-r
def superell(x, y, z, a, b, c, n):
    ax, ay, az = np.abs(x)/a+1e-6, np.abs(y)/b+1e-6, np.abs(z)/c+1e-6
    s = ax**n+ay**n+az**n
    f = s**(1.0/n)
    g = f**(1-n)
    gx, gy, gz = g*ax**(n-1)/a, g*ay**(n-1)/b, g*az**(n-1)/c
    return (f-1)/np.maximum(L(gx, gy, gz), 1e-6)
def groove(d, s, w, depth, k=0.0012):
    """cut a shallow channel into surface d along the zero set of s"""
    cut = np.maximum(np.abs(s)-w, -(d+depth))
    return smax(d, -cut, k)
def inset(d, d2, gap, depth, k=0.0012):
    """panel line following the outline of 2d shape d2"""
    return groove(d, d2, gap, depth, k)

def mesh(fn, lo, hi, vox, block=24):
    lo = np.array(lo, float); hi = np.array(hi, float)
    n = np.ceil((hi-lo)/vox).astype(int)+1
    n = ((n-1)//block+1)*block+1
    ax = [ (lo[i]+np.arange(n[i])*vox).astype(F) for i in range(3)]
    G = np.empty(n, F)
    nb = (n-1)//block
    c = [lo[i]+(np.arange(nb[i])+.5)*block*vox for i in range(3)]
    CX, CY, CZ = np.meshgrid(*[q.astype(F) for q in c], indexing='ij')
    D = fn(CX, CY, CZ)
    R = block*vox*0.5*np.sqrt(3)*1.35
    for i in range(nb[0]):
        for j in range(nb[1]):
            for k in range(nb[2]):
                sl = (slice(i*block, (i+1)*block+1), slice(j*block, (j+1)*block+1), slice(k*block, (k+1)*block+1))
                if abs(D[i, j, k]) > R: G[sl] = D[i, j, k]; continue
    for i in range(nb[0]):
        for j in range(nb[1]):
            for k in range(nb[2]):
                if abs(D[i, j, k]) > R: continue
                sl = (slice(i*block, (i+1)*block+1), slice(j*block, (j+1)*block+1), slice(k*block, (k+1)*block+1))
                X, Y, Z = np.meshgrid(ax[0][sl[0]], ax[1][sl[1]], ax[2][sl[2]], indexing='ij')
                G[sl] = fn(X, Y, Z)
    v, f, _, _ = marching_cubes(G, 0.0, spacing=(vox,)*3, gradient_direction='ascent'); f = f[:, ::-1].copy()
    v = (v+lo).astype(F)
    x, y, z = v.T
    # project onto the surface once, then take normals from the field
    def grad(x, y, z, h):
        g = np.stack([fn(x+h, y, z)-fn(x-h, y, z), fn(x, y+h, z)-fn(x, y-h, z), fn(x, y, z+h)-fn(x, y, z-h)], 1)
        return g/np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
    nr = grad(x, y, z, vox*0.6)
    d = fn(x, y, z)
    v = v-nr*np.clip(d, -vox, vox)[:, None]
    x, y, z = v.T
    nr = grad(x, y, z, vox*0.6)
    h = 0.0035
    lap = (fn(x+h, y, z)+fn(x-h, y, z)+fn(x, y+h, z)+fn(x, y-h, z)+fn(x, y, z+h)+fn(x, y, z-h)-6*fn(x, y, z))/h
    ao = np.ones(len(v), F)
    for s in (0.004, 0.010, 0.022, 0.045):
        p = v+nr*s
        ao *= np.clip(fn(p[:, 0], p[:, 1], p[:, 2])/s, 0, 1)**0.55
    return dict(v=v.astype(F), f=f.astype(np.int32), n=nr.astype(F), curv=lap.astype(F), ao=ao.astype(F))
