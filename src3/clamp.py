"""The rope clamp in close-up (shot 14): collar on the post, two jaws that follow the pull of the rope and spring back once it has torn out."""
import numpy as np
import geo as Q
P0, X0, L, G_ = Q.ZIP0, .056, .108, .0118                              # post axis, jaw start, jaw length, half the gap
def _frame(o, a): c, s = np.cos(a), np.sin(a); M = np.eye(4); M[:3, 0] = (c, 0, s); M[:3, 2] = (-s, 0, c); M[:3, 3] = o; return M
def at(M, *p): return M[:3, :3]@np.array(p, float)+M[:3, 3]
class Clamp:
    def __init__(s, line, slip, tear): s.line, s.slip, s.tear = line, slip, tear        # rope polyline without slip, first slip, the moment it lets go
    def pull(s, q):
        P = s.line(q); z = lambda x: float(np.interp(x, P[:, 0], P[:, 2])); a = P0[0]+X0; return z(a), np.arctan2(z(a+L)-z(a), L)
    def jaw(s, q):
        """frame of the lower jaw: x along the rope"""
        z, a = s.pull(min(q, s.tear)); r = q-s.tear
        if r > 0: a = a*np.exp(-r/.018)+.26*np.exp(-r/.07)*np.sin(2*np.pi*8.5*r)
        return _frame((P0[0]+X0, 0, z), a)
    def heat(s, q): return sum(np.clip((q-t)/.012, 0, 1)*np.exp(-max(q-t, 0)/d)*k for t, d, k in ((s.slip-.01, .05, .8), (s.tear-.01, .09, 1.3)))
    def lip(s, q): return at(s.jaw(q), L+.004, -.010, 0)
    def __call__(s, b, q, P):
        M = s.jaw(q); o = .035*np.clip((q-s.slip)/.02, 0, 1)*np.exp(-max(q-s.slip, 0)/.08)+.17*np.clip((q-s.tear)/.012, 0, 1); T = np.eye(4); T[2, 3] = G_; I = np.eye(4); I[2, 3] = -G_; U = M@T@_frame((0, 0, 0), o)@I; w = .034; h = .052; x_, y_, z_ = P0
        b.cbox((0, -w, -G_-h), (L, w, -G_), 'taxi', .007, M=M); b.cbox((0, -w, G_), (L, w, G_+h), 'taxi', .007, M=U)
        for K, z in ((M, -G_-h), (U, G_)):
            for x in (.011, .046, .081): b.quad(*[at(K, *p) for p in ((x, -w-.0004, z+.0085), (x+.015, -w-.0004, z+.0085), (x+.027, -w-.0004, z+h-.0085), (x+.012, -w-.0004, z+h-.0085))], 'black')
        for x in (.028, .082):
            for y in (-.023, .023):
                b.cyl(at(M, x, y, -G_-h-.004), at(M, x, y, G_+h+.034), .0055, 'steel', seg=18); b.cyl(at(U, x, y, G_+h), at(U, x, y, G_+h+.0028), .0140, 'steel', seg=28); b.cyl(at(U, x, y, G_+h+.0028), at(U, x, y, G_+h+.0145), .0110, 'metal_g', seg=6, smooth=False); b.cyl(at(M, x, y, -G_-h), at(M, x, y, -G_-h-.011), .0115, 'metal_g', seg=6, smooth=False)
        for y in (-.041, .041): b.cbox((x_+.040, y-.0035, z_-.026), (x_+X0+.020, y+.0035, z_+.020), 'metal_d', .003)
        p = at(M, .006, 0, 0); b.cyl(p-[0, .050, 0], p+[0, .050, 0], .0085, 'steel', seg=20); b.cyl(p-[0, .052, 0], p-[0, .0445, 0], .0125, 'metal_g', seg=6, smooth=False)
        b.cyl((x_, 0, z_-.090), (x_, 0, z_+.074), .0590, 'metal_d', seg=64)
        for a, c in ((-.094, -.080), (.064, .078)): b.cyl((x_, 0, z_+a), (x_, 0, z_+c), .0635, 'steel', seg=64)
        b.cbox((x_-.019, -.086, z_-.062), (x_-.003, -.050, z_+.046), 'metal_d', .003); b.cbox((x_+.003, -.086, z_-.062), (x_+.019, -.050, z_+.046), 'metal_d', .003)
        for z in (-.040, .024): b.cyl((x_-.026, -.072, z_+z), (x_+.026, -.072, z_+z), .0048, 'steel', seg=16); b.cyl((x_-.027, -.072, z_+z), (x_-.019, -.072, z_+z), .0092, 'metal_g', seg=6, smooth=False); b.cyl((x_+.019, -.072, z_+z), (x_+.027, -.072, z_+z), .0092, 'metal_g', seg=6, smooth=False)
        b.cyl(at(M, L-.003, 0, 0), at(M, L+.0007, 0, 0), .0128, 'bulb', seg=28, glow=9.0*s.heat(q))                  # friction heat at the lip
        e = P[0]-P[3]; e = e/np.linalg.norm(e); r = np.random.default_rng(8); u = np.linspace(0, 1, 7)[:, None]
        for i in range(11): a = 2*np.pi*i/11+r.uniform(-.2, .2); d = np.array([0, np.cos(a), np.sin(a)]); b.tube(P[0]+d*.0055+e*u*r.uniform(.028, .052)+d*u**2*r.uniform(.003, .017), .0015, 'steel', 5)
