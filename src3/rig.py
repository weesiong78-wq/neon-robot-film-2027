"""Forward/inverse kinematics for the robot: pose dict -> {object name: 4x4 world matrix}"""
import numpy as np
NECK = np.array([0, 0, 0.322]); SHO = np.array([0.0, 0.176, 0.224]); HIP = np.array([0, 0.078, -0.004])
UA, FA, TH, SH, ANK = 0.122, 0.116, 0.120, 0.124, 0.075
def T(p): m = np.eye(4); m[:3, 3] = p; return m
def Rx(a): c, s = np.cos(a), np.sin(a); m = np.eye(4); m[1:3, 1:3] = [[c, -s], [s, c]]; return m
def Ry(a): c, s = np.cos(a), np.sin(a); m = np.eye(4); m[0, 0] = c; m[0, 2] = s; m[2, 0] = -s; m[2, 2] = c; return m
def Rz(a): c, s = np.cos(a), np.sin(a); m = np.eye(4); m[:2, :2] = [[c, -s], [s, c]]; return m
def euler(yaw, pitch, roll): return Rz(yaw)@Ry(pitch)@Rx(roll)     # pitch>0 leans forward (+x down)
def unit(v): return v/max(np.linalg.norm(v), 1e-9)
def frame(o, down, fwd):
    """matrix with local -z along `down`, local x close to `fwd`"""
    z = -unit(down); x = fwd-z*(fwd@z)
    if np.linalg.norm(x) < 1e-6: x = np.array([1., 0, 0])-z*z[0]
    x = unit(x); y = np.cross(z, x)
    m = np.eye(4); m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, y, z, o
    return m
def ik(a, b, l1, l2, pole):
    d = b-a; L = np.linalg.norm(d); Lm = (l1+l2)*0.9985
    if L > Lm: b = a+d*(Lm/L); d = b-a; L = Lm
    L = max(L, abs(l1-l2)+1e-3)
    u = unit(d); p = unit(pole-u*(pole@u))
    c = np.clip((l1*l1+L*L-l2*l2)/(2*l1*L), -1, 1)
    return a+u*(l1*c)+p*(l1*np.sqrt(max(0, 1-c*c))), b, p
def solve(P):
    """P: root(3), rot(yaw,pitch,roll) or R(3x3), head(yaw,pitch,roll), foot{L,R}: (ankle pos world, foot 3x3 world),
    hand{L,R}: (wrist pos in torso space), hand_rot{L,R}, neck extension, stretch"""
    out = {}
    R = P['R'] if 'R' in P else euler(*P['rot'])[:3, :3]
    B = np.eye(4); B[:3, :3] = R; B[:3, 3] = P['root']
    sq = P.get('stretch', 1.0)
    S = np.diag([1/np.sqrt(sq), 1/np.sqrt(sq), sq, 1.0])
    BT = B@S
    for n in ('torso_shell', 'torso_inner', 'chest_plate', 'core_ring', 'core_glow', 'collar', 'pack', 'pack_glow', 'pack_tanks'): out[n] = BT
    H = B@T(NECK*[1, 1, sq]+np.array([0, 0, P.get('neck', 0.0)]))@euler(*P.get('head', (0, 0, 0)))
    for n in ('head_shell', 'head_inner', 'head_visor', 'ear_ring', 'ear_glow', 'ear_hub', 'ant_base'): out[n] = H
    out['_head'] = H; out['_body'] = B
    fwd = R[:, 0]; up = R[:, 2]; left = R[:, 1]
    for s, sg in (('L', 1), ('R', -1)):
        so = (BT@np.array([*(SHO*[1, sg, 1]), 1]))[:3]
        w = (BT@np.array([*P['hand'][s], 1]))[:3]
        pole = P.get('elbow', {}).get(s)
        pole = R@np.asarray(pole) if pole is not None else (-fwd*0.75+left*sg*0.55-up*0.25)
        e, w, p = ik(so, w, UA, FA, pole)
        mir = np.diag([1, sg, 1, 1.0])
        out['shoulder.'+s] = frame(so, e-so, -p)@Rz(0 if sg > 0 else np.pi)
        out['upper_arm.'+s] = frame(so, e-so, -p)
        fm = frame(e, w-e, -p)@Rz(0 if sg > 0 else np.pi)
        out['forearm.'+s] = fm; out['cuff.'+s] = fm
        hr = P.get('hand_rot', {}).get(s, (0, 0, 0))
        hb = frame(w, w-e, P.get('palm', {}).get(s, fwd) if isinstance(P.get('palm', {}).get(s, fwd), np.ndarray) else fwd)
        out['hand.'+s] = hb@euler(*hr)
        ho = (B@np.array([*(HIP*[1, sg, 1]), 1]))[:3]
        an, FR = P['foot'][s]
        kp = P.get('knee', {}).get(s)
        kp = R@np.asarray(kp) if kp is not None else unit(fwd+FR[:, 0]*0.6+left*sg*0.10)
        k, a, p = ik(ho, np.asarray(an, float), TH, SH, kp)
        out['hip.'+s] = frame(ho, k-ho, p)
        out['thigh.'+s] = frame(ho, k-ho, p); out['thigh_guard.'+s] = out['thigh.'+s]
        out['shin.'+s] = frame(k, a-k, p); out['knee_cap.'+s] = out['shin.'+s]
        Fm = np.eye(4); Fm[:3, :3] = FR; Fm[:3, 3] = a
        for n in ('boot', 'boot_toe', 'boot_sole', 'ankle'): out[n+'.'+s] = Fm
    return out
def rest(x=0, y=0, z=0):
    I = np.eye(3)
    h = 0.075+0.232
    return dict(root=np.array([x, y, z+h]), rot=(0, 0.02, 0), head=(0, -0.03, 0),
        foot={'L': (np.array([x+0.005, y+0.088, z+ANK]), euler(0.10, 0, 0)[:3, :3]), 'R': (np.array([x-0.005, y-0.088, z+ANK]), euler(-0.10, 0, 0)[:3, :3])},
        hand={'L': np.array([0.045, 0.235, 0.015]), 'R': np.array([0.045, -0.235, 0.015])})
