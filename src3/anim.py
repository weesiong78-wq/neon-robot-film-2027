"""Base performance: one robot runs, leaps an alley, lands, runs on, flips over a second alley and lands on one hand.
Everything is a function of world time (tau); the shots in film.py borrow pieces of it, mirrored, shifted and restyled."""
import numpy as np, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from rig import *
from scipy.interpolate import PchipInterpolator, CubicSpline
FPS, NF = 24, 240
ZA, ZB, ZC = 0.0, -1.0, -0.72            # roof heights
G_ = 9.8
LEDGE_A, PLINTH_B = 0.16, 0.28
XB, XC = 1.5, 2.0                        # extra alley width
A_X1, B_X0, B_X1, C_X0 = 0.0, 6.0, 12.12, 17.15
G1, G2 = 12.6, 11.4                      # flights are floaty on purpose

def ss(x, a=0., b=1.): x = np.clip((x-a)/(b-a), 0, 1); return x*x*(3-2*x)
def s5(x, a=0., b=1.): x = np.clip((x-a)/(b-a), 0, 1); return x*x*x*(x*(6*x-15)+10)
class Tr:
    """keyframe track; 'c' = smooth cubic, 'p' = no overshoot"""
    def __init__(s, keys, kind='p'):
        t = np.array([k[0] for k in keys], float); v = np.array([np.atleast_1d(np.asarray(k[1], float)) for k in keys])
        s.lo, s.hi = t[0], t[-1]
        s.f = PchipInterpolator(t, v, axis=0) if kind == 'p' else CubicSpline(t, v, axis=0, bc_type='clamped')
    def __call__(s, t):
        r = s.f(np.clip(t, s.lo, s.hi)); return r if r.size > 1 else float(r[0])

# launch / touchdown times
T_L1, T_D1, T_L2, T_D2 = 1.50, 2.62, 4.27, 5.42          # launch / touchdown in world time
# ---------------------------------------------------------------- footfalls: (foot, tau contact, tau lift, x, y, z)
Y = 0.075
STEPS = [
 ('L', -1.94, -1.79, -10.94, Y, ZA), ('R', -1.71, -1.56, -10.18, -Y, ZA), ('L', -1.48, -1.33, -9.42, Y, ZA), ('R', -1.25, -1.10, -8.66, -Y, ZA), ('L', -1.02, -.87, -7.90, Y, ZA), ('R', -.79, -.64, -7.14, -Y, ZA), ('L', -.56, -.41, -6.38, Y, ZA), ('R', -.33, -.18, -5.62, -Y, ZA),
 ('L', -.10, .05, -4.86, Y, ZA), ('R', .13, .28, -4.10, -Y, ZA), ('L', .36, .51, -3.34, Y, ZA), ('R', .59, .74, -2.58, -Y, ZA),
 ('L', .82, .97, -1.80, Y, ZA), ('R', 1.05, 1.21, -0.98, -Y, ZA), ('L', 1.29, T_L1, -0.17, Y*.6, ZA+LEDGE_A),
 ('R', T_D1-.01, 2.90, 5.12+XB, -Y*1.2, ZB), ('L', T_D1+.03, 2.80, 5.32+XB, Y*1.2, ZB), 
 ('L', 3.02, 3.18, 6.42+XB, Y, ZB), ('R', 3.25, 3.40, 7.18+XB, -Y, ZB), ('L', 3.48, 3.63, 7.96+XB, Y, ZB), ('R', 3.72, 3.88, 8.74+XB, -Y, ZB), ('L', 3.98, T_L2, 9.98+XB, Y*.6, ZB+PLINTH_B),
 ('L', T_D2, 99, 15.90+XC, Y*1.55, ZC), ('R', T_D2+.035, 99, 15.55+XC, -Y*2.1, ZC)]
SKID = Tr([(T_D2, 0.0), (T_D2+.12, .24), (T_D2+.28, .40), (T_D2+.50, .47), (T_D2+.62, .48), (99, .48)])
# last pose: after the slide the robot steps its feet together while it stands
END_FOOT = {'L': (np.array([0, -Y*.45]), 6.30, 6.62), 'R': (np.array([0.31, Y*.95]), 6.42, 6.78)}

def foot_plant(p, heading=0.0, bend=0.0):
    """ankle position and foot rotation while planted; bend<0 heel strike, >0 toe off"""
    piv = np.array([0.085, 0, -ANK]) if bend > 0 else np.array([-0.055, 0, -ANK])
    R = (Rz(heading)@Ry(bend))[:3, :3]
    base = np.array([p[0], p[1], p[2]+ANK])
    return base+Rz(heading)[:3, :3]@piv-R@piv, R

BEND = Tr([(0, -.26), (.14, 0), (.52, .02), (.80, .42), (1.0, .85)])
def stance(st, tau):
    foot, a, b, x, y, z = st
    u = np.clip((tau-a)/(b-a), 0, 1) if b < 90 else 0.3
    big = 1.12 if b in (T_L1, T_L2) else 1.0
    bend = BEND(u)*big
    if abs(a-T_D1) < .05: bend = Tr([(0, -.10), (.2, 0), (.75, .05), (1, .7)])(u)
    if b > 90:
        dx = SKID(tau); bend = Tr([(0, -.12), (.10, 0), (99, 0)])(tau-a)
        off, t0, t1 = END_FOOT[foot]; k = ss(tau, t0, t1); lift = 0.045*np.sin(np.pi*np.clip((tau-t0)/(t1-t0), 0, 1))
        rb = 0.0
        if foot == 'R':       # rear foot rests on its toes during the crouch
            rb = 0.62*ss(tau, T_D2+.02, T_D2+.14)*(1-ss(tau, 6.36, 6.60))
        hd = (.34 if foot == 'L' else -.52)*ss(tau, T_D2-.05, T_D2+.1)*(1-k*.62)
        p, R = foot_plant((x+dx+off[0]*k, y+off[1]*k, z), hd, bend+rb)
        return p+np.array([0, 0, lift]), R
    return foot_plant((x, y, z), 0.0, bend)

# ---------------------------------------------------------------- body track
COM = np.array([0.0, 0, 0.27])
def _ball(p0, p1, T, tau0, g):
    v = (np.array(p1)-np.array(p0))/T; v[2] += g*T/2
    return lambda tau: np.array(p0)+v*(tau-tau0)-np.array([0, 0, g/2*(tau-tau0)**2])
# pelvis pivot (tau, x, y, z) through ground phases; airborne phases are ballistic for the centre of mass
hz = 0.283
KX = Tr([(-2.3, -12.15), (-1.3, -8.85), (-.3, -5.55), (0, -4.56), (.23, -3.80), (.46, -3.04), (.69, -2.27), (.92, -1.48), (1.12, -0.80), (1.30, -.28), (1.40, -.09), (T_L1, .16)], 'p')
Z1 = Tr([(1.00, hz+.012), (1.09, hz-.042), (1.17, hz-.005), (1.27, LEDGE_A+hz-.075), (1.36, LEDGE_A+hz-.108), (1.42, LEDGE_A+hz-.110), (1.465, LEDGE_A+hz-.056), (T_L1, LEDGE_A+hz+.050)], 'p')
def bounce(tau, t_mid, Ts, A=.030): return -A*np.cos(2*np.pi*(tau-t_mid)/Ts)

PIT = Tr([(-.3, .26), (.9, .26), (1.12, .36), (1.34, .46), (T_L1, .30), (1.75, .12), (2.05, .05), (2.35, .06), (2.55, .16), (T_D1, .22), (2.73, .66), (2.88, .50), (3.05, .30), (3.6, .28), (3.95, .40), (4.12, .52), (T_L2, .24)], 'p')
ROLL = Tr([(1.2, 0), (1.45, .03), (1.75, -.13), (2.1, -.17), (2.4, -.06), (T_D1, .02), (2.8, .06), (3.0, 0), (4.0, 0), (T_L2, 0), (T_D2, 0), (T_D2+.12, .16), (6.10, .15), (6.7, 0), (8, 0)], 'p')
YAW = Tr([(1.2, 0), (1.5, .10), (1.9, -.10), (2.2, -.20), (T_D1, -.03), (2.9, .10), (3.1, 0), (4.0, 0), (T_L2, -.06), (T_D2, 0), (T_D2+.12, .30), (6.10, .28), (6.75, .10), (7.2, .06), (8, .06)], 'p')
# somersault angle of flight two, then the crouch and the rise
_u = np.linspace(0, 1, 201); _w = np.interp(_u, [0, .10, .26, .62, .80, 1.0], [.25, .75, 1.35, 1.35, .55, .16]); _w = np.cumsum(_w); _w = (_w-_w[0])/(_w[-1]-_w[0])
FLIP = lambda u: 0.24+(2*np.pi+0.16-0.24)*np.interp(u, _u, _w)
PIT2 = Tr([(T_D2, .16), (T_D2+.09, .84), (T_D2+.16, .92), (T_D2+.45, .88), (6.10, .84), (6.40, .52), (6.66, .06), (6.80, -.045), (6.98, .02), (8, .0)], 'p')
Z2 = Tr([(T_D2, .285), (T_D2+.06, .195), (T_D2+.13, .148), (T_D2+.28, .162), (T_D2+.5, .158), (6.10, .160), (6.36, .215), (6.62, .302), (6.76, .313), (6.92, .305), (8, .305)], 'p')
X2 = Tr([(T_D2, 0), (T_D2+.12, .20), (T_D2+.28, .33), (T_D2+.5, .39), (T_D2+.62, .40), (6.10, .40), (6.60, .545), (6.8, .575), (8, .58)], 'p')
root1 = np.array([KX(T_L1), 0, Z1(T_L1)]); R1 = euler(0, PIT(T_L1), 0)[:3, :3]
D1 = np.array([4.98+XB, 0, ZB+.292]); RD1 = euler(0, PIT(T_D1), 0)[:3, :3]
fl1 = _ball(root1+R1@COM, D1+RD1@COM, T_D1-T_L1, T_L1, G1)
L2 = np.array([10.24+XB, 0, ZB+PLINTH_B+hz+.05]); RL2 = euler(0, .24, 0)[:3, :3]
D2 = np.array([15.62+XC, 0, ZC+.285]); RD2 = euler(0, .16, 0)[:3, :3]
fl2 = _ball(L2+RL2@COM, D2+RD2@COM, T_D2-T_L2, T_L2, G2)
KX2 = Tr([(T_D1, 4.98), (2.72, 5.30), (2.88, 5.72), (3.05, 6.26), (3.33, 7.14), (3.56, 7.92), (3.80, 8.74), (3.98, 9.46), (4.10, 9.84), (T_L2, 10.24)], 'p')
Z3 = Tr([(T_D1, .292), (2.67, .225), (2.735, .180), (2.80, .196), (2.90, .262), (2.98, .290), (3.09, hz-.030), (3.215, hz+.026), (3.325, hz-.030), (3.44, hz+.026), (3.555, hz-.030), (3.675, hz+.026), (3.785, hz-.030), (3.88, hz+.078), (3.98, PLINTH_B+hz-.092), (4.09, PLINTH_B+hz-.116), (4.18, PLINTH_B+hz-.114), (4.232, PLINTH_B+hz-.056), (T_L2, PLINTH_B+hz+.050)], 'p')

def body(tau):
    if tau < T_L1:
        x = KX(tau); z = Z1(tau) if tau > 1.0 else hz+bounce(tau, .205-.23, .23)*(1-ss(tau, .9, 1.0))+ss(tau, .9, 1.0)*(.012)
        ph = np.sin(2*np.pi*(tau-.13)/.46); k = 1-ss(tau, 1.0, 1.3)
        return np.array([x, -.012*ph*k, ZA+z]), euler(YAW(tau)+.13*ph*k, PIT(tau), ROLL(tau)-.05*ph*k)[:3, :3]
    if tau < T_D1:
        R = euler(YAW(tau), PIT(tau), ROLL(tau))[:3, :3]
        return fl1(tau)-R@COM, R
    if tau < T_L2:
        ph = np.sin(2*np.pi*(tau-3.25)/.46); k = ss(tau, 2.9, 3.1)*(1-ss(tau, 3.8, 4.0))
        return np.array([KX2(tau)+XB, -.012*ph*k, ZB+Z3(tau)]), euler(YAW(tau)+.13*ph*k, PIT(tau), ROLL(tau)-.05*ph*k)[:3, :3]
    if tau < T_D2:
        u = (tau-T_L2)/(T_D2-T_L2)
        R = euler(YAW(tau), FLIP(u), 0.10*np.sin(np.pi*u))[:3, :3]
        return fl2(tau)-R@COM, R
    br = 0.0035*np.sin((tau-6.8)*2*np.pi/1.5)*ss(tau, 6.8, 7.2)      # idle breathing
    return np.array([D2[0]+X2(tau), .0+.02*ss(tau, T_D2, T_D2+.2)*(1-ss(tau, 6.3, 6.7)), ZC+Z2(tau)+br]), euler(YAW(tau), PIT2(tau), ROLL(tau))[:3, :3]

# ---------------------------------------------------------------- airborne limb poses in torso space
F1 = {'L': Tr([(0, (-.185, .070, -.262)), (.12, (-.205, .080, -.185)), (.32, (-.165, .092, -.150)), (.55, (-.085, .098, -.168)), (.78, (.060, .095, -.232)), (1, (.085, .092, -.262))], 'p'),
      'R': Tr([(0, (.085, -.080, -.165)), (.12, (.120, -.090, -.140)), (.32, (.100, -.100, -.150)), (.55, (.050, -.102, -.178)), (.78, (.040, -.098, -.245)), (1, (.030, -.092, -.272))], 'p')}
F2 = {'L': Tr([(0, (-.170, .060, -.268)), (.14, (-.02, .080, -.200)), (.30, (.105, .078, -.105)), (.58, (.105, .080, -.105)), (.78, (.095, .100, -.205)), (1, (.075, .116, -.262))], 'p'),
      'R': Tr([(0, (.070, -.080, -.190)), (.14, (.095, -.080, -.130)), (.30, (.110, -.078, -.100)), (.58, (.105, -.080, -.105)), (.78, (.030, -.120, -.215)), (1, (-.070, -.150, -.245))], 'p')}
FP1 = {'L': Tr([(0, .95), (.15, 1.15), (.4, .95), (.62, .60), (.85, -.10), (1, -.16)]), 'R': Tr([(0, .15), (.2, .10), (.45, .35), (.7, .30), (.9, -.06), (1, -.12)])}
FP2 = {'L': Tr([(0, 1.0), (.2, .6), (.35, .30), (.6, .30), (.85, 0), (1, -.12)]), 'R': Tr([(0, .3), (.2, .35), (.35, .30), (.6, .30), (.85, .15), (1, .10)])}
def world_foot(R, root, loc, pitch, yaw=0.0):
    return root+R@np.asarray(loc), R@euler(yaw, pitch, 0)[:3, :3]
def swing(a, b, tau):
    """foot travels from lift-off of step a to contact of step b"""
    u = np.clip((tau-a[2])/(b[1]-a[2]), 0, 1)
    p0, R0 = stance(a, a[2]); p1, R1_ = stance(b, b[1])
    e = s5(u)*.55+u*.45
    p = p0+(p1-p0)*e
    lift = .125 if abs(b[5]-a[5]) < .1 else .115
    p = p+np.array([-.035*np.sin(np.pi*u)*(1-u), 0, lift*np.sin(np.pi*u**.80)])
    y = np.array([[u, 0]]);
    pit = np.interp(u, [0, .18, .45, .75, 1], [.85, 1.10, .62, -.05, -.26])
    return p, euler(0, pit, 0)[:3, :3]
def feet(tau, root, R):
    out = {}
    for s in 'LR':
        st = [q for q in STEPS if q[0] == s]
        cur = next((q for q in st if q[1] <= tau <= q[2]), None)
        if cur is not None: out[s] = stance(cur, tau); continue
        if tau < st[0][1]: out[s] = stance(st[0], st[0][1]); continue
        prev = [q for q in st if q[2] < tau][-1]; nxt = next(q for q in st if q[1] > tau)
        if T_L1-.35 < tau < T_D1+.04 and nxt[1] > T_D1-.1:
            u = (tau-T_L1)/(T_D1-T_L1)
            p, FR = world_foot(R, root, F1[s](max(u, 0)), FP1[s](max(u, 0)))
        elif T_L2-.5 < tau < T_D2+.04 and nxt[1] > T_D2-.1:
            u = (tau-T_L2)/(T_D2-T_L2)
            p, FR = world_foot(R, root, F2[s](max(u, 0)), FP2[s](max(u, 0)), 0.0)
        else: out[s] = swing(prev, nxt, tau); continue
        # blend out of the last plant and into the next one
        a = ss(tau, prev[2], prev[2]+.10); q, QR = stance(prev, prev[2])
        if a < 1:
            q = q+(root-body(prev[2])[0]); p = q*(1-a)+p*a; FR = _slerp(QR, FR, a)
        b = ss(tau, nxt[1]-.07, nxt[1])
        if b > 0: q, QR = stance(nxt, nxt[1]); p = p*(1-b)+q*b; FR = _slerp(FR, QR, b)
        out[s] = (p, FR)
    return out
from scipy.spatial.transform import Rotation as Rn, Slerp
def _slerp(A, B, u): return Slerp([0, 1], Rn.from_matrix(np.stack([A, B])))(np.clip(u, 0, 1)).as_matrix()

# hands in torso space (left hand; right is mirrored unless given)
def H(x, y, z): return (x, y, z)
HL = Tr([(1.05, H(.13, .22, .13)), (1.25, H(-.10, .27, .06)), (1.38, H(-.13, .28, .08)), (T_L1, H(.10, .27, .30)), (1.68, H(.02, .375, .300)), (2.0, H(-.05, .398, .262)), (2.30, H(-.02, .392, .250)), (2.52, H(.08, .345, .290)),
         (T_D1, H(.12, .31, .30)), (2.73, H(-.05, .335, .10)), (2.90, H(-.09, .30, .10)), (3.10, H(.06, .24, .12))], 'p')
HR = Tr([(1.05, H(-.09, -.24, .07)), (1.25, H(-.11, -.27, .07)), (1.38, H(-.13, -.28, .08)), (T_L1, H(.12, -.26, .27)), (1.68, H(.00, -.385, .262)), (2.0, H(-.05, -.398, .232)), (2.30, H(-.03, -.392, .240)), (2.52, H(.08, -.345, .280)),
         (T_D1, H(.12, -.31, .29)), (2.73, H(-.02, -.335, .11)), (2.90, H(.02, -.30, .10)), (3.10, H(.06, -.24, .12))], 'p')
HL2 = Tr([(3.72, H(.12, .23, .13)), (3.98, H(-.12, .27, .06)), (4.10, H(-.13, .28, .09)), (T_L2, H(.13, .25, .34)), (4.42, H(.16, .22, .26)), (4.60, H(.165, .150, .02)), (4.96, H(.165, .150, .02)), (5.16, H(.08, .31, .20)), (5.32, H(.02, .36, .28)),
          (T_D2, H(-.02, .36, .30)), (T_D2+.12, H(-.13, .33, .33)), (T_D2+.45, H(-.12, .325, .315)), (6.10, H(-.11, .32, .30)), (6.45, H(.00, .27, .08)), (6.72, H(.045, .238, .000)), (6.95, H(.030, .236, .012)), (8, H(.032, .236, .012))], 'p')
HR2 = Tr([(3.72, H(-.10, -.24, .07)), (3.98, H(-.12, -.27, .06)), (4.10, H(-.13, -.28, .09)), (T_L2, H(.13, -.25, .34)), (4.42, H(.16, -.22, .26)), (4.60, H(.165, -.150, .02)), (4.96, H(.165, -.150, .02)), (5.16, H(.09, -.30, .12)), (5.32, H(.12, -.24, .06)),
          (T_D2, H(.15, -.21, .04)), (T_D2+.12, H(.196, -.170, .066)), (T_D2+.45, H(.190, -.170, .070)), (6.10, H(.186, -.170, .070)), (6.45, H(.10, -.235, .02)), (6.72, H(.045, -.238, .000)), (6.95, H(.030, -.236, .012)), (8, H(.032, -.236, .012))], 'p')
def hands(tau):
    def run(tau, t0): 
        c = np.sin(2*np.pi*(tau-t0)/.46)
        return np.array([.035+.120*c, .235-.02*c, .085+.055*max(c, -.5)]), np.array([.035-.120*c, -.235-.02*c, .085+.055*max(-c, -.5)])
    if tau < 1.05:
        a, b = run(tau, .13+.02); k = ss(tau, .92, 1.05); return {'L': a*(1-k)+HL(1.05)*k, 'R': b*(1-k)+HR(1.05)*k}
    if tau < 2.90: return {'L': HL(tau), 'R': HR(tau)}
    if tau < 3.72:
        a, b = run(tau, 3.25+.02); k = ss(tau, 2.90, 3.12)*(1-ss(tau, 3.58, 3.72)); q = 1 if tau > 3.4 else 0
        return {'L': (HL2(3.72) if q else HL(tau))*(1-k)+a*k, 'R': (HR2(3.72) if q else HR(tau))*(1-k)+b*k}
    return {'L': HL2(tau), 'R': HR2(tau)}

# head: yaw/pitch/roll relative to the torso
HY = Tr([(0, .10), (.7, .05), (1.2, 0), (T_L1, -.05), (1.68, -.35), (1.88, -.72), (2.20, -.80), (2.42, -.42), (2.58, 0), (2.9, 0), (3.3, .22), (3.8, .10), (4.2, 0), (5.2, 0), (T_D2, 0), (6.02, -.10), (6.22, -.24), (6.62, -.10), (6.86, .16), (7.06, .24), (7.30, .20), (8, .20)])
HP = Tr([(0, -.20), (.9, -.20), (1.15, -.20), (1.36, -.32), (T_L1, -.40), (1.75, -.20), (2.0, .06), (2.22, .10), (2.45, .18), (T_D1, .10), (2.74, -.34), (2.9, -.36), (3.1, -.22), (3.8, -.24), (4.1, -.34), (T_L2, -.10), (4.5, .34), (4.96, .30), (5.2, .10),
         (T_D2, .02), (T_D2+.12, .10), (T_D2+.40, .06), (5.98, .02), (6.18, -.56), (6.40, -.44), (6.70, -.12), (6.90, -.10), (7.1, -.06), (8, -.06)])
HRo = Tr([(0, 0), (1.4, 0), (1.8, .10), (2.2, .16), (2.5, 0), (3, 0), (T_D2, 0), (6.0, 0), (6.7, 0), (6.95, -.05), (7.14, .17), (7.35, .145), (8, .145)])
NK = Tr([(1.2, 0), (1.36, -.012), (T_L1, .010), (1.9, .006), (T_D1, .006), (2.72, -.016), (2.85, .006), (3, 0), (4.1, -.012), (T_L2, .008), (5.3, .004), (T_D2+.08, -.018), (T_D2+.25, .004), (6.1, 0), (6.7, .006), (6.9, 0), (8, 0)])
STR = Tr([(1.0, 1), (1.36, .95), (T_L1, 1.05), (1.7, 1.02), (2.0, 1.0), (2.55, 1.02), (T_D1, 1.03), (2.73, .93), (2.92, 1.02), (3.05, 1), (3.9, 1), (4.09, .95), (T_L2, 1.05), (4.5, 1.0), (5.35, 1.02), (T_D2+.10, .93), (T_D2+.30, 1.0), (6.1, .99), (6.68, 1.02), (6.9, 1), (8, 1)])
# eyes
EO = Tr([(0, 1), (.62, 1), (.68, .08), (.72, .08), (.82, 1), (1.2, .92), (T_L1, .95), (1.66, 1.0), (2.14, 1.0), (2.165, .08), (2.18, .08), (2.21, 1.0), (T_D1, .9), (2.72, .45), (2.85, .9), (3.0, 1), (3.55, 1), (3.61, .08), (3.66, .08), (3.76, 1), (4.3, .9), (4.6, .55), (5.0, .55), (5.3, .9), (T_D2, .8), (T_D2+.1, .35), (T_D2+.3, .55),
         (5.98, .60), (6.08, .10), (6.14, .10), (6.26, 1.05), (6.45, 1.0), (6.88, 1.0), (6.94, .08), (6.99, .08), (7.0, 1), (8, 1)])
EH = Tr([(0, 0), (6.955, 0), (6.975, 1), (8, 1)]); EW = Tr([(0, 1), (T_L1, 1), (1.85, 1.10), (2.4, 1.10), (T_D1, 1), (6.1, 1), (6.3, 1.06), (6.8, 1.0), (8, 1.0)])
EX = Tr([(0, 0), (1.5, 0), (1.7, -.012), (2.05, -.014), (2.30, .006), (2.5, 0), (6.15, 0), (6.35, -.012), (6.62, -.008), (6.8, .010), (8, .008)]); EZ = Tr([(0, 0), (1.2, .003), (1.9, 0), (2.25, -.010), (2.5, -.010), (T_D1, 0), (6.2, .008), (6.7, .004), (8, 0)])
SQ = Tr([(0, .12), (1.0, .2), (1.4, .75), (1.62, .1), (2.4, 0), (T_D1, .5), (2.8, .5), (3.1, .1), (3.9, .5), (4.3, .7), (5.2, .4), (T_D2, .8), (6.05, .8), (6.25, 0), (8, 0)])
def pose(tau):
    root, R = body(tau); ft = feet(tau, root, R); h = hands(tau)
    # let the head float: cancel part of the fast torso pitch while running
    P = dict(root=root, R=R, head=(HY(tau), HP(tau), HRo(tau)), foot=ft, hand=h, neck=NK(tau), stretch=STR(tau))
    if T_L2 < tau < T_D2: pass
    P['eyes'] = dict(open=max(EO(tau), .05), gx=EX(tau), gz=EZ(tau), happy=EH(tau), wide=EW(tau), squint=SQ(tau))
    return P
