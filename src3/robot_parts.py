"""Robot parts as signed distance fields. x forward, y left, z up, metres.
Every part is modelled around the joint it hangs from."""
import numpy as np, sys, os, time
sys.path.insert(0, os.path.dirname(__file__))
from sdf import *

HC = 0.172                      # head centre above the neck joint
HA, HB, HCz, HN = 0.168, 0.212, 0.152, 2.9
def head_base(x, y, z, off=0.0):
    zz = z-HC
    s = 1.0+0.055*np.clip(-zz/HCz, -1, 1)
    return superell(x/s, y/s, zz, HA, HB, HCz, HN)-off
def visor2(y, z, o=0.0): return rrect(y, z-(HC-0.004), 0.160+o, 0.090+o, 0.076+o)

def head_shell(x, y, z):
    d = head_base(x, y, z)
    v = visor2(y, z)
    # raised lip that frames the visor
    lip = np.maximum(np.maximum(np.abs(v-0.0085)-0.0085, head_base(x, y, z, 0.0055)), -(x-0.02))
    d = smin(d, lip, 0.006)
    d = smax(d, -np.maximum(v, -(x-0.01)), 0.004)
    d = np.where(x < 0.02, groove(d, x+0.040, 0.0016, 0.0045), d)
    # top hatch
    h2 = rrect(x+0.095, y, 0.034, 0.075, 0.016)
    top = np.where(z > HC+0.04, h2, 1.0)
    d = groove(d, top, 0.0012, 0.0035)
    for sx in (-0.118, -0.072):
        for sy in (-0.062, 0.062):
            d = np.where(z > HC+0.04, smax(d, -np.maximum(L(x-sx, y-sy)-0.0042, -(d+0.0022)), 0.001), d)
    # vent slots on the back
    for i in range(5):
        s = ext(rrect(y, z-(HC-0.050+i*0.017), 0.052-abs(i-2)*0.004, 0.0042, 0.0040), x+0.16, 0.035)
        d = smax(d, -s, 0.002)
    # ear sockets
    d = smin(d, cyl(x, z-HC, np.abs(y)-0.196, 0.067, 0.020, 0.008), 0.010)
    d = smax(d, -cyl(x, z-HC, np.abs(y)-0.222, 0.0575, 0.012, 0.002), 0.002)
    # neck opening
    d = smax(d, -cyl(x, y, z, 0.062, 0.035, 0.004), 0.006)
    return d
def head_inner(x, y, z):
    d = head_base(x, y, z, -0.017)
    d = np.minimum(d, np.maximum(head_base(x, y, z, -0.0035), np.maximum(np.abs(visor2(y, z)+0.0035)-0.0040, -(x-0.03))))
    return d
def head_visor(x, y, z):
    d = smax(head_base(x, y, z, -0.0050), visor2(y, z, -0.0055), 0.006)
    return np.maximum(d, -(x-0.03))
def ear_ring(x, y, z):
    yy = np.abs(y)-0.2245
    return ext(np.abs(L(x, z-HC)-0.0485)-0.0070, yy, 0.0105, 0.0035)
def ear_glow(x, y, z):
    return ext(np.abs(L(x, z-HC)-0.0375)-0.0030, np.abs(y)-0.2195, 0.0100, 0.0020)
def ear_hub(x, y, z):
    yy = np.abs(y)-0.2195
    zz = z-HC
    d = cyl(x, zz, yy, 0.0325, 0.0120, 0.004)
    a = np.arctan2(zz, x); r = L(x, zz)
    for k in range(3):
        an = k*2*np.pi/3+0.5
        d = smax(d, -cyl(x-0.021*np.cos(an), zz-0.021*np.sin(an), yy-0.012, 0.0045, 0.004), 0.001)
    hexa = np.maximum(np.abs(x)*0.8660+np.abs(zz)*0.5, np.abs(zz))-0.0095
    d = smin(d, ext(hexa, yy-0.012, 0.0055, 0.001), 0.001)
    d = np.minimum(d, ext(L(x, zz)-0.056, np.abs(y)-0.205, 0.008))
    return d
def ant_base(x, y, z):
    x = x+0.035; y = y-0.112; z = z-(HC+0.133)
    d = cyl(x, y, z, 0.0190, 0.012, 0.004)
    d = smin(d, cone(x, y, z, 0.0135, 0.0075, 0.008, 0.034, 0.002), 0.004)
    for i in range(3): d = smax(d, -torus(x, y, z-(0.015+i*0.006), 0.0125-i*0.0014, 0.0014), 0.001)
    return d

TC = 0.150
def torso_base(x, y, z, off=0.0):
    zz = z-TC
    s = 1.0+0.10*np.clip(zz/0.14, -1, 1)
    return superell(x/s, y/s, zz, 0.122, 0.150, 0.142, 2.7)-off
def chest2(y, z, o=0.0): return rrect(y, z-(TC+0.018), 0.082+o, 0.056+o, 0.024+o)
def torso_shell(x, y, z):
    d = torso_base(x, y, z)
    d = groove(d, z-(TC-0.064), 0.0016, 0.0045)
    d = np.where(np.abs(y) > 0.09, groove(d, np.where(z > TC-0.064, x, 1.0), 0.0014, 0.0040), d)
    c = chest2(y, z)
    d = smax(d, -np.maximum(np.maximum(c, -(x-0.02)), -torso_base(x, y, z, -0.009)), 0.003)
    # sockets
    d = smax(d, -cyl(x, y, z-(TC+0.142), 0.066, 0.020, 0.004), 0.006)
    d = smax(d, -cyl(x, z-0.222, np.abs(y)-0.150, 0.041, 0.030, 0.003), 0.005)
    d = smax(d, -cyl(x, y, z, 0.082, 0.024, 0.004), 0.006)
    for sy in (-1, 1):
        for zz_ in (TC-0.085,):
            d = np.where(x > 0, smax(d, -np.maximum(L(y-sy*0.060, z-zz_)-0.0045, -(d+0.0025)), 0.001), d)
    return d
def torso_inner(x, y, z):
    d = torso_base(x, y, z, -0.012)
    d = np.minimum(d, cyl(x, y, z-(TC+0.128), 0.064, 0.016, 0.004))
    d = np.minimum(d, smin(cyl(x, y, z-0.012, 0.078, 0.022, 0.010), rbox(x, y, z+0.004, 0.050, 0.070, 0.030, 0.020), 0.01))
    return d
def chest_plate(x, y, z):
    c = chest2(y, z, -0.0035)
    d = smax(torso_base(x, y, z, 0.0035), c, 0.007)
    d = np.maximum(d, -(x-0.03))
    d = smax(d, -np.maximum(L(y-0.028, z-(TC+0.018))-0.0330, -(x-0.06)), 0.003)
    for i in range(4):
        s = np.maximum(rrect(y+0.043, z-(TC-0.008+i*0.0125), 0.021, 0.0030, 0.0028), -torso_base(x, y, z, -0.006))
        d = smax(d, -s, 0.0012)
    return d
def core_ring(x, y, z):
    r = L(y-0.028, z-(TC+0.018))
    d = ext(np.abs(r-0.0270)-0.0050, torso_base(x, y, z, -0.004), 0.0095, 0.0030)
    return np.maximum(d, -(x-0.04))
def core_glow(x, y, z):
    r = L(y-0.028, z-(TC+0.018))
    d = smax(torso_base(x, y, z, 0.0005)-(0.0042*np.clip(1-(r/0.022)**2, 0, 1)), r-0.0222, 0.002)
    return np.maximum(d, -(x-0.04))
def collar(x, y, z):
    d = torus(x, y, z-(TC+0.146), 0.066, 0.0100)
    r = L(x, y); h = z-(TC+0.165)
    neck = ext(r-(0.043+0.0045*np.cos(h*2*np.pi/0.0125)), h, 0.042, 0.002)*0.6
    return np.minimum(d, neck)
def pack(x, y, z):
    xx = x+0.142; zz = z-(TC+0.022)
    d = rbox(xx, y, zz, 0.050, 0.098, 0.086, 0.026)
    d = groove(d, xx-0.006, 0.0015, 0.004)
    lid = rrect(y, zz-0.022, 0.066, 0.038, 0.016)
    d = np.where(xx < -0.02, groove(d, lid, 0.0014, 0.004), d)
    for i in range(3):
        s = np.maximum(rrect(y, zz+0.040+i*0.0125, 0.050, 0.0034, 0.0032), xx+0.036)
        d = smax(d, -s, 0.0015)
    bar = np.maximum(rrect(y, zz-0.024, 0.045, 0.0085, 0.0080), xx+0.042)
    d = smax(d, -bar, 0.0015)
    return d
def pack_glow(x, y, z):
    xx = x+0.142; zz = z-(TC+0.022)
    return np.maximum(ext(rrect(y, zz-0.024, 0.0435, 0.0070, 0.0068), xx+0.0445, 0.0045, 0.0015), xx+0.030)
def pack_tanks(x, y, z):
    xx = x+0.137; yy = np.abs(y)-0.112; zz = z-(TC+0.005)
    d = capsule(xx, yy, zz, (0, 0, -0.040), (0, 0, 0.046), 0.0230)
    d = smin(d, cyl(xx, yy, zz-0.074, 0.0085, 0.010, 0.002), 0.004)
    for h in (-0.030, 0.034): d = smin(d, torus(xx, yy, zz-h, 0.0225, 0.0032), 0.001)
    return d

def shoulder(x, y, z):
    d = sph(x, y, z, 0.0435)
    d = groove(d, y+0.012, 0.0014, 0.0035)
    d = smax(d, -cyl(x, z, y-0.0435, 0.0115, 0.006, 0.001), 0.002)
    return d
def upper_arm(x, y, z):       # hangs along -z
    h = z+0.062
    r = 0.0215+0.0032*np.cos(h*2*np.pi/0.0130)
    d = ext(L(x, y)-r, h, 0.052, 0.002)*0.7
    return np.minimum(d, sph(x, y, z+0.122, 0.0275))
def forearm(x, y, z):
    d = cone(x, y, -z, 0.0310, 0.0455, 0.006, 0.106, 0.010)
    d = smax(d, -cyl(x, y, z+0.108, 0.0345, 0.014, 0.002), 0.003)
    d = groove(d, z+0.030, 0.0014, 0.0035)
    p2 = rrect(z+0.065, x, 0.020, 0.012, 0.006)
    d = np.where(y > 0, groove(d, p2, 0.0011, 0.0028), d)
    return d
def cuff(x, y, z):
    return ext(np.abs(L(x, y)-0.0430)-0.0062, z+0.1035, 0.0085, 0.0040)
def hand(x, y, z):            # palm + three fingers + thumb, fingers point -z
    d = smin(sph(x, y, z+0.004, 0.0265), cyl(x, y, z-0.012, 0.0215, 0.014, 0.004), 0.006)
    d = smin(d, rbox(x-0.002, y, z+0.024, 0.0190, 0.0290, 0.0200, 0.013), 0.012)
    for i, a in enumerate((-0.021, 0.0, 0.021)):
        kn = (0.008, a*1.10, -0.046)
        d = smin(d, capsule(x, y, z, (0.002, a, -0.034), kn, 0.0098), 0.004)
        d = smin(d, capsule(x, y, z, kn, (0.024, a*1.10, -0.064), 0.0092), 0.002)
    d = smin(d, capsule(x, y, z, (0.012, -0.0, -0.014), (0.036, -0.004, -0.030), 0.0095), 0.005)
    return d

def hip(x, y, z): return sph(x, y, z, 0.040)
def thigh(x, y, z):
    d = cyl(x, y, z+0.055, 0.0235, 0.052, 0.003)
    d = np.minimum(d, cyl(x, y, z+0.080, 0.0270, 0.014, 0.003))
    d = np.minimum(d, cyl(x+0.026, y, z+0.060, 0.0075, 0.044, 0.002))
    d = np.minimum(d, sph(x, y, z+0.120, 0.0300))
    d = np.minimum(d, cyl(x, z+0.120, y, 0.0215, 0.0400, 0.003))
    return d
def thigh_guard(x, y, z):
    d = cone(x, y, -z, 0.0440, 0.0350, 0.006, 0.064, 0.008)
    d = smax(d, -cyl(x, y, z+0.036, 0.0265, 0.06), 0.003)
    return groove(d, z+0.046, 0.0013, 0.0030)
def shin(x, y, z):
    s = L(x*0.96+0.002, y)
    d = cone(x*0.94, y, -z, 0.0370, 0.0590, 0.012, 0.110, 0.012)
    d = smax(d, -cyl(x, y, z+0.004, 0.0295, 0.030, 0.003), 0.004)
    d = smax(d, -cyl(x, y, z+0.115, 0.0445, 0.018, 0.003), 0.004)
    d = groove(d, z+0.088, 0.0014, 0.0035)
    p2 = rrect(y, z+0.052, 0.015, 0.018, 0.007)
    d = np.where(x < 0, groove(d, p2, 0.0011, 0.0030), d)
    return d
def knee_cap(x, y, z):
    d = superell(x-0.028, y, z+0.004, 0.0165, 0.0310, 0.0340, 2.6)
    return groove(d, z+0.004, 0.0012, 0.0025)
def boot(x, y, z):            # ankle joint at origin, sole at z=-0.075
    bx = x-0.026
    d = superell(bx*1.0, y*(1.0-0.55*np.clip(bx, -0.1, 0.1)), z+0.0260, 0.1130, 0.0660, 0.0520, 2.8)
    d = np.maximum(d, -(z+0.0555))
    d = smin(d, cone(x, y, z, 0.0600, 0.0500, -0.030, 0.026, 0.008), 0.020)
    d = smax(d, -cyl(x, y, z-0.028, 0.0400, 0.012, 0.003), 0.004)
    d = groove(d, bx-0.052, 0.0015, 0.0040)
    d = np.where(x < 0.02, groove(d, z+0.026, 0.0013, 0.0030), d)
    return d
def boot_toe(x, y, z):
    bx = x-0.026
    d = superell(bx, y*(1.0-0.55*np.clip(bx, -0.1, 0.1)), z+0.0260, 0.1160, 0.0690, 0.0545, 2.8)
    d = np.maximum(d, -(z+0.0545))
    return smax(d, -(bx-0.0545), 0.006)
def boot_sole(x, y, z):
    bx = x-0.026
    r2 = superell(bx, y*(1.0-0.55*np.clip(bx, -0.1, 0.1)), z*0, 0.1180, 0.0710, 1.0, 3.0)
    d = ext(r2, z+0.0640, 0.0110, 0.0045)
    tread = np.abs(((bx+0.5) % 0.024)-0.012)-0.0040
    d = smax(d, -np.maximum(tread, z+0.0690), 0.0015)
    return d
def ankle(x, y, z):
    r = L(x, y); h = z-0.006
    return np.minimum(ext(r-(0.036+0.003*np.cos(h*2*np.pi/0.012)), h, 0.036, 0.002)*0.7, sph(x, y, z, 0.030))

# name: (fn, lo, hi, voxel, material)
PARTS = {
 'head_shell': (head_shell, (-.19,-.25,.00), (.20,.25,.345), .0020, 'paint'),
 'head_inner': (head_inner, (-.17,-.21,.01), (.19,.21,.330), .0026, 'dark'),
 'head_visor': (head_visor, (.00,-.18,.06), (.19,.18,.280), .0020, 'visor'),
 'ear_ring': (ear_ring, (-.07,-.245,.10), (.07,.245,.245), .0014, 'orange'),
 'ear_glow': (ear_glow, (-.06,-.240,.12), (.06,.240,.225), .0014, 'glow_eye'),
 'ear_hub': (ear_hub, (-.07,-.245,.10), (.07,.245,.245), .0014, 'metal'),
 'ant_base': (ant_base, (-.07,.08,.28), (.00,.15,.36), .0009, 'dark'),
 'torso_shell': (torso_shell, (-.15,-.18,-.01), (.15,.18,.310), .0019, 'paint'),
 'torso_inner': (torso_inner, (-.13,-.16,-.05), (.14,.16,.305), .0026, 'dark'),
 'chest_plate': (chest_plate, (.02,-.10,.09), (.15,.10,.245), .0013, 'cream'),
 'core_ring': (core_ring, (.03,-.02,.11), (.16,.08,.225), .0011, 'metal'),
 'core_glow': (core_glow, (.03,-.02,.12), (.16,.07,.215), .0011, 'glow_core'),
 'collar': (collar, (-.09,-.09,.26), (.09,.09,.370), .0014, 'rubber'),
 'pack': (pack, (-.21,-.115,.07), (-.07,.115,.275), .0016, 'cream'),
 'pack_glow': (pack_glow, (-.21,-.06,.17), (-.16,.06,.220), .0010, 'glow_pack'),
 'pack_tanks': (pack_tanks, (-.18,-.15,.07), (-.09,.15,.250), .0015, 'metal'),
 'shoulder': (shoulder, (-.05,-.05,-.05), (.05,.05,.050), .0012, 'paint'),
 'upper_arm': (upper_arm, (-.04,-.04,-.155), (.04,.04,.000), .0013, 'rubber'),
 'forearm': (forearm, (-.06,-.06,-.125), (.06,.06,.005), .0013, 'paint'),
 'cuff': (cuff, (-.06,-.06,-.120), (.06,.06,-.085), .0011, 'orange'),
 'hand': (hand, (-.05,-.05,-.085), (.06,.05,.035), .0011, 'rubber'),
 'hip': (hip, (-.05,-.05,-.05), (.05,.05,.050), .0014, 'metal'),
 'thigh': (thigh, (-.05,-.05,-.160), (.04,.05,.010), .0013, 'metal'),
 'thigh_guard': (thigh_guard, (-.06,-.06,-.075), (.06,.06,.005), .0013, 'paint'),
 'shin': (shin, (-.08,-.08,-.120), (.08,.08,.000), .0014, 'paint'),
 'knee_cap': (knee_cap, (.00,-.04,-.05), (.055,.04,.040), .0011, 'cream'),
 'boot': (boot, (-.10,-.09,-.070), (.16,.09,.040), .0016, 'paint'),
 'boot_toe': (boot_toe, (.06,-.09,-.070), (.16,.09,.040), .0014, 'cream'),
 'boot_sole': (boot_sole, (-.11,-.09,-.080), (.16,.09,-.045), .0014, 'rubber'),
 'ankle': (ankle, (-.05,-.05,-.05), (.05,.05,.060), .0014, 'rubber'),
}
def build(names=None, out='cache/robot'):
    os.makedirs(out, exist_ok=True)
    for n in (names or PARTS):
        fn, lo, hi, vox, m = PARTS[n]
        t = time.time(); M = mesh(fn, lo, hi, vox)
        np.savez(f'{out}/{n}.npz', **M)
        print(f"{n:12s} v={len(M['v']):7d} f={len(M['f']):7d} {time.time()-t:.1f}s", flush=True)
if __name__ == '__main__': build(sys.argv[1:] or None)
