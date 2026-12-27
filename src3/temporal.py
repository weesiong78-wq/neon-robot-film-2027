"""Calms the low-frequency shimmer that per-frame denoising leaves behind: broad tones are averaged with the
motion-compensated neighbours wherever they agree, fine detail always comes from the frame itself."""
import numpy as np, cv2, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import exrio
def lum8(I): x = I@np.array([.2126, .7152, .0722], np.float32)*1.55; return (255*np.clip(x/(1+x), 0, 1)**(1/2.2)).astype(np.uint8)
_dis = None
def flow(a, b):
    """where each pixel of a sits in b, estimated at half size"""
    global _dis
    if _dis is None: _dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    h, w = a.shape; s = lambda i: cv2.resize(i, (w//2, h//2), interpolation=cv2.INTER_AREA); return cv2.resize(_dis.calc(s(a), s(b), None), (w, h), interpolation=cv2.INTER_LINEAR)*2
def warp(I, f): h, w = f.shape[:2]; y, x = np.mgrid[0:h, 0:w].astype(np.float32); return cv2.remap(I, x+f[..., 0], y+f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(-9, -9, -9))
def stabilise(I, nb, sigma=4.0, tol=.075):
    """I: frame, nb: neighbouring frames (linear RGB)"""
    G = lambda z: cv2.GaussianBlur(z, (0, 0), sigma); L = np.log(I+.02); a = lum8(I); S = np.zeros_like(L); W = np.zeros((*a.shape, 1), np.float32); lo = G(L)
    for J in nb:
        b = lum8(J); f, r = flow(a, b), flow(b, a); m = (np.linalg.norm(f+warp(r, f)[..., :2], axis=-1) < 1.2+.04*np.linalg.norm(f, axis=-1)).astype(np.float32); K = warp(np.log(J+.02), f); m *= K[..., 0] > -8; mm = G(m)[..., None]; d = G(np.where(m[..., None] > 0, K-L, 0)*1.0)/np.maximum(mm, .2); w = np.exp(-(np.abs(d).max(-1, keepdims=True)/tol)**2)*np.clip((mm-.35)/.4, 0, 1); S += d*w; W += w
    return np.maximum(np.exp(L+S/(1+W))-.02, 0)
if __name__ == '__main__':
    src, fs = sys.argv[1], list(map(int, sys.argv[2:])); R = {f: np.clip(np.nan_to_num(exrio.read(f'{src}/f{f:03d}.exr')['Combined'][..., :3]), 0, 60) for f in fs}; import time
    def shimmer(A, B):
        a, b = lum8(A), lum8(B); f, r = flow(a, b), flow(b, a); m = np.linalg.norm(f+warp(r, f)[..., :2], axis=-1) < 1; x, y = [cv2.GaussianBlur(np.log(q+.02), (0, 0), 4) for q in (A, warp(B, f).clip(0))]; d = np.abs(x-y).max(-1); m &= d < .25; return float(np.sqrt((d[m]**2).mean())), float(m.mean())
    print('before', [round(shimmer(R[a], R[b])[0], 4) for a, b in zip(fs[:-1], fs[1:])], 'coverage', round(shimmer(R[fs[0]], R[fs[1]])[1], 2)); t = time.time()
    Q = {f: stabilise(R[f], [R[n] for n in (f-2, f-1, f+1, f+2) if n in R]) for f in fs}; print('per frame s', round((time.time()-t)/len(fs), 1)); print('after ', [round(shimmer(Q[a], Q[b])[0], 4) for a, b in zip(fs[:-1], fs[1:])])
    for f in (fs[len(fs)//2],): np.save('/tmp/q.npy', np.stack([R[f], Q[f]]))
