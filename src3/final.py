"""EXR frames -> graded PNG frames. usage: final.py exrdir pngdir [shXXX | f0-f1 ...] [--w=8]; skips frames already done.
A frame is graded once its neighbours in the same shot are there (they steady the denoised tones)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
def init():
    global np, cv2, post, exrio, temporal, mem; os.nice(8); import numpy as np, cv2, post, exrio, temporal; from numba import set_num_threads; cv2.setNumThreads(1); set_num_threads(1); mem = {}
def one(a):
    src, dst, f, lo, hi = a; p = f'{dst}/f{f:04d}.png'
    if os.path.exists(p): return 0
    def get(n):
        if n not in mem: mem[n] = exrio.read(f'{src}/f{n:04d}.exr')
        return mem[n]
    lin = lambda d: np.clip(np.nan_to_num(d['Combined'][..., :3]), 0, 60).astype(np.float32); d = get(f); nb = [lin(get(n)) for n in (f-2, f-1, f+1, f+2) if lo <= n <= hi and os.path.exists(f'{src}/f{n:04d}.exr')]
    e = dict(d); e['Combined'] = temporal.stabilise(lin(d), nb) if nb else lin(d); g = post.grade(e, f); t = f'{dst}/t{f:04d}.png'; cv2.imwrite(t, (g[..., ::-1]*255+.5).astype(np.uint8)); os.replace(t, p)
    for k in [k for k in mem if abs(k-f) > 3]: del mem[k]
    return 1
def todo(src, dst, frames):
    """frames whose neighbours are rendered"""
    import film as F; ok = {int(q[1:5]) for q in os.listdir(src) if len(q) == 9 and q[0] == 'f' and q.endswith('.exr')}; J = []
    for S in F.SHOTS.values():
        lo, hi = S.f0, S.f0+S.n-1
        for f in range(lo, hi+1):
            if f in frames and f in ok and not os.path.exists(f'{dst}/f{f:04d}.png') and all(n in ok for n in range(max(lo, f-2), min(hi, f+2)+1)): J.append((src, dst, f, lo, hi))
    return J
if __name__ == '__main__':
    from multiprocessing import get_context; import film as F
    a = [q for q in sys.argv[1:] if not q.startswith('--')]; src, dst = a[:2]; os.makedirs(dst, exist_ok=True); fr = set()
    for q in a[2:]:
        if q[:2] == 'sh': S = F.SHOTS[q]; fr |= set(range(S.f0, S.f0+S.n))
        else: x, y = map(int, q.split('-')); fr |= set(range(x, y+1))
    J = todo(src, dst, fr or set(range(1, 1441))); n = int(next((q[4:] for q in sys.argv if q.startswith('--w=')), 4))
    with get_context('spawn').Pool(n, init) as P: print('graded', sum(P.imap(one, J, chunksize=max(1, min(12, len(J)//(n*2) or 1)))), 'of', len(J), flush=True)
