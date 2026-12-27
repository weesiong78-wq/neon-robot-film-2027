"""Lays the painted greeting out in two lines for the upright film: 'Happy New Year' above a larger '2027'. title/A1.png -> title/V1.png"""
import numpy as np, os; from PIL import Image; from scipy import ndimage as nd
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
SPLIT, X2 = .521, (.225, .753)                                          # height (from the bottom) between the lines, left and right end of 2027
def build():
    im = np.asarray(Image.open(R+'/title/A1.png').convert('RGBA')).astype(np.float32)/255; lab, n = nd.label(im[..., 3] > .80, np.ones((3, 3))); sz = nd.sum(lab > 0, lab, range(1, n+1)); cx = [c[1] for c in nd.center_of_mass(lab > 0, lab, range(1, n+1))]
    big = np.isin(lab, [i+1 for i in range(n) if sz[i] > 1500]); D, j = nd.distance_transform_edt(~big, return_indices=True); t = np.clip((D-26)/36, 0, 1); im[..., 3] *= 1-t*t*(3-2*t); near = lab[tuple(j)]; dig = np.array([False]+[c > 1970 for c in cx])[near]
    def part(m, box, k):
        a = im*m[..., None]; a[..., :3] *= a[..., 3:]; x0, y0, x1, y1 = box; a = a[max(y0, 0):y1, max(x0, 0):x1]; q = [Image.fromarray(a[..., i]).resize((round(a.shape[1]*k), round(a.shape[0]*k)), Image.LANCZOS) for i in range(4)]; return np.clip(np.stack([np.asarray(i) for i in q], -1), 0, 1)
    A, B = part(~dig, (0, 0, 2040, 644), 1.0), part(dig, (1900, 40, 2852, 560), 1.34); W, H = 2040, 1196; C = np.zeros((H, W, 4), np.float32)
    def put(a, x, y): h, w = a.shape[:2]; h = min(h, H-y); C[y:y+h, x:x+w] = a[:h]+C[y:y+h, x:x+w]*(1-a[:h, :, 3:])
    put(A, 0, 0); xs = np.where(B[..., 3].max(0) > .5)[0]; put(B, int(1005-(xs[0]+xs[-1])/2), 496)
    a = C[..., 3:]; C[..., :3] = np.where(a > 1e-4, C[..., :3]/np.maximum(a, 1e-4), 0); Image.fromarray((np.clip(C, 0, 1)*255+.5).astype(np.uint8)).save(R+'/title/V1.png'); xs = np.where(C[640:, :, 3].max(0) > .5)[0]; print(C.shape, 'digits x', xs[0]/W, xs[-1]/W)
def order(u, v):
    """place of a point in the writing order, 0..1: first the words, then the year (u from the left, v from the bottom)"""
    return np.where(np.asarray(v) > SPLIT, .60*np.asarray(u), .52+.48*(np.asarray(u)-X2[0])/(X2[1]-X2[0]))
def order_nodes(g, x):
    """the same as shader nodes"""
    return g.mixf(g.m('GREATER_THAN', x[1], SPLIT), g.add(.52-.48*X2[0]/(X2[1]-X2[0]), g.mul(x[0], .48/(X2[1]-X2[0]))), g.mul(x[0], .60))
if __name__ == '__main__': build()
