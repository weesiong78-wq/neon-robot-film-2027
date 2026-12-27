import numpy as np
def ico(sub=1):
    p = (1+5**.5)/2; v = np.array([(-1, p, 0), (1, p, 0), (-1, -p, 0), (1, -p, 0), (0, -1, p), (0, 1, p), (0, -1, -p), (0, 1, -p), (p, 0, -1), (p, 0, 1), (-p, 0, -1), (-p, 0, 1)], float); v /= np.linalg.norm(v[0])
    f = np.array([(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)])
    for _ in range(sub):
        c = {}; V = list(v); n = []
        def mid(a, b):
            k = (min(a, b), max(a, b))
            if k not in c: m = V[a]+V[b]; c[k] = len(V); V.append(m/np.linalg.norm(m))
            return c[k]
        for a, b, d in f: x, y, z = mid(a, b), mid(b, d), mid(d, a); n += [(a, x, z), (b, y, x), (d, z, y), (x, y, z)]
        v, f = np.array(V), np.array(n)
    return v, f
