"""Look over finished pieces. usage: qa.py clips/shXXX.mp4 ... -> out3/qa/shXXX.jpg (every frame) and numbers that show flicker or a jump"""
import sys, os, cv2, numpy as np
cv2.setNumThreads(2); os.makedirs('out3/qa', exist_ok=True)
for p in sys.argv[1:]:
    q = os.path.basename(p)[:-4]; c = cv2.VideoCapture(p); F = []
    while True:
        ok, a = c.read()
        if not ok: break
        F.append(a)
    g = [cv2.resize(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), (640, 268), interpolation=cv2.INTER_AREA) for a in F]; L = np.array([x.mean() for x in g]); dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); X, Y = np.meshgrid(np.arange(640, dtype=np.float32), np.arange(268, dtype=np.float32)); R = [0.0]; M = [0.0]
    for a, b in zip(g[:-1], g[1:]):
        f = dis.calc(b, a, None); w = cv2.remap(a, X+f[..., 0], Y+f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); R.append(float(np.abs(w.astype(np.float32)-b).mean())); M.append(float(np.percentile(np.hypot(f[..., 0], f[..., 1]), 90)))
    R, M = np.array(R), np.array(M); n = len(F); W = 320; H = 134; cols = 8; rows = (n+cols-1)//cols; S = np.zeros((rows*H, cols*W, 3), np.uint8)
    for i, a in enumerate(F): t = cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA); cv2.putText(t, str(i+1), (3, 11), 0, .36, (0, 255, 255), 1, cv2.LINE_AA); y, x = divmod(i, cols); S[y*H:(y+1)*H, x*W:(x+1)*W] = t
    cv2.imwrite(f'out3/qa/{q}.jpg', S, [cv2.IMWRITE_JPEG_QUALITY, 88]); med = np.median(R[1:]) if n > 1 else 0; bad = [(i+1, round(float(R[i]), 1)) for i in range(1, n) if R[i] > 2.2*np.median(R[max(1, i-5):i+6]) and R[i] > 1.5]
    print(q, n, 'frames', F[0].shape[1], 'x', F[0].shape[0], 'light %.0f..%.0f' % (L.min(), L.max()), 'biggest light step %.1f at %d' % (np.abs(np.diff(L)).max(), int(np.abs(np.diff(L)).argmax())+2), 'residual median %.2f' % med, 'odd frames', bad, 'motion p90 max %.0f px at %d' % (M.max()*3, M.argmax()+1))
