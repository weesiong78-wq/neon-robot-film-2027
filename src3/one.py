"""grade one frame and crop: one.py exr_dir frame out.png [x0 y0 x1 y1 scale] [json]"""
import sys, os, time, json; sys.path.insert(0, os.path.dirname(__file__))
import post, exrio, anim as A, cv2, numpy as np
a = sys.argv; f = int(a[2]); d = exrio.read(f'{a[1]}/f{f:03d}.exr'); t = time.time(); g = post.finish(d, A.frame_t(f), f, json.loads(a[9]) if len(a) > 9 else None); print('post s', round(time.time()-t, 1)); im = (g[..., ::-1]*255+.5).astype(np.uint8)
if len(a) > 5: x0, y0, x1, y1 = map(int, a[4:8]); s = float(a[8]); im = cv2.resize(im[y0:y1, x0:x1], None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST if s >= 1 else cv2.INTER_AREA)
cv2.imwrite(a[3], im)
