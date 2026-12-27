"""grade low-res frames and lay them out: prev.py exrdir out.jpg cols width frame|a-b[:s]|shXXX ..."""
import sys, os, glob; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import post, exrio, film as F, cv2, numpy as np
from PIL import Image, ImageDraw
d, out, cols, w = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); have = sorted(int(os.path.basename(p)[1:5]) for p in glob.glob(d+'/f????.exr')); fs = []
for a in sys.argv[5:]:
    if a[:2] == 'sh': S = F.SHOTS[a]; fs += [f for f in have if S.f0 <= f < S.f0+S.n]
    elif '-' in a: r, *st = a.split(':'); x, y = map(int, r.split('-')); fs += [f for f in have if x <= f <= y and (f-x) % int(st[0] if st else 1) == 0]
    else: fs.append(int(a))
ims = []
for f in fs:
    g = post.grade(exrio.read(f'{d}/f{f:04d}.exr'), f); im = Image.fromarray((g*255+.5).astype(np.uint8)); im = im.resize((w, round(w*im.height/im.width)), Image.LANCZOS); S, t = post.shot_of(f); ImageDraw.Draw(im).text((5, 3), f'{S.id} {f-S.f0+1}', fill=(255, 255, 0)); ims.append(im)
h = ims[0].height; Z = Image.new('RGB', (cols*w, ((len(ims)-1)//cols+1)*h))
for i, im in enumerate(ims): Z.paste(im, (i % cols*w, i//cols*h))
Z.save(out, quality=88); print(Z.size, len(ims))
