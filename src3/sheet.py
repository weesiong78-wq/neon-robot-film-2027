import sys, glob, os
from PIL import Image, ImageDraw
d, cols, w, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
sel = sys.argv[5] if len(sys.argv) > 5 else None
fs = sorted(glob.glob(d+'/f*.png')+glob.glob(d+'/f*.jpg'))
if sel: a, b, s = map(int, sel.split(':')); fs = [f for f in fs if (lambda n: a <= n <= b and (n-a) % s == 0)(int(os.path.basename(f)[1:4]))]
ims = [Image.open(f).convert('RGB') for f in fs]; h = round(w*ims[0].height/ims[0].width)
S = Image.new('RGB', (cols*w, ((len(ims)-1)//cols+1)*h))
for i, (f, im) in enumerate(zip(fs, ims)):
    im = im.resize((w, h), Image.LANCZOS); ImageDraw.Draw(im).text((4, 2), os.path.basename(f)[1:4], fill=(255, 255, 0)); S.paste(im, (i % cols*w, i//cols*h))
S.save(out, quality=88); print(S.size, len(ims))
