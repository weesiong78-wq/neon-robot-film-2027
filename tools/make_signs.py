"""Vertical HK-style neon sign textures: <name>_color.png (board + lit text) and <name>_emit.png (what glows)."""
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import os
OUT="signs"; os.makedirs(OUT,exist_ok=True)
def font(size):
    f=ImageFont.truetype("fonts/NotoSerifTC[wght].ttf", size)
    try: f.set_variation_by_axes([900])
    except Exception: pass
    return f
def sign(name, text, board, rim, glyph, W=600, cell=520):
    H=cell*len(text)+180
    col=Image.new("RGBA",(W,H),(0,0,0,0)); emit=Image.new("RGB",(W,H),(0,0,0))
    d=ImageDraw.Draw(col); e=ImageDraw.Draw(emit)
    d.rounded_rectangle([10,10,W-10,H-10],radius=28,fill=board)            # painted board
    for dd,ee in ((d,True),(e,True)):
        dd.rounded_rectangle([34,34,W-34,H-34],radius=22,outline=rim,width=16)  # neon rim tube
    f=font(cell-90)
    for i,ch in enumerate(text):
        y=90+i*cell; bbox=d.textbbox((0,0),ch,font=f); w=bbox[2]-bbox[0]
        x=(W-w)//2-bbox[0]; yy=y+(cell-(bbox[3]-bbox[1]))//2-bbox[1]
        d.text((x,yy),ch,font=f,fill=glyph); e.text((x,yy),ch,font=f,fill=glyph)
    # soft glow preview (for checking only)
    glow=emit.filter(ImageFilter.GaussianBlur(18)); prev=Image.new("RGB",(W+120,H+120),(12,10,28))
    prev.paste(Image.blend(Image.new("RGB",(W,H)),glow,0.9),(60,60)); prev.paste(col,(60,60),col)
    prev=Image.composite(prev, prev, Image.new("L",prev.size,255))
    col.save(f"{OUT}/{name}_color.png"); emit.save(f"{OUT}/{name}_emit.png"); prev.save(f"{OUT}/{name}_preview.jpg",quality=90)
    print(name, col.size)
sign("weixiong_theatre","偉雄戲院", board=(46,18,78,255), rim=(255,80,200), glyph=(255,150,230))
sign("brothers_teahouse","兄弟幫茶室", board=(18,92,56,255), rim=(140,255,190), glyph=(245,255,240))
