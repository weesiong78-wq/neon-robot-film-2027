"""Bar-aligned short edit of the chosen song + fireworks at the midnight downbeat."""
import numpy as np, soundfile as sf, json
song,sr=sf.read("music/ny-inst-1fdeacee.wav"); show,_=sf.read("sfx/fw_show_14s.wav")
P=60/120.02; BAR=4*P; T0=0.005
def bs(n): return T0+(n-1)*BAR           # start time of bar n
# (first bar, last bar) pieces
pieces=[(1,13,"intro + happy groove"),(33,36,"big chorus"),(41,42,"break / full stop"),(43,44,"build"),(49,52,"MIDNIGHT final peak"),(53,55,"soft ending")]
XF=int(0.03*sr); pre=int(0.015*sr)
out=np.zeros((0,2)); marks=[]
for a,b,name in pieces:
    s=int(bs(a)*sr)-pre; e=min(len(song), int(bs(b+1)*sr)-pre) if b<55 else len(song)
    seg=song[max(0,s):e].copy()
    if len(out):
        w=np.linspace(0,np.pi/2,XF); fi=np.sin(w)[:,None]; fo=np.cos(w)[:,None]
        out[-XF:]=out[-XF:]*fo+seg[:XF]*fi; seg=seg[XF:]; start=len(out)-XF+pre
    else: start=0
    marks.append((name, round(start/sr if a>1 else 0,3), f"song bars {a}-{b} ({bs(a):.2f}-{min(bs(b+1),len(song)/sr):.2f} s)"))
    out=np.vstack([out,seg])
mid=[m for m in marks if m[0].startswith("MIDNIGHT")][0][1]
# fireworks: show starts at midnight, music ducked 4 dB with 0.3 s ramp
tot=max(len(out), int(mid*sr)+len(show)); mix=np.zeros((tot,2)); mix[:len(out)]=out
i0=int(mid*sr); g=np.ones(tot); r=int(0.3*sr)
g[i0:]=10**(-4/20); g[i0-r:i0]=np.linspace(1,10**(-4/20),r)
mix*=g[:,None]; mix[i0:i0+len(show)]+=show*0.55
# fade last 1.5 s
f=int(1.5*sr); mix[-f:]*=np.linspace(1,0,f)[:,None]
mix=mix/np.abs(mix).max()*0.95
sf.write("music/edit-56s-with-fireworks.wav",mix,sr,subtype="PCM_16")
sf.write("music/edit-56s-music-only.wav",out/np.abs(out).max()*0.95,sr,subtype="PCM_16")
info={"length_s":round(tot/sr,2),"bpm":120.02,"midnight_hit_s":mid,"sections":marks}
json.dump(info,open("music/edit-56s.json","w"),indent=1); print(json.dumps(info,indent=1))
