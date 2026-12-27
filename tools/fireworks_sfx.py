"""Procedural fireworks SFX (no samples, no licence issues): launch whistle, boom, crackle, and a 14 s show."""
import numpy as np, soundfile as sf, os
from scipy.signal import butter, sosfilt
SR=48000; rng=np.random.default_rng(2027); OUT=os.path.join(os.path.dirname(__file__),"..","sfx")
def lp(x,f,o=4): return sosfilt(butter(o,f,'low',fs=SR,output='sos'),x)
def bp(x,a,b,o=2): return sosfilt(butter(o,[a,b],'band',fs=SR,output='sos'),x)
def env(n,a,d): t=np.arange(n)/SR; return (1-np.exp(-t/a))*np.exp(-t/d)
def launch(dur=1.4):
    n=int(dur*SR); t=np.arange(n)/SR
    f=1400+1800*(t/dur)**1.3; ph=2*np.pi*np.cumsum(f)/SR
    whistle=np.sin(ph)*0.25*np.minimum(1,t/0.1)*(1-t/dur)**0.3
    hiss=bp(rng.standard_normal(n),2500,7000)*0.15*np.minimum(1,t/0.05)*(1-t/dur)
    return whistle+hiss
def boom(size=1.0):
    n=int(3.5*SR); t=np.arange(n)/SR
    body=lp(rng.standard_normal(n),180+120*size)*env(n,0.004,0.35*size)*3.0
    thump=np.sin(2*np.pi*(55-25*t)*t)*env(n,0.002,0.25)*0.9
    crack=bp(rng.standard_normal(n),800,5000)*env(n,0.001,0.05)*1.2
    echo=np.zeros(n); d=int(0.42*SR); echo[d:]=lp(body[:-d],400)*0.35
    return body+thump+crack+echo
def crackle(dur=2.5, density=180):
    n=int(dur*SR); x=np.zeros(n)
    times=np.sort(rng.uniform(0.05,dur*0.9,int(density*dur)))
    for tt in times:
        i=int(tt*SR); L=int(SR*rng.uniform(0.004,0.015)); 
        if i+L>=n: continue
        x[i:i+L]+=rng.standard_normal(L)*np.exp(-np.arange(L)/(L/4))*rng.uniform(0.2,1)*(1-tt/dur)
    return bp(x,1500,9000)*0.6
def place(buf,clip,t,g=1.0,pan=0.0):
    i=int(t*SR)
    if i<0: clip=clip[-i:]; i=0
    j=min(len(buf),i+len(clip)); c=clip[:j-i]*g
    buf[i:j,0]+=c*np.sqrt((1-pan)/2); buf[i:j,1]+=c*np.sqrt((1+pan)/2)
def norm(x,peak=0.89): return x/np.abs(x).max()*peak
os.makedirs(OUT,exist_ok=True)
sf.write(f"{OUT}/fw_launch.wav",norm(launch()),SR,subtype="PCM_24")
sf.write(f"{OUT}/fw_boom.wav",norm(boom()),SR,subtype="PCM_24")
sf.write(f"{OUT}/fw_crackle.wav",norm(crackle()),SR,subtype="PCM_24")
# 14 s show: first big shell exactly at t=0 (the midnight hit), then a volley, a crackle shower and a finale
show=np.zeros((int(14*SR),2))
plan=[(0.0,1.3,0.0),(1.0,0.8,-0.6),(1.5,0.9,0.6),(2.5,1.0,-0.3),(3.0,0.7,0.5),(4.5,1.1,0.1),(5.2,0.8,-0.7),(6.0,0.9,0.7),
      (7.5,1.0,-0.2),(8.0,0.9,0.4),(8.5,1.2,0.0),(9.0,0.8,-0.5),(9.5,1.0,0.6),(10.0,1.4,0.0)]
for t,s,p in plan:
    if t>0.6: place(show,launch(1.2),t-1.2,0.5,p*0.6)
    place(show,boom(s),t,0.9*s,p)
    place(show,crackle(2.2,120+80*s),t+0.25,0.5*s,-p*0.5)
show[:,0]=norm(show[:,0]); show[:,1]=norm(show[:,1])
sf.write(f"{OUT}/fw_show_14s.wav",show,SR,subtype="PCM_24")
print("wrote", sorted(os.listdir(OUT)))
