import sys, numpy as np, librosa
path=sys.argv[1]
y, sr = librosa.load(path, sr=22050, mono=True)
dur = len(y)/sr
hop=256
oenv = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
# tempo via autocorrelation of onset envelope, refined to 0.1 BPM
ac = librosa.autocorrelate(oenv - oenv.mean())
fps = sr/hop
bpms = np.arange(80, 180, 0.1)
def score(b):
    lag = 60*fps/b
    s=0
    for k in (1,2,4):
        l=lag*k; i=int(l); f=l-i
        if i+1 < len(ac): s += (1-f)*ac[i]+f*ac[i+1]
    return s
sc = np.array([score(b) for b in bpms]); bpm = bpms[sc.argmax()]
tempo_lb, beats = librosa.beat.beat_track(onset_envelope=oenv, sr=sr, hop_length=hop, bpm=bpm, tightness=400, units='time')
# fit a straight grid: beat times = t0 + n*period (least squares on tracked beats)
n = np.round((beats-beats[0])/(60/bpm)); A=np.vstack([n, np.ones_like(n)]).T
period, t0 = np.linalg.lstsq(A, beats, rcond=None)[0]
fit_bpm = 60/period
first = t0 - np.floor(t0/period)*period  # earliest grid beat >= 0
resid = beats - (t0 + n*period)
# loudness per 2 s
win=int(2*sr); db=[]
for i in range(0, len(y), win):
    seg=y[i:i+win]; r=np.sqrt(np.mean(seg**2))+1e-9; db.append(round(20*np.log10(r),1))
# section boundaries: novelty on RMS+chroma+mfcc per bar
bar = 4*period
nb = int(dur//bar)
feat=[]
S = np.abs(librosa.stft(y, hop_length=512)); mf = librosa.feature.mfcc(S=librosa.amplitude_to_db(S), n_mfcc=13); rms = librosa.feature.rms(S=S)[0]
times = librosa.frames_to_time(np.arange(S.shape[1]), sr=sr, hop_length=512)
for k in range(nb):
    a=t0+k*bar; m=(times>=a)&(times<a+bar)
    if not m.any(): continue
    feat.append(np.r_[mf[:,m].mean(1), 20*np.log10(rms[m].mean()+1e-9)*3])
F=np.array(feat); F=(F-F.mean(0))/(F.std(0)+1e-9)
nov=np.r_[0, np.linalg.norm(np.diff(F,axis=0),axis=1)]
thr = nov.mean()+0.8*nov.std()
cuts=[k for k in range(1,len(nov)) if nov[k]>thr and nov[k]>=nov[max(0,k-1)] and nov[k]>=nov[min(len(nov)-1,k+1)]]
barloud=[round(float(F[k,-1]),1) for k in range(len(F))]
print(f"file: {path}\nlength: {dur:.2f} s\nautocorr BPM: {bpm:.1f}  grid-fit BPM: {fit_bpm:.2f}  beat residual sd: {resid.std()*1000:.0f} ms (max {np.abs(resid).max()*1000:.0f} ms)")
print(f"first beat (grid) at {first:.3f} s; first tracked beat {beats[0]:.3f} s; bar = {bar:.3f} s")
print("loudness dBFS every 2 s:", db)
bl = [round(20*np.log10(rms[(times>=t0+k*bar)&(times<t0+(k+1)*bar)].mean()+1e-9),1) for k in range(nb)]
print("loudness per bar (dBFS):", " ".join(f"{k+1}:{v}" for k,v in enumerate(bl)))
print("section boundaries (bar no. -> time s):", ", ".join(f"bar {k+1} @ {t0+k*bar:.2f}" for k in cuts))
