"""Speech takes for the crowd and the two robots (Kokoro, open licence). Run with the ttsenv python."""
import os, sys, numpy as np, soundfile as sf
from kokoro_onnx import Kokoro
import onnxruntime as ort
R = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); O = R+'/snd/vox/'; part, parts = int(sys.argv[1]), int(sys.argv[2])
so = ort.SessionOptions(); so.intra_op_num_threads = 2; k = Kokoro.from_session(ort.InferenceSession(R+'/dl_tts/kokoro-v1.0.int8.onnx', so, providers=['CPUExecutionProvider']), R+'/dl_tts/voices-v1.0.bin')
V = [v for v in k.get_voices() if v[0] in 'abefijpz' and v not in ('af_nicole',)]; rng = np.random.default_rng(5); J = []
for w, txt, n in (('three', 'Three!', 24), ('two', 'Two!', 24), ('one', 'One!', 24), ('hny', 'Happy New Year!', 34)):
    for i in range(n): v = V[(i*7+len(w)) % len(V)]; J.append((f'crowd_{w}_{i:02d}', txt, v, float(rng.uniform(.92, 1.14))))
for w in ('ten', 'nine', 'eight', 'seven', 'six', 'five', 'four'):
    for i in range(14): J.append((f'crowd_{w}_{i:02d}', w.capitalize()+'!', V[(i*11+len(w)*3) % len(V)], float(rng.uniform(.92, 1.14))))
for w, txt in (('woo', 'Wooooo!'), ('yeah', 'Yeah!'), ('wow', 'Woohoo!'), ('hey', 'Hooray!')):
    for i in range(12): J.append((f'crowd_{w}_{i:02d}', txt, V[(i*5+len(w)) % len(V)], float(rng.uniform(.75, 1.0))))
for tag, vs in (('O', ('am_puck', 'af_sky', 'am_michael')), ('B', ('bf_emma', 'am_fenrir', 'af_nova'))):
    for v in vs:
        for w, txt, sp in (('three', 'Three!', .80), ('two', 'Two!', .80), ('one', 'One!', .80), ('hny', 'Happy New Year!', .86), ('y27', 'Twenty twenty-seven!', .92), ('whee', 'Wheee!', .8), ('yay', 'Yay!', .8), ('whoa', 'Whoa!', .8), ('uhoh', 'Uh oh.', .8), ('ow', 'Ouch!', .85), ('haha', 'Ha ha ha ha!', .95), ('hup', 'Hup!', .9), ('ready', 'Ready?', .9), ('go', 'Go!', .85), ('gotyou', 'Got you!', .9), ('phew', 'Phew.', .85)): J.append((f'bot{tag}_{v}_{w}', txt, v, sp))
for n, txt, v, sp in J[part::parts]:
    if os.path.exists(O+n+'.wav'): continue
    a, sr = k.create(txt, voice=v, speed=sp, lang='en-gb' if v[0] == 'b' else 'en-us'); a = np.asarray(a, np.float32); e = np.abs(a) > .02*np.abs(a).max(); i = np.where(e)[0]; a = a[max(i[0]-240, 0):i[-1]+1200]; sf.write(O+n+'.wav', a, sr)
print('done', part, len(J))
