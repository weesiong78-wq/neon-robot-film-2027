"""One command per stage on the render machine; every stage can be stopped and started again.
  drive.py setup                     robot parts, textures, physics of every shot
  drive.py proxy OUT STEP [shots]    small quick frames of the whole film, laid out as contact sheets
  drive.py final SPP [shots]         full frames (exr/) with the grading (png/) following behind
  drive.py clip [shots]              finished shots as final-quality H.264 pieces in clips/, cut into parts under 3.9 MB
  drive.py status
VERT=1 in front of a command: the upright 1080x1920 version, in folders of its own (exr_v, png_v, clips_v)"""
import subprocess, sys, os, time, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); R = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); PY = sys.executable; os.chdir(R); os.makedirs('log', exist_ok=True); V = '_v' if os.environ.get('VERT') else ''; EXR, PNG, CLIPS = 'exr'+V, 'png'+V, 'clips'+V
def sh(*a, log=None, wait=True, nice=0):
    f = open(f'log/{log}.log', 'a') if log else None; p = subprocess.Popen(['nice', '-n', str(nice), PY, *a], stdout=f, stderr=subprocess.STDOUT if f else None); return p.wait() if wait else p
def ids(a): import film as F; return a or list(F.SHOTS)
def missing():
    import film as F; out = []
    for S in F.SHOTS.values():
        need = [f'scarf_{t}{k}.pc2' for t in S.perf for k in (1, 2)]+[f'ant_{t}.npy' for t in S.perf]; out += [S.id] if any(not os.path.exists(f'cache3/{S.id}/{q}') for q in need) else []
    return out
def sweep(keep=float(os.environ.get('KEEP_GB', 13))):
    """when the disk gets tight, drop our own EXR frames, oldest first, once they and their neighbours are graded"""
    import film as F, shutil; ok = lambda n: os.path.exists(f'{PNG}/f{n:04d}.png'); k = 0
    for q in sorted(glob.glob(EXR+'/f[0-9][0-9][0-9][0-9].exr'), key=os.path.getmtime):
        if shutil.disk_usage('.').free > keep*1e9: break
        n = int(q[-8:-4]); S = next(s for s in F.SHOTS.values() if s.f0 <= n < s.f0+s.n)
        if all(ok(i) for i in range(max(S.f0, n-4), min(S.f0+S.n-1, n+4)+1)): os.remove(q); k += 1
    if k: print('swept', k, 'graded EXR frames', flush=True)
what, a = sys.argv[1], sys.argv[2:]
if what == 'setup':
    t = time.time(); [os.makedirs(d, exist_ok=True) for d in ('cache/robot', 'tex3', 'cache3', 'out3')]; n = os.cpu_count()
    if len(glob.glob('cache/robot/*.npz')) < 30: print('robot', sh('src3/robot_parts.py', log='setup'), flush=True)
    T = dict(roofs='roof_C.exr', sky='sky.exr', towers='towers.exr', windows='windows.png', moon='moon.exr', clouds='clouds.exr'); P = [(k, sh('src3/tex_env.py', k, log='setup_'+k, wait=False)) for k, v in T.items() if not os.path.exists('tex3/'+v)]; print('textures', [(k, p.wait()) for k, p in P], flush=True)
    print('physics', sh('src3/fx.py', *(a or missing()), str(max(4, n-4)), log='setup') if (a or missing()) else 'have all', 'missing', missing(), round(time.time()-t), 's', flush=True)
elif what == 'proxy':
    import film as F; out, st = a[0], a[1]; L = ids(a[2:]); print('render', sh('src3/render.py', '640', '268', '16', out, *[f'{q}:2-{F.SHOTS[q].n}:{st}' for q in L], '--gpu', '--fast', log='proxy'), flush=True); P = []
    for i in range(0, len(L), 3): P.append(sh('src3/prev.py', out, f'{out}/sheet_{i//3+1:02d}.jpg', '6', '426', *L[i:i+3], log='proxy', wait=False))
    [p.wait() for p in P]; print(sorted(glob.glob(out+'/sheet_*.jpg')))
elif what == 'final':
    import film as F; os.makedirs(EXR, exist_ok=True); os.makedirs(PNG, exist_ok=True); p = sh('src3/render.py', *(('1080', '1920') if V else ('1920', '804')), a[0], EXR, *ids(a[1:]), '--gpu', '--exr=DWAA', '--done='+PNG, log='final'+V, wait=False)
    while p.poll() is None: time.sleep(20); sh('src3/final.py', EXR, PNG, '--w=6', log='grade'+V); sweep()
    sh('src3/final.py', EXR, PNG, '--w=10', log='grade'+V); print('render exit', p.returncode, PNG, len(glob.glob(PNG+'/f*.png')))
elif what == 'clip':
    import film as F, shutil, hashlib; os.makedirs(CLIPS, exist_ok=True); ff = shutil.which('ffmpeg')
    if not ff: import imageio_ffmpeg; ff = imageio_ffmpeg.get_ffmpeg_exe()
    for q in ids(a):
        S = F.SHOTS[q]; fr = [f'{PNG}/f{f:04d}.png' for f in range(S.f0, S.f0+S.n)]
        if not all(os.path.exists(x) for x in fr): print(q, 'not finished'); continue
        o = f'{CLIPS}/{q}.mp4'; vf = 'scale=in_range=full:out_range=tv:out_color_matrix=bt709:flags=lanczos+accurate_rnd+full_chroma_int,format=yuv420p,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv'
        subprocess.run([ff, '-v', 'error', '-y', '-framerate', '24', '-start_number', str(S.f0), '-i', PNG+'/f%04d.png', '-frames:v', str(S.n), '-vf', vf, '-c:v', 'libx264', '-preset', 'slower', '-profile:v', 'high', '-level', '4.2' if V else '4.1', '-crf', os.environ.get('CRF', '16'), '-x264-params', 'aq-mode=3:aq-strength=0.8:deblock=-1,-1:keyint=48:open-gop=0:maxrate=30000:bufsize=30000', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709', '-color_range', 'tv', '-video_track_timescale', '24000', '-an', o], check=True)
        for old in glob.glob(f'{CLIPS}/{q}.p*.mp3'): os.remove(old)
        d = open(o, 'rb').read(); n = 3_900_000; k = (len(d)+n-1)//n
        for i in range(k): open(f'{CLIPS}/{q}.p{i:02d}.mp3', 'wb').write(d[i*n:(i+1)*n])
        print(q, S.n, 'frames', len(d), 'bytes', k, 'parts sha256', hashlib.sha256(d).hexdigest(), flush=True)
elif what == 'status':
    import film as F
    for S in F.SHOTS.values(): n = sum(os.path.exists(f'{EXR}/f{f:04d}.exr') for f in range(S.f0, S.f0+S.n)); m = sum(os.path.exists(f'{PNG}/f{f:04d}.png') for f in range(S.f0, S.f0+S.n)); print(S.id, f'{n}/{S.n} rendered, {m} graded')
