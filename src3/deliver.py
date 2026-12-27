"""Finished files straight from the graded frames. usage: deliver.py youtube|wide|story|tiktok OUT.mp4 SOUND [first last]
youtube 2560x1072 (their upload settings), wide 1920x804, story 1080x1920 and just under a minute (Facebook's limit), tiktok 1080x1920."""
import sys, os, subprocess, shutil, json
R = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); os.chdir(R); what, out, snd = sys.argv[1:4]; a, b = map(int, sys.argv[4:6]) if len(sys.argv) > 5 else (1, 1437 if what == 'story' else 1440)
ff = shutil.which('ffmpeg')
if not ff: import imageio_ffmpeg; ff = imageio_ffmpeg.get_ffmpeg_exe()
src = 'png' if what in ('youtube', 'wide') else 'png_v'; miss = [f for f in range(a, b+1) if not os.path.exists(f'{src}/f{f:04d}.png')]
if miss: sys.exit(f'{len(miss)} frames missing in {src}, first {miss[0]}')
size, crf, gop, rate, lev, aud = dict(youtube=('scale=2560:1072:', 17, 12, 40000, '5.1', '384k'), wide=('scale=', 17, 48, 24000, '4.1', '320k'), story=('scale=', 18, 48, 14000, '4.2', '256k'), tiktok=('scale=', 17, 48, 20000, '4.2', '320k'))[what]
vf = size+'in_range=full:out_range=tv:out_color_matrix=bt709:flags=lanczos+accurate_rnd+full_chroma_int,format=yuv420p,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv'; sec = (b-a+1)/24
fade = ['-af', f'afade=t=out:st={sec-.12:.3f}:d=0.12'] if what == 'story' else []
subprocess.run([ff, '-v', 'error', '-y', '-framerate', '24', '-start_number', str(a), '-i', f'{src}/f%04d.png', *(['-ss', f'{(a-1)/24:.6f}'] if a > 1 else []), '-i', snd, '-map', '0:v', '-map', '1:a', '-frames:v', str(b-a+1), '-t', f'{sec:.6f}', '-vf', vf, '-c:v', 'libx264', '-preset', 'slow', '-profile:v', 'high', '-level', lev, '-crf', str(crf), '-x264-params', f'keyint={gop}:min-keyint={gop if gop == 12 else 24}:open-gop=0:bframes=2:aq-mode=3:aq-strength=0.8:maxrate={rate}:bufsize={rate}', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709', '-color_range', 'tv', '-video_track_timescale', '24000', *(fade+['-c:a', 'aac', '-b:a', aud, '-ar', '48000', '-ac', '2'] if fade or not snd.endswith(('.m4a', '.aac', '.mp3')) or a > 1 else ['-c:a', 'copy']), '-movflags', '+faststart', '-metadata', 'title=Happy New Year 2027', out], check=True)
r = subprocess.run([ff, '-hide_banner', '-i', out, '-map', '0:v', '-c', 'copy', '-f', 'null', '-'], capture_output=True, text=True).stderr; print(what, out, round(os.path.getsize(out)/1e6, 1), 'MB', [q.strip()[:150] for q in r.splitlines() if 'Duration' in q or 'Video:' in q or 'Audio:' in q or 'frame=' in q][:5])
