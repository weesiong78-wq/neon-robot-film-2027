#!/bin/sh
# encode.sh pngdir audio out.mp4 [crf] — one H.264 pass, BT.709, plays everywhere
ffmpeg -v error -y -framerate 24 -start_number 1 -i "$1/f%04d.png" -i "$2" \
 -vf "scale=in_range=full:out_range=tv:out_color_matrix=bt709:flags=lanczos+accurate_rnd+full_chroma_int,format=yuv420p,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv" \
 -c:v libx264 -preset slower -profile:v high -level 4.1 -crf "${4:-16}" -x264-params "aq-mode=3:aq-strength=0.8:deblock=-1,-1:keyint=48:maxrate=30000:bufsize=30000" \
 -color_primaries bt709 -color_trc bt709 -colorspace bt709 -color_range tv -c:a aac -b:a 320k -ar 48000 -shortest -movflags +faststart "$3"
