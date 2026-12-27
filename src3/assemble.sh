#!/bin/sh
# assemble.sh clipdir audio out.mp4 — join the finished pieces without touching the picture, add the sound
set -e; L=$(mktemp); for s in $(venv/bin/python -c "import sys; sys.path.insert(0,'src3'); import film as F; print(*F.SHOTS)"); do echo "file '$(realpath "$1/$s.mp4")'" >> "$L"; done
ffmpeg -v error -y -f concat -safe 0 -i "$L" -i "$2" -map 0:v -map 1:a -c:v copy -c:a aac -b:a 320k -ar 48000 -t 60 -movflags +faststart "$3"; rm "$L"
ffprobe -v error -count_frames -show_entries stream=codec_name,width,height,nb_read_frames,duration,sample_rate -show_entries format=duration,size -of csv=p=0 "$3"
