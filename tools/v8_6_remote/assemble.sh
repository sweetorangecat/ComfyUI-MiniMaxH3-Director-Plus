#!/bin/bash
# V8.6：只换 01/29/30 三个 seg（30 扩到 1.2s），其余 27 镜沿用 V8.4 最终 segs。
set -eu
PY=/root/miniconda3/bin/python
W=/root/fyj_v86/post
mkdir -p "$W/segs"
cp -f /root/fyj_v84/post/segs/*.mp4 "$W/segs/"
test "$(ls "$W"/segs/*.mp4 | wc -l)" -eq 30

$PY - <<'PY'
import json, subprocess, glob, os
W='/root/fyj_v86/post'
cuts={c['id']:c['dur'] for c in json.load(open('/root/fyj_v86/cuts.json'))}
H={s['id']:s for s in json.load(open('/root/fyj_v86/hook_shots.json'))['shots']}
LUT='eq=brightness=-0.06:contrast=0.95:saturation=1.08'
for sid in ('01','29','30'):
    fs=sorted(glob.glob('/root/ComfyUI/output/%s_*.mp4'%H[sid]['prefix']))
    assert len(fs)==1, (sid,'MISSING_OR_DUP',len(fs))
    dst=f'{W}/segs/{sid}.mp4'
    subprocess.run(['ffmpeg','-y','-loglevel','error','-i',fs[0],'-t',f'{cuts[sid]:.3f}',
        '-vf','scale=1344:768,fps=24,format=yuv420p,'+LUT,'-an','-c:v','libx264',
        '-preset','veryfast','-crf','18','-video_track_timescale','24000',dst],check=True)
    print('REPLACED',sid,H[sid]['prefix'],f'{cuts[sid]:.1f}s',os.path.getsize(dst))
PY

: > "$W/concat.txt"
for f in "$W"/segs/*.mp4; do echo "file '$f'" >> "$W/concat.txt"; done
test "$(wc -l < "$W/concat.txt")" -eq 30
ffmpeg -y -loglevel error -f concat -safe 0 -i "$W/concat.txt" -c copy "$W/video_40s.mp4"
# 原曲三遍铺到 39s；结尾 1.2s 用 apad 留白，正好承接「第八个人，是你」
ffmpeg -y -loglevel error -i "$W/video_40s.mp4" -i /root/fyj_v84/post/audio_39s.m4a \
  -filter_complex "[1:a]apad=pad_dur=1.2[a]" -map 0:v -map "[a]" \
  -c:v copy -c:a aac -b:a 160k -t 40.0 /root/ComfyUI/output/FYJ86_final_40s.mp4
$PY /root/fyj_v86/titles.py
ffmpeg -y -loglevel error -i /root/fyj_v86/preview_storyboard_640.mp4 \
  -vf "fps=2,scale=320:180,tile=10x8" -frames:v 1 -q:v 2 "$W/contact_2fps.jpg"
ffprobe -v error -show_entries format=duration,size -of default=nw=1 \
  /root/ComfyUI/output/FYJ86_final_40s_storyboard.mp4
echo V86_ASSEMBLE_DONE
