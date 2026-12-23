#!/bin/bash
# V9 第3集 40s 装配（远端执行，可复现）：
#   30 个 H3 源片段按 cuts 逐镜裁切 → concat → 39s 原曲 apad 到 40s → V9.2 字卡执行器叠层。
# 口径沿用第2集 assemble_ep2.sh：1344x768 / 24fps / yuv420p / LUT / libx264 crf18 / 24000 timescale。
# 片段选取：从 segs_src/（守护增量备份目录）按序号最大取，避开外部清理误删
# /root/ComfyUI/output 根目录的风险；同 seed 重跑与原件逐像素一致。
# 依赖（上传到 /root/fyj_v9e3_full/）：cuts.json、titles_config.json、titles.py、guard.sh
# 独立目录 /root/fyj_v9e3_full 与 5 镜探针目录 /root/fyj_v9e3 隔离，不覆盖探针证据。
set -eu
PY=/root/miniconda3/bin/python
W=/root/fyj_v9e3_full
OUT=/root/ComfyUI/output
mkdir -p "$W/segs"

$PY - <<'PY'
import json, subprocess, glob, os, re
W, OUT = '/root/fyj_v9e3_full', '/root/ComfyUI/output'
cuts = {c['id']: c['dur'] for c in json.load(open(W + '/cuts.json'))
        if 61 <= int(c['id']) <= 90}
assert len(cuts) == 30 and abs(sum(cuts.values()) - 40.0) < 1e-6
LUT = 'eq=brightness=-0.06:contrast=0.95:saturation=1.08'


def key(p):
    m = re.search(r'_(\d{5})_', p)
    return (int(m.group(1)) if m else -1, os.path.getmtime(p))


used = {}
for sid, dur in cuts.items():
    fs = sorted(glob.glob(f'{W}/segs_src/FYJ9E3_{sid}_seed*.mp4'), key=key)
    assert fs, (sid, 'MISSING')
    src = fs[-1]
    used[sid] = os.path.basename(src)
    dst = f'{W}/segs/{sid}.mp4'
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', src, '-t', f'{dur:.3f}',
                    '-vf', 'scale=1344:768,fps=24,format=yuv420p,' + LUT,
                    '-an', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18',
                    '-video_track_timescale', '24000', dst], check=True)
json.dump(used, open(f'{W}/seg_sources.json', 'w'), ensure_ascii=False, indent=1)
print('SEGS_OK', len(used),
      'SERIAL_00002', sum(1 for v in used.values() if '_00002_' in v),
      'SERIAL_00001', sum(1 for v in used.values() if '_00001_' in v))
PY

: > "$W/concat.txt"
for f in "$W"/segs/*.mp4; do echo "file '$f'" >> "$W/concat.txt"; done
test "$(wc -l < "$W/concat.txt")" -eq 30
ffmpeg -y -loglevel error -f concat -safe 0 -i "$W/concat.txt" -c copy "$W/video_40s.mp4"
ffmpeg -y -loglevel error -i "$W/video_40s.mp4" -i /root/fyj_v84/post/audio_39s.m4a \
  -filter_complex "[1:a]apad=pad_dur=1.2[a]" -map 0:v -map "[a]" \
  -c:v copy -c:a aac -b:a 160k -t 40.0 "$OUT/FYJ9E3_final_40s.mp4"
V92_CFG="$W/titles_config.json" $PY "$W/titles.py"
ffprobe -v error -show_entries format=duration,size -of default=nw=1 \
  "$OUT/FYJ9E3_final_40s_storyboard.mp4"
echo V9_EP3_ASSEMBLE_DONE
