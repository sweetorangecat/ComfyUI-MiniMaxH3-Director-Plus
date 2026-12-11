#!/usr/bin/env python3
"""detect_shots.py — 参考视频切镜点检测与镜头表生成。

配套 tools/inspect_reference_video.swift 使用（先用 Swift 等间隔抽帧）。
仅依赖 Pillow，不需要 numpy / cv2 / ffmpeg。

原理
----
1. 每帧缩成 24x14 灰度布局向量，取相邻帧的平均绝对差。
   低分辨率能抹掉镜内微动 / 噪点，保留「整体构图变了」的信号。
2. 与 ±2s 局部窗口中位数比较（而不是全局中位数）——后半段若全是
   同色调人物特写，全局阈值会把 20 秒误判成单一长镜。
3. 非极大抑制 + 0.5s 内合并，得到切点；输出镜头表 PNG 与文本。

Usage:
  python tools/detect_shots.py --frames /tmp/ref/fine --duration 39 \
      --crop 143,60,1403,660 --out /tmp/ref/shot_table.png

  # 若是手机录屏，--duration 取正片长度（看进度条），而非录屏总长。
"""
from __future__ import annotations

import argparse
import glob
import re
import statistics
from PIL import Image, ImageDraw

TIME_RE = re.compile(r'_(\d+\.\d+)s')


def stamp(fp: str) -> float:
    return float(TIME_RE.search(fp).group(1))


def load_vec(fp: str, crop, size=(24, 14)):
    im = Image.open(fp).convert('RGB')
    if crop:
        im = im.crop(crop)
    return list(im.resize(size, Image.LANCZOS).convert('L').getdata())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', required=True, help='抽帧目录')
    ap.add_argument('--duration', type=float, required=True, help='正片时长（秒）')
    ap.add_argument('--crop', default=None, help='裁剪 x1,y1,x2,y2，用于剥掉录屏 UI')
    ap.add_argument('--out', default='shot_table.png', help='镜头表 PNG 输出路径')
    ap.add_argument('--ratio', type=float, default=1.55, help='局部中位数倍数阈值')
    args = ap.parse_args()

    crop = tuple(int(x) for x in args.crop.split(',')) if args.crop else None
    # 关键：按时间戳排序，不要依赖文件名补零位数
    files = sorted(
        [f for f in glob.glob(args.frames + '/f*.png') if stamp(f) <= args.duration],
        key=stamp,
    )
    if len(files) < 3:
        raise SystemExit('帧数不足')

    ts = [stamp(f) for f in files]
    vs = [load_vec(f, crop) for f in files]
    diffs = []
    for i in range(1, len(vs)):
        d = sum(abs(a - b) for a, b in zip(vs[i - 1], vs[i])) / len(vs[i])
        diffs.append((ts[i], d))

    vals = [d for _, d in diffs]
    print(f'frames={len(files)} min={min(vals):.1f} '
          f'median={statistics.median(vals):.1f} max={max(vals):.1f}')

    W = 10  # ±10 帧作局部窗口
    cands = []
    for i, (t, d) in enumerate(diffs):
        lo, hi = max(0, i - W), min(len(diffs), i + W + 1)
        lm = statistics.median([x[1] for x in diffs[lo:hi]])
        neighbourhood = [x[1] for x in diffs[max(0, i - 2):min(len(diffs), i + 3)]]
        if d > max(lm * args.ratio, 18) and d == max(neighbourhood):
            cands.append((t, d))

    cuts = []
    for t, d in cands:
        if not cuts or t - cuts[-1][0] > 0.5:
            cuts.append((t, d))
        elif d > cuts[-1][1]:
            cuts[-1] = (t, d)

    bounds = [0.0] + [t for t, _ in cuts] + [args.duration]
    shots = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]
    durs = [b - a for a, b in shots]
    print(f'\ncuts={len(cuts)}: ' + ', '.join(f'{t:.1f}' for t, _ in cuts))
    print(f'shots={len(shots)} avg={sum(durs)/len(durs):.2f}s '
          f'min={min(durs):.2f}s max={max(durs):.2f}s')
    for i, (a, b) in enumerate(shots):
        print(f'  #{i+1:02d}  {a:5.1f}-{b:5.1f}s  {b-a:.1f}s')

    # 镜头代表帧拼图
    TW, TH, cols = 300, 150, 4
    cells = []
    for i, (a, b) in enumerate(shots):
        mid = (a + b) / 2
        fp = min(files, key=lambda f: abs(stamp(f) - mid))
        im = Image.open(fp).convert('RGB')
        if crop:
            im = im.crop(crop)
        im = im.resize((TW, TH - 22), Image.LANCZOS)
        c = Image.new('RGB', (TW, TH), '#141414')
        c.paste(im, (0, 22))
        ImageDraw.Draw(c).text((6, 5), f'#{i+1:02d} {a:.1f}-{b:.1f}s ({b-a:.1f}s)',
                               fill='#ffd479')
        cells.append(c)
    rows = (len(cells) + cols - 1) // cols
    sheet = Image.new('RGB', (cols * TW, rows * TH), '#000')
    for i, c in enumerate(cells):
        sheet.paste(c, ((i % cols) * TW, (i // cols) * TH))
    sheet.save(args.out)
    print(f'\nsaved {args.out} {sheet.size}')


if __name__ == '__main__':
    main()
