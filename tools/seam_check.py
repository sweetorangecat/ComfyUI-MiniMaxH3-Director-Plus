# -*- coding: utf-8 -*-
"""Long-film seam inspector: visual contact sheet + objective jump metric.

Usage: python3 seam_check.py <film.mkv> <state.json> <out_dir>
"""
import json
import os
import sys

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SMALL = (160, 90)      # for diff metric
TILE = (320, 180)      # for contact sheet
HALF = 3               # frames to show on each side of a seam
STRIDE = 2             # sample every Nth frame around the seam


def load_seams(state_path, total_frames):
    """Recover per-segment kept-frame counts from state.json.

    state.json is authoritative: the backend records the real freeze-safe
    kept_frames per segment. `total_frames` may be None when the container
    does not expose a frame count (Matroska commonly reports 0); in that case
    never second-guess the state with a hardcoded 1579 geometry.
    """
    info = json.load(open(state_path, encoding='utf-8'))
    kept = None
    for key in ('chunks', 'segments'):
        records = info.get(key) or []
        vals = []
        for r in records:
            if not isinstance(r, dict):
                continue
            for k in ('kept_frames', 'visible_frames', 'frames'):
                if isinstance(r.get(k), int) and r[k] > 0:
                    vals.append(r[k]); break
        if len(vals) >= 2:
            kept = vals; break
    if kept is None:
        kept = [259] + [220] * 6
        if total_frames:
            kept[-1] = max(1, total_frames - sum(kept[:-1]))
        print('[warn] kept_frames not found in state, using fallback geometry')
    elif total_frames and abs(sum(kept) - total_frames) > 40:
        print(f'[warn] state kept total {sum(kept)} differs from header {total_frames}; trusting state')
    seams = []
    acc = 0
    for n in kept[:-1]:
        acc += n
        seams.append(acc)
    print('segments:', kept, 'total', sum(kept))
    print('seam frames:', seams)
    return seams


def main():
    film, state_path, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(out_dir, exist_ok=True)

    container = av.open(film)
    vstream = container.streams.video[0]
    total = vstream.frames or 0
    # Matroska headers often report 0 frames; pass None so state.json stays
    # authoritative instead of being overridden by the old 1579 fallback.
    seams = load_seams(state_path, total if total > 0 else None)

    wanted = {}
    for i, s in enumerate(seams):
        for f in range(s - HALF * STRIDE, s + HALF * STRIDE + 1, STRIDE):
            if 0 <= f < (total or 10 ** 9) and f != s - 0:
                wanted.setdefault(f, []).append(i)
    # always include the exact last frame before and first frame after each seam
    for i, s in enumerate(seams):
        for f in (s - 1, s):
            if 0 <= f < (total or 10 ** 9):
                wanted.setdefault(f, []).append(i)

    prev_small = None
    diffs = []
    tiles = {}
    frame_no = 0
    for frame in container.decode(video=0):
        img = frame.to_ndarray(format='rgb24')
        pil = Image.fromarray(img)
        small = np.asarray(pil.resize(SMALL).convert('L'), dtype=np.int16)
        if prev_small is not None:
            diffs.append(float(np.abs(small - prev_small).mean()))
        prev_small = small
        if frame_no in wanted:
            tiles[frame_no] = pil.resize(TILE).copy()
        frame_no += 1
    container.close()
    if total and frame_no != total:
        print(f'[info] decoded {frame_no} frames, header said {total}')

    arr = np.asarray(diffs, dtype=float)
    baseline = float(np.median(arr))
    p95 = float(np.percentile(arr, 95))
    print(f'adjacent-frame diff: median={baseline:.3f} mean={arr.mean():.3f} '
          f'p95={p95:.3f} max={arr.max():.3f} (n={len(arr)})')
    print('\nseam           diff@seam   ratio/median   ratio/p95   verdict')
    rows = []
    for i, s in enumerate(seams):
        # diff index s-1 is the transition from frame s-1 -> frame s
        idx = s - 1
        d = float(arr[idx]) if 0 <= idx < len(arr) else float('nan')
        r_med = d / baseline if baseline else 0
        r_p95 = d / p95 if p95 else 0
        verdict = 'OK' if r_med <= 2.0 else ('WATCH' if r_med <= 3.0 else 'JUMP')
        print(f'  seam {i+1} @ {s:4d}   {d:8.3f}   {r_med:10.2f}   {r_p95:9.2f}   {verdict}')
        rows.append((i, s, d, r_med, r_p95, verdict))

    # ---- contact sheet: one row per seam ----
    cols = HALF * 2 + 2
    cell_w, cell_h = TILE[0], TILE[1] + 24
    sheet = Image.new('RGB', (cols * cell_w, len(seams) * (cell_h + 26)), (24, 24, 28))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 14)
    except Exception:
        font = ImageFont.load_default()
    for i, s in enumerate(seams):
        y0 = i * (cell_h + 26)
        d = rows[i][2]; verdict = rows[i][5]
        draw.text((8, y0 + 4),
                  f'SEAM {i+1}  @ frame {s}   diff={d:.2f}  (median {baseline:.2f}, {d/baseline:.2f}x)   {verdict}',
                  fill=(240, 200, 90) if verdict != 'OK' else (140, 220, 150), font=font)
        frames_row = [s - HALF * STRIDE + k * STRIDE for k in range(HALF * 2)]
        frames_row += [s - 1, s]
        for j, f in enumerate(frames_row):
            x = j * cell_w
            tile = tiles.get(f)
            if tile is not None:
                sheet.paste(tile, (x, y0 + 26))
            label = f'{"BEFORE" if f < s else "AFTER "} {f}'
            draw.text((x + 6, y0 + 26 + TILE[1] + 3), label,
                      fill=(255, 255, 255) if abs(f - s) <= 1 else (150, 150, 160), font=font)
            if f == s:
                draw.rectangle([x, y0 + 26, x + cell_w - 1, y0 + 26 + TILE[1] - 1],
                               outline=(255, 90, 90), width=3)

    sheet_path = os.path.join(out_dir, 'seam_contact_sheet.png')
    sheet.save(sheet_path)
    report_path = os.path.join(out_dir, 'seam_report.json')
    json.dump({
        'film': film, 'total_frames': frame_no, 'seams': seams,
        'baseline_median': baseline, 'p95': p95,
        'rows': [dict(seam=i + 1, frame=s, diff=d, ratio_median=r_med,
                      ratio_p95=r_p95, verdict=v) for i, s, d, r_med, r_p95, v in rows],
    }, open(report_path, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print('\nsaved:', sheet_path, report_path)


if __name__ == '__main__':
    main()
