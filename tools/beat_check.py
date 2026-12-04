# -*- coding: utf-8 -*-
"""Per-beat event verification sheet for 61s long-film fight ledgers.

Unlike a uniform contact sheet (one frame every ~2.7s, which is longer than a
single beat and therefore structurally misses impact moments), this tool draws
two frames from EVERY beat, using a per-segment linear map from story frames to
final-film frames derived from state.json's kept_frames.

Usage:
    python tools/beat_check.py --film <film.mkv> --story <story.json> \
        --state <state.json> --out <sheet.png> [--report <report.json>]

The story must carry per-beat `ir` records (see tools/fight_ir.py). The printed
JSON report lists every beat with its design event, so the sheet can be checked
line by line against the ledger instead of judged by overall impression.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import av
from PIL import Image, ImageDraw


def load_kept(state_path):
    info = json.loads(Path(state_path).read_text(encoding='utf-8'))
    kept = []
    for c in info.get('chunks', []):
        v = c.get('kept_frames')
        if isinstance(v, int) and v > 0:
            kept.append(v)
    if len(kept) < 2:
        raise SystemExit('state.json has no usable kept_frames')
    film_bounds = [0]
    for n in kept:
        film_bounds.append(film_bounds[-1] + n)
    return kept, film_bounds


def story_cuts(story):
    """Recover physical chunk cut points the same way plan_chunks(32) does."""
    # Long-film backend samples 32GB-safe chunks: 7 chunks, boundaries below.
    # Fall back to equal division if the ledger deviates.
    total = story.get('total_frames')
    if not total:
        ends = [c['end_frame'] for c in story['cards']]
        total = max(ends) if ends else 1464
    cuts = [0, 243, 447, 651, 855, 1059, 1263, total]
    if total != 1464:
        cuts = [round(total * x / 1464) for x in cuts]
    return cuts


def map_frame(sf, cuts, film_bounds):
    """Map a story frame into the stitched film frame index."""
    for i in range(len(cuts) - 1):
        if cuts[i] <= sf < cuts[i + 1]:
            s0, s1 = cuts[i], cuts[i + 1]
            f0, f1 = film_bounds[i], film_bounds[i + 1]
            return f0 + (sf - s0) * (f1 - f0) / (s1 - s0)
    return film_bounds[-1] - 1


def collect_frames(film, targets):
    c = av.open(film)
    want = {int(t): None for t in targets}
    n = 0
    for fr in c.decode(video=0):
        if n in want:
            want[n] = Image.fromarray(fr.to_ndarray(format='rgb24'))
        n += 1
        if n > max(want):
            break
    c.close()
    return want, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--film', required=True)
    ap.add_argument('--story', required=True)
    ap.add_argument('--state', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--report')
    ap.add_argument('--phases', default='0.35,0.72')
    args = ap.parse_args()

    story = json.loads(Path(args.story).read_text(encoding='utf-8'))
    kept, film_bounds = load_kept(args.state)
    cuts = story_cuts(story)
    phases = [float(x) for x in args.phases.split(',')]

    beats = []
    for ci, card in enumerate(story['cards'], 1):
        for bi, b in enumerate(card['beats'], 1):
            ir = b.get('ir') or {}
            beats.append(dict(
                card=ci, beat=bi,
                start=b['start_frame'], end=b['end_frame'],
                outcome=ir.get('outcome', '?'),
                reaction=ir.get('receiver_reaction', '?'),
                contact=ir.get('contact', '?'),
                displacement=ir.get('displacement', '?'),
                camera=ir.get('camera', '?'),
            ))

    targets, rows = [], []
    for i, b in enumerate(beats, 1):
        fs = []
        for ph in phases:
            sf = b['start'] + (b['end'] - b['start']) * ph
            ff = map_frame(sf, cuts, film_bounds)
            fs.append(min(film_bounds[-1] - 1, max(0, int(round(ff)))))
        targets.extend(fs)
        rows.append(dict(index=i, film_frames=fs, **{k: b[k] for k in
                    ('card', 'beat', 'start', 'end', 'outcome', 'reaction',
                     'contact', 'displacement', 'camera')}))

    tiles, total = collect_frames(args.film, sorted(set(targets)))
    print('kept_frames:', kept, '| total film frames:', total)
    print('story cuts:', cuts, '| film bounds:', film_bounds)

    TW, TH = 300, 169          # per frame
    BAR, GAP, COLS = 34, 6, 3  # tile = 2 frames wide
    TILE_W = len(phases) * TW + (len(phases) - 1) * GAP
    TILE_H = TH + BAR
    nrows = math.ceil(len(beats) / COLS)
    sheet = Image.new('RGB', (COLS * (TILE_W + GAP), nrows * (TILE_H + GAP)),
                      (18, 18, 22))
    d = ImageDraw.Draw(sheet)
    for i, row in enumerate(rows):
        tx = (i % COLS) * (TILE_W + GAP)
        ty = (i // COLS) * (TILE_H + GAP)
        tag = f"B{row['index']:02d} C{row['card']} {row['outcome']}"
        d.text((tx + 4, ty + 3), tag, fill=(255, 214, 120))
        d.text((tx + 4, ty + 17), row['reaction'][:44], fill=(180, 200, 220))
        for j, ff in enumerate(row['film_frames']):
            im = tiles.get(ff)
            if im is None:
                continue
            im = im.resize((TW, TH))
            sheet.paste(im, (tx + j * (TW + GAP), ty + BAR))
            d.text((tx + j * (TW + GAP) + 4, ty + BAR + 3),
                   f'f{ff}', fill=(255, 255, 255))
    sheet.save(args.out)
    print('saved:', args.out, '| beats:', len(beats))

    report = dict(film=args.film, story=args.story, kept_frames=kept,
                  film_bounds=film_bounds, story_cuts=cuts,
                  phases=phases, beats=rows,
                  note='Per-segment linear story->film frame map; approximate, '
                       'since the model does not preserve exact frame timing.')
    if args.report:
        Path(args.report).write_text(json.dumps(report, ensure_ascii=False,
                                                indent=2), encoding='utf-8')
        print('report:', args.report)
    return 0


if __name__ == '__main__':
    sys.exit(main())
