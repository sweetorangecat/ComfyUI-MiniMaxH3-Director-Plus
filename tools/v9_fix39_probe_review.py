#!/usr/bin/env python3
"""V9 39 镜短剑残留收敛：同 seed A/B/C 4 帧接触表 + 核图 + 机器指标档。

用法（先由远端 frames.sh 产出 frames.tgz 与 mad.json 并拉回本地）：
  /Users/daweibamao/miniconda3/bin/python tools/v9_fix39_probe_review.py \
      --frames /tmp/wf_report/v9fframes --mad /tmp/wf_report/v9f_mad.json

产出：
  docs/assets/风云决-V9-39镜短剑收敛-ABC-4帧接触表.jpg
  docs/assets/风云决-V9-39镜短剑收敛-ABC-逐镜放大核图.jpg
  docs/assets/风云决-V9-39镜短剑收敛-ABC结论.json（定性字段先留空，由复核人补）
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / 'docs' / 'assets'
IDS = ['A39', 'B39', 'C39']
TS = ['0.5', '1.5', '2.5', '3.5']
LABEL = {
    'A39': 'A 基线 贴胸护格姿态法 (REF2VA / V8.4 21C 口径)',
    'B39': 'B 贴身近景 + 入木几何约束 (REF2VA 单变量 CORE)',
    'C39': 'C 换 T2VA 道具特写 (不挂无兵器的定妆图)',
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', default='/tmp/wf_report/v9fframes')
    ap.add_argument('--mad', default='/tmp/wf_report/v9f_mad.json')
    a = ap.parse_args()
    F, M = Path(a.frames), Path(a.mad)
    mad = json.loads(M.read_text(encoding='utf-8')) if M.exists() else {}
    missing = [f'{i}_{t}.jpg' for i in IDS for t in TS if not (F / f'{i}_{t}.jpg').exists()]
    if missing:
        print('MISSING_FRAMES', missing, 'count=', len(missing))

    W, H, PAD, LEFT = 400, 225, 6, 250
    sheet = Image.new('RGB', (LEFT + 4 * (W + PAD) + 8, len(IDS) * (H + 30) + 34), (18, 18, 18))
    d = ImageDraw.Draw(sheet)
    d.text((8, 8), 'V9 shot39 short-sword fix | same seed 12039 | A/B/C | 0.5/1.5/2.5/3.5s',
           fill=(255, 214, 110))
    for r, sid in enumerate(IDS):
        y = 30 + r * (H + 30)
        m = mad.get(sid, {})
        d.text((6, y + 20), LABEL[sid], fill=(255, 214, 110))
        d.text((6, y + 44), 'mean %.2f  early1.5s %.2f'
               % (m.get('mean', 0), m.get('early1_5s', 0)), fill=(170, 220, 255))
        d.text((6, y + 62), 'half %s' % (m.get('half_sec', [])[:8]), fill=(170, 220, 255))
        for c, t in enumerate(TS):
            p = F / f'{sid}_{t}.jpg'
            im = Image.open(p).convert('RGB').resize((W, H), Image.LANCZOS) if p.exists() \
                else Image.new('RGB', (W, H), (40, 40, 40))
            x = LEFT + c * (W + PAD)
            sheet.paste(im, (x, y))
            d.text((x + 5, y + 4), f'{t}s', fill=(255, 214, 110))
    out1 = ASSETS / '风云决-V9-39镜短剑收敛-ABC-4帧接触表.jpg'
    sheet.save(out1, quality=93)
    print('CONTACT', out1, sheet.size)

    CW, CH = 2 * 460 + 20, len(IDS) * (2 * 260 + 46)
    zoom = Image.new('RGB', (CW, CH), (18, 18, 18))
    dz = ImageDraw.Draw(zoom)
    for r, sid in enumerate(IDS):
        gy = r * (2 * 260 + 46)
        dz.text((8, gy + 4), LABEL[sid], fill=(255, 214, 110))
        for k, t in enumerate(TS):
            p = F / f'{sid}_{t}.jpg'
            im = Image.open(p).convert('RGB').resize((460, 259), Image.LANCZOS) if p.exists() \
                else Image.new('RGB', (460, 259), (40, 40, 40))
            x, y = 10 + (k % 2) * 470, gy + 22 + (k // 2) * 260
            zoom.paste(im, (x, y))
            dz.text((x + 6, y + 6), f'{t}s', fill=(255, 214, 110))
    out2 = ASSETS / '风云决-V9-39镜短剑收敛-ABC-逐镜放大核图.jpg'
    zoom.save(out2, quality=92)
    print('ZOOM', out2, zoom.size)

    doc = {
        'title': '风云决·群侠 V9 39 镜短剑残留同 seed A/B/C 机制对照',
        'prefix': 'FYJ9F', 'seed': 12039, 'duration': 4,
        'source_shots': 'templates/fengyunjue_v9_ep2_40s_shots.json',
        'source_ledger': 'output/v9_ep2_ledger/39.json',
        'probe_compiler': 'tools/v9_fix39_probe.py',
        'variants': {
            'A39': '原句复跑基线：贴胸 + 护格可辨 + 不举过肩 + 左手空（V8.4 21 镜 C 版口径）',
            'B39': '单变量只换 CORE：贴身近景 + 刀尖入木 + 一臂可及的几何约束',
            'C39': '换机制：T2VA 道具特写，不挂无兵器的 linghuchong_v4.jpg',
        },
        'variables': 'seed / 参考图 / BG / CAM / 声音段 / TAIL 全不动；A/B 仅 CORE 一句替换',
        'metrics': mad,
        'contact_sheet': str(out1.relative_to(ROOT)),
        'zoom_sheet': str(out2.relative_to(ROOT)),
        'observations': {},
        'winner': '',
        'conclusion': '',
        'boundary': '3 镜单次非受控出片，源片段口径；同 seed 仅能比较机制是否兑现，'
                    '不能宣称统计显著提升。',
    }
    out3 = ASSETS / '风云决-V9-39镜短剑收敛-ABC结论.json'
    out3.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding='utf-8')
    print('JSON', out3)
    for sid in IDS:
        m = mad.get(sid)
        print('  %s %s' % (sid, ('mean=%.2f early=%.2f half=%s' % (
            m['mean'], m['early1_5s'], m['half_sec'][:6])) if m else 'MISSING'))


if __name__ == '__main__':
    main()
