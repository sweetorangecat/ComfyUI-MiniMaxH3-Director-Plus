#!/usr/bin/env python3
"""V9 第3集五镜探针：4 帧接触表 + 逐镜核图 + 机器指标档。

用法（先由远端 frames.sh 产出 frames.tgz 与 mad.json 并拉回本地）：
  /Users/daweibamao/miniconda3/bin/python tools/v9_ep3_probe_review.py \
      --frames /tmp/wf_report/v9e3frames --mad /tmp/wf_report/v9e3_mad.json

产出：
  docs/assets/风云决-V9-第三集五镜探针-4帧接触表.jpg
  docs/assets/风云决-V9-第三集五镜探针-逐镜放大核图.jpg
  docs/assets/风云决-V9-第三集五镜探针结论.json（定性字段先留空，由复核人补）
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / 'docs' / 'assets'
IDS = ['61', '63', '85', '88', '90']
TS = ['0.5', '1.5', '2.5', '3.5']
LABEL = {
    '61': '61 集首钩子 掀帘入场 (REF2VA linghuchong)',
    '63': '63 短剑 入木几何约束 (REF2VA, 39胜出机制)',
    '85': '85 动作峰值 水柱/旗/灯同拍 (T2VA 远景)',
    '88': '88 道具特写 短剑落石台 (T2VA 空镜)',
    '90': '90 结局空镜 灯灭露台 (T2VA 空镜)',
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', default='/tmp/wf_report/v9e3frames')
    ap.add_argument('--mad', default='/tmp/wf_report/v9e3_mad.json')
    a = ap.parse_args()
    F, M = Path(a.frames), Path(a.mad)
    mad = json.loads(M.read_text(encoding='utf-8')) if M.exists() else {}
    missing = [f'{i}_{t}.jpg' for i in IDS for t in TS if not (F / f'{i}_{t}.jpg').exists()]
    if missing:
        print('MISSING_FRAMES', missing[:10], 'count=', len(missing))

    W, H, PAD, LEFT = 400, 225, 6, 230
    sheet = Image.new('RGB', (LEFT + 4 * (W + PAD) + 8, len(IDS) * (H + 30) + 34), (18, 18, 18))
    d = ImageDraw.Draw(sheet)
    d.text((8, 8), 'V9 EP3 5-shot probe | 0.5 / 1.5 / 2.5 / 3.5s | MAD by 0.5s bucket',
           fill=(255, 214, 110))
    for r, sid in enumerate(IDS):
        y = 30 + r * (H + 30)
        m = mad.get(sid, {})
        d.text((6, y + 20), LABEL[sid], fill=(255, 214, 110))
        d.text((6, y + 44), 'mean %.2f  early1.5s %.2f' % (m.get('mean', 0), m.get('early1_5s', 0)),
               fill=(170, 220, 255))
        d.text((6, y + 62), 'half %s' % (m.get('half_sec', [])[:8]), fill=(170, 220, 255))
        for c, t in enumerate(TS):
            p = F / f'{sid}_{t}.jpg'
            im = Image.open(p).convert('RGB').resize((W, H), Image.LANCZOS) if p.exists() \
                else Image.new('RGB', (W, H), (40, 40, 40))
            x = LEFT + c * (W + PAD)
            sheet.paste(im, (x, y))
            d.text((x + 5, y + 4), f'{t}s', fill=(255, 214, 110))
    out1 = ASSETS / '风云决-V9-第三集五镜探针-4帧接触表.jpg'
    sheet.save(out1, quality=93)
    print('CONTACT', out1, sheet.size)

    # 逐镜放大核图：每镜 2x2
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
    out2 = ASSETS / '风云决-V9-第三集五镜探针-逐镜放大核图.jpg'
    zoom.save(out2, quality=92)
    print('ZOOM', out2, zoom.size)

    doc = {
        'title': '风云决·群侠 V9 第3集 五镜探针复核',
        'prefix': 'FYJ9E3', 'seed_base': 12000, 'duration': 4,
        'source_shots': 'templates/fengyunjue_v9_ep3_40s_shots.json',
        'source_ledger': 'output/v9_ep3_ledger/',
        'probe_ids': IDS,
        'mechanism_coverage': {
            '61': '集首钩子 / REF2VA 单参考 / 掀帘一次性动作 / 固定距离不转圈',
            '63': 'REF2VA 单参考 / 39 镜 B 版胜出的贴身近景 + 入木 + within one forearm\'s reach 几何约束',
            '85': 'T2VA 远景 / 三元素同一拍 / 前半峰值后半散开 / 远景小剪影不锁脸',
            '88': 'T2VA 道具特写 / 一次性落剑 / 无人声明 / 86-88 字幕错位裁决的画面证据',
            '90': 'T2VA 空镜 / 集尾留白 / 灯灭一次性动作 / 干净字卡落点',
        },
        'metrics': mad,
        'contact_sheet': str(out1.relative_to(ROOT)),
        'zoom_sheet': str(out2.relative_to(ROOT)),
        'observations': {},   # 复核人按镜补定性判断
        'conclusion': '',     # 复核人补
        'boundary': '5 镜单次非受控出片，源片段口径；不可与成片逐帧 MAD 直接互换。',
    }
    out3 = ASSETS / '风云决-V9-第三集五镜探针结论.json'
    out3.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding='utf-8')
    print('JSON', out3)
    for sid in IDS:
        m = mad.get(sid)
        print('  %s %s' % (sid, ('mean=%.2f early=%.2f half=%s' % (
            m['mean'], m['early1_5s'], m['half_sec'][:6])) if m else 'MISSING'))


if __name__ == '__main__':
    main()
