#!/usr/bin/env python3
"""V7 · 39s 单遍验证片：把 fengyunjue_v7_39s_shots.json 组流成 ComfyUI /prompt 账本。

复用 build_fengyunjue_v6.build_one（已验证：16:9 / 768p H3 / voice_mode=none /
I2VA 首帧节点 11 / 零悬空引用）。
用法： python3 tools/build_fengyunjue_v7.py
"""
from __future__ import annotations
import importlib.util, json, argparse
from argparse import Namespace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location('b6', ROOT / 'tools' / 'build_fengyunjue_v6.py')
b6 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b6)

SHOTS = ROOT / 'templates' / 'fengyunjue_v7_39s_shots.json'
OUT = ROOT / 'output' / 'v7_probe'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shots-json', default=str(SHOTS), help='镜头 JSON 路径')
    ap.add_argument('--out', default=str(OUT), help='账本输出目录')
    ap.add_argument('--prefix', default='FYJ7', help='输出文件名前缀')
    a = ap.parse_args()
    src = Path(a.shots_json).resolve()
    out = Path(a.out)
    data = json.loads(src.read_text(encoding='utf-8'))
    shots = data['shots']
    out.mkdir(parents=True, exist_ok=True)
    args = Namespace(aspect='16:9', voice_mode='none', audio='',
                     seed_base=9000, prefix=a.prefix)
    manifest = dict(title='风云决 V7 系 39s 验证片账本', source=str(src.relative_to(ROOT)),
                    voice_mode='none', aspect='16:9 / 1344x768 / 768p H3',
                    seed_base=args.seed_base, prefix=a.prefix, shots=[])
    for s in shots:
        d = b6.build_one(s, args)
        (out / f"{s['id']}.json").write_text(json.dumps(d, ensure_ascii=False, indent=2),
                                             encoding='utf-8')
        manifest['shots'].append(dict(
            id=s['id'], mode=s['flow']['mode'], h3_mode=s['h3_mode'],
            profile=s['flow']['community_lora_profile'],
            first_image=s['flow']['first_image'],
            seed=args.seed_base + int(s['id']),
            prefix=f"{a.prefix}_{s['id']}", link=s['link']))
    (out / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                      encoding='utf-8')
    print('OK', len(shots), '账本 →', out)
    print('I2VA', sum(1 for s in shots if s['h3_mode'] == 'i2va'),
          'T2VA', sum(1 for s in shots if s['h3_mode'] == 't2va'),
          'combat', sum(1 for s in shots if s['flow']['community_lora_profile'] == 'combat'))


if __name__ == '__main__':
    main()
