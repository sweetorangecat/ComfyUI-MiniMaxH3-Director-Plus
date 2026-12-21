#!/usr/bin/env python3
"""V8.3 混合账本：人物镜走 REF2VA（挂定妆参考图），空镜走 T2VA（不挂参考图）。

V8 系的 `v8_build_ledger.py` 只能出 REF2VA，空镜被迫挂一张人物定妆图
（V8.2 镜 06 水柱前冒出红衣女子、镜 11 红幕布里站了黑衣人，就是参考图被
「空间连续性」吸进画面）。本版按 `shot.h3_mode` 分流：
  * ref2va → 复用 v8_build_ledger.build_one（参考图 31..39、无首尾帧）
  * t2va   → 复用 build_fengyunjue_v6.build_one（删全部媒体节点、无参考图）
两种分支共用同一 seed_base 与输出前缀，文件名仍为 `<prefix>_<id>`。

用法：
  python3 tools/v8_3_build_ledger.py --probe     # 6 镜定点验证
  python3 tools/v8_3_build_ledger.py             # 30 镜全量
"""
from __future__ import annotations
import argparse, importlib.util, json
from argparse import Namespace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'tools' / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


b6 = _load('b6', 'build_fengyunjue_v6.py')
v8l = _load('v8l', 'v8_build_ledger.py')

SHOTS = ROOT / 'templates' / 'fengyunjue_v8_3_39s_shots.json'


def build_one(shot, seed_base, prefix):
    if shot['flow']['mode'] == 'T2VA':
        return b6.build_one(shot, Namespace(aspect='16:9', voice_mode='none', audio='',
                                            seed_base=seed_base, prefix=prefix))
    return v8l.build_one(shot, Namespace(seed_base=seed_base, prefix=prefix))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shots-json', default=str(SHOTS))
    ap.add_argument('--probe', action='store_true', help='只出 6 镜定点验证')
    ap.add_argument('--out', default='')
    ap.add_argument('--prefix', default='')
    a = ap.parse_args()
    src = Path(a.shots_json).resolve()
    data = json.loads(src.read_text(encoding='utf-8'))
    shots = data['shots']
    if a.probe:
        ids = set(data.get('probe_ids', []))
        shots = [s for s in shots if s['id'] in ids]
    out = Path(a.out) if a.out else ROOT / 'output' / ('v8_3_probe' if a.probe else 'v8_3_full')
    prefix = a.prefix or ('FYJ83P' if a.probe else 'FYJ83')
    seed_base = 11000
    out.mkdir(parents=True, exist_ok=True)

    manifest = dict(title='风云决 V8.3 混合模式账本（REF2VA + T2VA 空镜）',
                    source=str(src.relative_to(ROOT)),
                    mechanism='REF2VA 26 shots + T2VA 4 empty shots; no first frame',
                    mode='mixed', voice_mode='none',
                    aspect='16:9 / 1344x768 / 768p H3',
                    seed_base=seed_base, prefix=prefix, shots=[])
    for s in shots:
        d = build_one(s, seed_base, prefix)
        (out / f"{s['id']}.json").write_text(json.dumps(d, ensure_ascii=False, indent=2),
                                             encoding='utf-8')
        manifest['shots'].append(dict(
            id=s['id'], mode=s['flow']['mode'], h3_mode=s['h3_mode'],
            profile=s['flow']['community_lora_profile'],
            reference_images=s['flow']['reference_images'],
            casts=s['cast_pictures'], seed=seed_base + int(s['id']),
            prefix=f"{prefix}_{s['id']}", link=s['link']))
    (out / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                       encoding='utf-8')
    print('OK', len(shots), '账本 →', out, 'prefix', prefix)
    print('REF2VA', sum(1 for s in shots if s['flow']['mode'] == 'REF2VA'),
          'T2VA', sum(1 for s in shots if s['flow']['mode'] == 'T2VA'))


if __name__ == '__main__':
    main()
