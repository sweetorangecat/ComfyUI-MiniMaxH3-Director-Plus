#!/usr/bin/env python3
"""用 V6-H3 的官方结构提示词 + flow 字段组装 ComfyUI /prompt 账本。

默认产出 3 个「原片语法」探针镜（01 繁华街市 / 61 万道金光 / 84 八侠集结）。

voice_mode 默认 none：H3 依据 overall_soundscape / non_diegetic_music 原生生成
与画面语义关联的音轨，这是主路线。--voice-mode audio_reuse 仅为对照实验：
把上传音频直接 mux 成输出音轨、绕过 H3 波形（见 nodes/stream_output.py:1505），
不是「让模型听到原曲」的音画对齐手段。

--aspect 21:10 是未实测画幅实验（CUSTOM 21/10 + 0.83 MP）；默认 16:9 与
V4 已成功出片账本逐字段一致，避免把画幅实验和提示词改造混在同一批探针。

用法：
  python3 tools/build_fengyunjue_v6.py --shots 01,61,84 --out output/v6_probe
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE_API = ROOT / 'templates' / 'u11_api.json'
SHOTS = ROOT / 'templates' / 'fengyunjue_v6_h3_shots.json'
MEDIA_NODES = {'12', '13', '25', '26', '27', '31', '32', '33', '34', '35', '36', '37', '38', '39'}


def validate_refs(d: dict) -> None:
    bad = []
    for nid, node in d.items():
        for key, val in node.get('inputs', {}).items():
            if isinstance(val, list) and len(val) == 2 and isinstance(val[0], str) \
                    and val[0].isdigit() and val[0] not in d:
                bad.append(f'node {nid}.{key} -> missing {val[0]}')
    if bad:
        raise SystemExit('悬空引用: ' + '; '.join(bad))


def build_one(shot: dict, args) -> dict:
    d = json.loads(BASE_API.read_text(encoding='utf-8'))
    n10 = d['10']['inputs']
    f = shot['flow']
    n10['mode'] = f['mode']
    n10['prompt'] = shot['h3_prompt']
    n10['duration'] = f['duration']
    aspect = args.aspect
    if aspect == '21:10':
        n10['aspect_ratio'], n10['custom_width'], n10['custom_height'] = 'CUSTOM', 21, 10
        n10['resolution_preset'], n10['width'], n10['height'] = '0.83 MP', 1344, 640
    else:
        n10['aspect_ratio'], n10['custom_width'], n10['custom_height'] = '16:9', 16, 9
        n10['resolution_preset'], n10['width'], n10['height'] = '768p H3', 1344, 768
    n10['community_lora_profile'] = f['community_lora_profile']
    n10['performance_preset'] = f['performance_preset']
    n10['voice_mode'] = args.voice_mode
    n10['motion_smoothing'] = f['motion_smoothing']
    n10['postprocess_mode'] = f['postprocess_mode']
    n10['target_dialogue'] = f['target_dialogue']
    n10['timeline_data'] = f['timeline_data']
    n10['seed'] = args.seed_base + int(shot['id'])

    keep_audio = args.voice_mode == 'audio_reuse'
    if keep_audio:
        # 对照实验：节点 13 LoadAudio 同时接 10.voice_reference_audio 与
        # 24.audio_override，才是 director.py + api/template.py 认可的
        # 「完整复用上传音频」链路（否则 audio_reuse_audio 为 None，分支不生效）。
        d['13']['inputs']['audio'] = args.audio
        n10['voice_reference_audio'] = ['13', 0]
        d['24']['inputs']['audio_override'] = ['13', 0]
        for nid in MEDIA_NODES - {'13'}:
            d.pop(nid, None)
        if '27' not in d:
            d['16']['inputs'].pop('generated_voice_audio', None)
        for k in [k for k in list(n10) if k.startswith(('last_image', 'reference_image'))]:
            n10.pop(k, None)
        if f['mode'] != 'I2VA':
            d.pop('11', None)
            n10.pop('first_image', None)
    else:
        for nid in MEDIA_NODES:
            d.pop(nid, None)
        if '27' not in d:
            d['16']['inputs'].pop('generated_voice_audio', None)
        if f['mode'] != 'I2VA':
            d.pop('11', None)
            for k in [k for k in list(n10) if k.startswith(('first_image', 'last_image', 'reference_image'))]:
                n10.pop(k, None)
        else:
            d['11']['inputs']['image'] = f['first_image']
            for k in [k for k in list(n10) if k.startswith(('last_image', 'reference_image'))]:
                n10.pop(k, None)

    d['18']['inputs']['noise_seed'] = args.seed_base + int(shot['id'])
    d['24']['inputs']['filename_prefix'] = f"{args.prefix}_{shot['id']}"
    validate_refs(d)
    return d


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--shots', default='01,61,84', help='镜号，逗号分隔；all 为 90 镜')
    p.add_argument('--out', default='output/v6_probe')
    p.add_argument('--seed-base', type=int, default=20261215)
    p.add_argument('--voice-mode', default='none', choices=['none', 'audio_reuse'])
    p.add_argument('--audio', default='风云决.m4a', help='ComfyUI input 目录里的音频文件名')
    p.add_argument('--aspect', default='16:9', choices=['16:9', '21:10'])
    p.add_argument('--prefix', default='FYJ6', help='输出文件名前缀（A/B 重出时换前缀避免覆盖）')
    args = p.parse_args()

    data = json.loads(SHOTS.read_text(encoding='utf-8'))
    by_id = {s['id']: s for s in data['shots']}
    ids = list(by_id) if args.shots == 'all' else [x.strip() for x in args.shots.split(',')]
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    manifest = dict(title='风云决 V6-H3 探针账本', source='templates/fengyunjue_v6_h3_shots.json',
                    voice_mode=args.voice_mode, aspect=args.aspect, seed_base=args.seed_base, shots=[])
    for sid in ids:
        s = by_id[sid]
        d = build_one(s, args)
        (out / f'{sid}.json').write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding='utf-8')
        manifest['shots'].append(dict(id=sid, t_in=s['t_in'], dur=s['dur'],
                                      mode=s['flow']['mode'],
                                      profile=s['flow']['community_lora_profile'],
                                      first_image=s['flow']['first_image'],
                                      prompt_chars=len(s['h3_prompt'])))
    (out / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'OK {len(ids)} 个账本 -> {out}')
    for m in manifest['shots']:
        print(f"  {m['id']} {m['mode']:5s} {m['profile']:10s} prompt={m['prompt_chars']}字")


if __name__ == '__main__':
    main()
