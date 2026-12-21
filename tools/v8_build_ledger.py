#!/usr/bin/env python3
"""V8 · 把 REF2VA 镜头表组流成 ComfyUI /prompt 账本。

与 build_fengyunjue_v6.build_one 的差别：
  * mode=REF2VA，不接 first_image / last_image（节点 11/12 删除）
  * 逐镜把 1–3 张定妆图接到 reference_image_1..N（LoadImage 31..39）
  * 其余 reference_image 槽与 MEDIA_NODES 全部删除，保证零悬空引用
  * 六段式提示词直接交给导演节点（is_structured_reference_prompt 命中，
    走 _augment_structured_prompt 而非 build_reference_prompt 重建）

用法：
  python3 tools/v8_build_ledger.py --probe          # 8 镜机制探针
  python3 tools/v8_build_ledger.py                  # 30 镜全量
"""
from __future__ import annotations
import argparse, json, re
from argparse import Namespace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE_API = ROOT / 'templates' / 'u11_api.json'
SHOTS = ROOT / 'templates' / 'fengyunjue_v8_39s_ref2va_shots.json'
MEDIA_NODES = {'12', '13', '25', '26', '27', '31', '32', '33', '34', '35', '36', '37', '38', '39'}
REF_NODES = {i: str(30 + i) for i in range(1, 10)}


def validate_refs(d):
    bad = []
    for nid, node in d.items():
        for key, val in node.get('inputs', {}).items():
            if isinstance(val, list) and len(val) == 2 and isinstance(val[0], str) \
                    and val[0].isdigit() and val[0] not in d:
                bad.append(f'node {nid}.{key} -> missing {val[0]}')
    if bad:
        raise SystemExit('悬空引用: ' + '; '.join(bad))


def build_one(shot, args):
    d = json.loads(BASE_API.read_text(encoding='utf-8'))
    n10 = d['10']['inputs']
    f = shot['flow']
    refs = f['reference_images']
    assert 1 <= len(refs) <= 9, f"reference count out of range: {shot['id']}"

    n10['mode'] = 'REF2VA'
    n10['prompt'] = shot['h3_prompt']
    n10['duration'] = f['duration']
    n10['aspect_ratio'], n10['custom_width'], n10['custom_height'] = '16:9', 16, 9
    n10['resolution_preset'], n10['width'], n10['height'] = '768p H3', 1344, 768
    n10['community_lora_profile'] = f['community_lora_profile']
    n10['performance_preset'] = f['performance_preset']
    n10['voice_mode'] = 'none'
    n10['motion_smoothing'] = f['motion_smoothing']
    n10['postprocess_mode'] = f['postprocess_mode']
    n10['target_dialogue'] = f['target_dialogue']
    n10['timeline_data'] = f['timeline_data']
    n10['seed'] = args.seed_base + int(shot['id'])

    # 首/尾帧端点：REF2VA 不把上传顺序当硬端点
    d.pop('11', None)
    d.pop('12', None)
    for key in ('first_image', 'last_image'):
        n10.pop(key, None)

    # 媒体节点只留本镜用到的参考图槽
    keep = {REF_NODES[i] for i in range(1, len(refs) + 1)}
    for nid in MEDIA_NODES - keep:
        d.pop(nid, None)
    for i in range(1, len(refs) + 1):
        d[REF_NODES[i]]['inputs']['image'] = refs[i - 1]
        n10[f'reference_image_{i}'] = [REF_NODES[i], 0]
    for i in range(len(refs) + 1, 10):
        n10.pop(f'reference_image_{i}', None)

    if '27' not in d:
        d['16']['inputs'].pop('generated_voice_audio', None)
    d['18']['inputs']['noise_seed'] = args.seed_base + int(shot['id'])
    d['24']['inputs']['filename_prefix'] = f"{args.prefix}_{shot['id']}"
    validate_refs(d)
    return d


def validate_shot_contract(shot, d, seen_seeds):
    """生成前一致性校验：只诊断并阻止写出，不改任何生成参数或提示词。

    对应前端「参考图已重新编号，请检查提示词中的 <Picture N> 引用」的提示，
    在账本侧把提示词编号、LoadImage 接线、端点残留与每镜独立 seed 一次性核清。
    """
    problems = []
    sid = shot['id']
    n10 = d['10']['inputs']
    refs = shot['flow']['reference_images']
    expected = set(range(1, len(refs) + 1))
    used = {int(m) for m in re.findall(r'<Picture\s+(\d+)>', shot['h3_prompt'])}
    if used != expected:
        problems.append(f'{sid}: 提示词 <Picture N> 编号 {sorted(used)} 与本镜参考图 {sorted(expected)} 不一致')
    bound = {int(key.rsplit('_', 1)[1]) for key, value in n10.items()
             if re.fullmatch(r'reference_image_\d+', key) and isinstance(value, list)}
    if bound != expected:
        problems.append(f'{sid}: reference_image_* 接线 {sorted(bound)} 与参考图 {sorted(expected)} 不一致')
    if 'first_image' in n10 or 'last_image' in n10:
        problems.append(f'{sid}: REF2VA 仍残留首尾帧端点输入')
    if n10.get('mode') != 'REF2VA':
        problems.append(f'{sid}: mode 不是 REF2VA')
    seed = n10.get('seed')
    if seed in seen_seeds:
        problems.append(f'{sid}: seed {seed} 与镜 {seen_seeds[seed]} 重复；本链按每镜独立 seed 设计')
    seen_seeds[seed] = sid
    for i, ref in enumerate(refs, 1):
        node = d.get(REF_NODES[i])
        if not node or node['inputs'].get('image') != ref:
            problems.append(f'{sid}: LoadImage {REF_NODES[i]} 未指向 {ref}')
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shots-json', default=str(SHOTS))
    ap.add_argument('--probe', action='store_true', help='只出机制探针镜')
    ap.add_argument('--out', default='')
    ap.add_argument('--prefix', default='')
    a = ap.parse_args()
    src = Path(a.shots_json).resolve()
    data = json.loads(src.read_text(encoding='utf-8'))
    shots = data['shots']
    ids = set(data.get('probe_ids', []))
    if a.probe:
        shots = [s for s in shots if s['id'] in ids]
    out = Path(a.out) if a.out else ROOT / 'output' / ('v8_probe' if a.probe else 'v8_full')
    prefix = a.prefix or ('FYJ8P' if a.probe else 'FYJ8')
    out.mkdir(parents=True, exist_ok=True)
    args = Namespace(seed_base=11000, prefix=prefix)

    manifest = dict(title='风云决 V8 REF2VA 账本', source=str(src.relative_to(ROOT)),
                    mechanism='REF2VA costume references, no first frame',
                    mode='REF2VA', voice_mode='none',
                    aspect='16:9 / 1344x768 / 768p H3',
                    seed_base=args.seed_base, prefix=prefix, shots=[])
    built = []
    problems = []
    seen_seeds = {}
    for s in shots:
        d = build_one(s, args)
        built.append((s, d))
        problems.extend(validate_shot_contract(s, d, seen_seeds))
    if problems:
        for problem in problems:
            print('校验失败:', problem)
        raise SystemExit(f'账本生成前校验失败 {len(problems)} 项，未写出任何文件')
    for s, d in built:
        (out / f"{s['id']}.json").write_text(json.dumps(d, ensure_ascii=False, indent=2),
                                             encoding='utf-8')
        manifest['shots'].append(dict(
            id=s['id'], mode=s['flow']['mode'], h3_mode=s['h3_mode'],
            profile=s['flow']['community_lora_profile'],
            reference_images=s['flow']['reference_images'],
            casts=s['cast_pictures'],
            seed=args.seed_base + int(s['id']),
            prefix=f"{prefix}_{s['id']}", link=s['link']))
    (out / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                       encoding='utf-8')
    print('OK', len(shots), '账本 →', out, 'prefix', prefix)
    print('REF2VA', sum(1 for s in shots if s['h3_mode'] == 'ref2va'),
          '参考图张数分布',
          {n: sum(1 for s in shots if len(s['flow']['reference_images']) == n)
           for n in (1, 2, 3)})


if __name__ == '__main__':
    main()
