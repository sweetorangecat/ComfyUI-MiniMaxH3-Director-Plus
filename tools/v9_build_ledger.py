#!/usr/bin/env python3
"""V9 第 2 集 ComfyUI 账本生成器：把可生成档转成 30 份 /prompt JSON。

与 `v8_build_ledger.py` 的差别：
  * 支持 T2VA 镜（不挂参考图、不接首尾帧端点、删空全部媒体节点）
  * REF2VA 按剧本 cast_pictures 的顺序接 1–2 张定妆图（1 → 节点 31，2 → 节点 32）
  * seed = 12000 + 镜号，noise_seed 同步，filename_prefix = FYJ9E2_<id>
  * 生成前契约校验（<Picture N> / reference_image_* / 端点残留 / seed 唯一 / 悬空引用）
  * build-all-then-write：全部通过才写盘，避免部分写入

用法： python3 tools/v9_build_ledger.py [--probe]
产出： output/v9_ep2_ledger/{01..30}.json + manifest.json
"""
from __future__ import annotations
import argparse, json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE_API = ROOT / 'templates' / 'u11_api.json'
SHOTS = ROOT / 'templates' / 'fengyunjue_v9_ep2_40s_shots.json'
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


def build_one(shot, prefix='FYJ9E2'):
    d = json.loads(BASE_API.read_text(encoding='utf-8'))
    n10 = d['10']['inputs']
    f = shot['flow']
    refs = f['reference_images']
    seed = f['seed']
    mode = f['mode']
    assert mode in ('REF2VA', 'T2VA')
    assert 1 <= len(refs) <= 2 if mode == 'REF2VA' else not refs

    n10['mode'] = mode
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
    n10['seed'] = seed

    # 首/尾帧端点：V9 两种模式都不把上传顺序当硬端点
    d.pop('11', None)
    for key in ('first_image', 'last_image'):
        n10.pop(key, None)

    if mode == 'T2VA':
        for nid in MEDIA_NODES:
            d.pop(nid, None)
    else:
        keep = {REF_NODES[i] for i in range(1, len(refs) + 1)}
        for nid in MEDIA_NODES - keep:
            d.pop(nid, None)
        for i in range(1, len(refs) + 1):
            d[REF_NODES[i]]['inputs']['image'] = refs[i - 1]
            n10[f'reference_image_{i}'] = [REF_NODES[i], 0]
    for i in range(1, 10):
        if i > len(refs):
            n10.pop(f'reference_image_{i}', None)

    if '27' not in d:
        d['16']['inputs'].pop('generated_voice_audio', None)
    d['18']['inputs']['noise_seed'] = seed
    d['24']['inputs']['filename_prefix'] = f"{prefix}_{shot['id']}"
    validate_refs(d)
    return d


def validate_shot_contract(shot, d, seen_seeds, prefix='FYJ9E2'):
    """生成前一致性校验：只诊断并阻止写出，不改任何生成参数或提示词。"""
    problems = []
    sid = shot['id']
    n10 = d['10']['inputs']
    refs = shot['flow']['reference_images']
    expected = set(range(1, len(refs) + 1))
    used = {int(m) for m in re.findall(r'<Picture\s+(\d+)>', shot['h3_prompt'])}
    mode = shot['flow']['mode']
    if used != expected:
        problems.append(f'{sid}: 提示词 <Picture N> 编号 {sorted(used)} 与本镜参考图 {sorted(expected)} 不一致')
    bound = {int(key.rsplit('_', 1)[1]) for key, value in n10.items()
             if re.fullmatch(r'reference_image_\d+', key) and isinstance(value, list)}
    if bound != expected:
        problems.append(f'{sid}: reference_image_* 接线 {sorted(bound)} 与参考图 {sorted(expected)} 不一致')
    if 'first_image' in n10 or 'last_image' in n10:
        problems.append(f'{sid}: 仍残留首尾帧端点输入')
    if n10.get('mode') != mode:
        problems.append(f'{sid}: mode 不是 {mode}')
    seed = n10.get('seed')
    if seed in seen_seeds:
        problems.append(f'{sid}: seed {seed} 与镜 {seen_seeds[seed]} 重复')
    seen_seeds[seed] = sid
    if d['18']['inputs']['noise_seed'] != seed:
        problems.append(f'{sid}: noise_seed 与 seed 不同步')
    for i, ref in enumerate(refs, 1):
        node = d.get(REF_NODES[i])
        if not node or node['inputs'].get('image') != ref:
            problems.append(f'{sid}: LoadImage {REF_NODES[i]} 未指向 {ref}')
    if mode == 'T2VA' and any(n in d for n in MEDIA_NODES):
        problems.append(f'{sid}: T2VA 仍残留媒体/参考图节点')
    if d['24']['inputs']['filename_prefix'] != f'{prefix}_{sid}':
        problems.append(f'{sid}: filename_prefix 不符')
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--probe', action='store_true', help='只出 probe_ids 五镜')
    ap.add_argument('--out', default='')
    ap.add_argument('--shots', default='', help='可生成档路径（默认第2集）')
    ap.add_argument('--prefix', default='FYJ9E2', help='出片 filename_prefix 前缀')
    a = ap.parse_args()

    shots_path = Path(a.shots) if a.shots else SHOTS
    data = json.loads(shots_path.read_text(encoding='utf-8'))
    assert data['check_passed'] and len(data['shots']) == 30
    shots = data['shots']
    if a.probe:
        ids = set(data['probe_ids'])
        shots = [s for s in shots if s['id'] in ids]
    out = Path(a.out) if a.out else ROOT / 'output' / 'v9_ep2_ledger'
    out.mkdir(parents=True, exist_ok=True)

    built, problems, seen_seeds = [], [], {}
    for s in shots:
        d = build_one(s, a.prefix)
        problems += validate_shot_contract(s, d, seen_seeds, a.prefix)
        built.append((s, d))
    if problems:
        for p in problems[:20]:
            print('FAIL', p)
        raise SystemExit(f'契约校验失败 {len(problems)} 项，未写盘')

    for s, d in built:
        (out / f"{s['id']}.json").write_text(json.dumps(d, ensure_ascii=False), encoding='utf-8')
    manifest = dict(
        title='风云决·群侠 V9 %s / 30 镜账本' % data['title'],
        source=str(shots_path.relative_to(ROOT)) if shots_path.is_relative_to(ROOT)
               else str(shots_path),
        prefix=a.prefix, seed_base=12000, duration=4,
        aspect='16:9 / 1344x768 / 768p H3',
        mode_mix={'REF2VA': sum(1 for s, _ in built if s['flow']['mode'] == 'REF2VA'),
                  'T2VA': sum(1 for s, _ in built if s['flow']['mode'] == 'T2VA')},
        check_passed=True,
        shots=[{'id': s['id'], 'mode': s['flow']['mode'], 'seed': s['flow']['seed'],
                'reference_images': s['flow']['reference_images'],
                'prefix': d['24']['inputs']['filename_prefix'],
                'nodes': len(d), 'prompt_len': len(s['h3_prompt'])} for s, d in built],
    )
    (out / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=1),
                                       encoding='utf-8')
    print('V9_LEDGER_OK shots=%d REF2VA=%d T2VA=%d out=%s'
          % (len(built), manifest['mode_mix']['REF2VA'], manifest['mode_mix']['T2VA'], out))
    for r in manifest['shots']:
        print('  %s %-6s seed=%d nodes=%d refs=%s'
              % (r['id'], r['mode'], r['seed'], r['nodes'], ','.join(r['reference_images']) or '-'))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
