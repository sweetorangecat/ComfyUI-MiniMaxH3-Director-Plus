#!/usr/bin/env python3
"""V8.6 服务器端探针生成器：只把 3 镜的 [Shot 1] 正文换掉，其余节点逐字不动。"""
import json, os, re

W = '/root/fyj_v86'
H = json.load(open(f'{W}/hook_shots.json'))
os.makedirs(f'{W}/probe', exist_ok=True)

out = []
for s in H['shots']:
    sid = s['id']
    d = json.load(open(s['baseline']))
    p = d['10']['inputs']['prompt']
    sep = '\n\n' if s['prompt_section'] == 'six' else '\n'

    # 1) 换 [Shot 1] 正文（保留标签与段落分隔）
    pat = r'(\[Shot 1\])(.*?)(\n+overall_soundscape:)'
    assert re.search(pat, p, re.S), (sid, 'CORE_PATTERN_MISS')
    p = re.sub(pat, lambda m: m.group(1) + s['core'] + sep + 'overall_soundscape:',
               p, count=1, flags=re.S)

    # 2) 换声音层
    sp = r'(overall_soundscape:\n)(.*?)(\n+non_diegetic_music:)'
    assert re.search(sp, p, re.S), (sid, 'SOUND_PATTERN_MISS')
    p = re.sub(sp, lambda m: m.group(1) + s['soundscape'] + m.group(3),
               p, count=1, flags=re.S)

    d['10']['inputs']['prompt'] = p
    d['10']['inputs']['seed'] = s['seed']
    d['24']['inputs']['filename_prefix'] = s['prefix']

    # 3) 结构断言：30 必须是 T2VA 且不挂人物参考图
    if sid == '30':
        assert d['10']['inputs']['mode'] == 'T2VA'
        assert d['10']['inputs'].get('reference_image_1') is None
        assert d.get('31', {}).get('inputs', {}).get('image') is None
    else:
        assert d['10']['inputs']['mode'] == 'REF2VA'

    dst = f'{W}/probe/{sid}.json'
    json.dump(d, open(dst, 'w'), ensure_ascii=False)
    out.append({'id': sid, 'mode': d['10']['inputs']['mode'], 'seed': s['seed'],
                'prefix': s['prefix'], 'prompt_len': len(p)})
    print('BUILT', sid, d['10']['inputs']['mode'], s['prefix'], 'len', len(p))

json.dump({'title': 'V8.6 三镜钩子兑现', 'prefix': 'FYJ86', 'shots': out},
          open(f'{W}/probe/manifest.json', 'w'), ensure_ascii=False, indent=1)
print('V86_BUILD_OK', len(out))
