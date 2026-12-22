#!/usr/bin/env python3
"""V8.4c 单镜定点修复机（采用版）：21 令狐冲「长剑斜劈」长出长杆 → 短剑贴胸。

成片复核（docs/assets/风云决-V8.4-最终39s-30镜3帧接触表-p2.jpg）发现：
21 镜正文写的是 "draws one long plain sword"，H3 却在腰间剑鞘之外
又生成了一根约 2m 的长杆，正是用户反复提的「拿着一把长枪」类病。
根因：`long` 长度修饰被解成棍/枪，且「举过头顶斜劈」姿态带强 staff/spear 先验。

单变量对照（seed 11021 / 参考图 linghuchong_v4.jpg / BG·CAM·声音段全不动）：
  A FYJ84P_21  原句 draws one long plain sword         → 长杆 ❌
  B FYJ84Q_21  改 one single-handed jian + short crossguard + other hand empty → 仍长杆 ❌
  C FYJ84R_21  再改姿态：短剑贴胸、剑尖不过肩、compact diagonal flick、剑举不过头 → 护格与剑柄清晰、剑身可辨 ✅
C 为采用版，`tools/v8_4_build_ref2va.py` 的 CORE_PATCH['21'] 与 CAST_EXT[8].desc
已同步为 C 口径；`templates/fengyunjue_v8_4_39s_shots.json` 为 C 版重编结果。

本脚本在**已提交的服务端工作流 JSON** 上做逐字最小替换（校验命中数、不覆盖已交付文件），
产出前缀 FYJ84R_21；出片后用 `/root/fyj_v84/reassemble.sh`（V84_PAT 可改）只换 1 镜重拼。

用法（AutoDL 服务器）： python3 /root/fyj_v84/fix21c.py
提交： curl -X POST http://127.0.0.1:6006/prompt -d '{"prompt": <fix/21c.json>}'
"""
import json, os

SRC = os.environ.get('V84_SRC', '/root/fyj_v84/probe/21.json')
DST = os.environ.get('V84_DST', '/root/fyj_v84/fix/21c.json')
OLD_CORE = ('The blue-green robed swordsman draws one long plain sword and makes a single '
            'clean diagonal cut from upper left to lower right, then stops with the blade '
            'held on a fixed slant, his body facing the same direction in every frame.')
NEW_CORE = ('The blue-green robed swordsman holds one short single-handed jian sword close '
            'to his chest and makes one compact diagonal flick from upper left to lower '
            'right without ever lifting the weapon above his own head, the short '
            'crossguard and wrapped hilt clearly in his right fist and the straight blade '
            'tip stopping just above his shoulder, then stops with the blade held on a '
            'fixed slant, his left hand empty and his body facing the same direction in '
            'every frame.')
OLD_SUB = 'a long plain sword at his hip and a clear full face'
NEW_SUB = 'a short jian sword with a visible crossguard in his hand and a clear full face'

d = json.load(open(SRC))
p = d['10']['inputs']['prompt']
for old, new, tag in ((OLD_CORE, NEW_CORE, 'CORE'), (OLD_SUB, NEW_SUB, 'SUBJ')):
    assert p.count(old) == 1, f'{tag}: expect 1 hit, got {p.count(old)}'
    p = p.replace(old, new)
d['10']['inputs']['prompt'] = p
d['24']['inputs']['filename_prefix'] = 'FYJ84R_21'
assert d['10']['inputs']['seed'] == 11021
assert d['31']['inputs']['image'] == 'linghuchong_v4.jpg'
os.makedirs(os.path.dirname(DST), exist_ok=True)
json.dump(d, open(DST, 'w'), ensure_ascii=False)
print('WROTE', DST, 'seed', d['10']['inputs']['seed'], 'ref', d['31']['inputs']['image'],
      'prefix', d['24']['inputs']['filename_prefix'], 'prompt_len', len(p))
