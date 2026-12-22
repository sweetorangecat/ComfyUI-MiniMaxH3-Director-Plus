#!/usr/bin/env python3
"""V8.4 运镜/光斑定点探针补丁：在 V8.4 主模板上做「逐字最小替换」，用于同 seed A/B。

命名空间说明：项目 V8.4 主模板（`templates/fengyunjue_v8_4_39s_shots.json`）走的是
「剧本层 8 位金庸角色归位」线（见 `tools/v8_4_build_ref2va.py`、提交 9c92794）。
本脚本是**并行的另一条探针线**：只攻运镜密度与灯笼光斑，产出到独立的
`output/v8_4_cam_bg_probe/`，不覆盖主模板、不改主模板的造型绑定。


背景（`docs/风云决-V8.3-实测复核` 与 11:10 成片口径复核）：
  * 残留 3：V8.3 运镜幅度 small 25→4、medium 4→26，但**无 large amplitude**，
    仍没到原片的手持轻晃 + 快推密度；
  * 残留 4：07/16 仍有灯笼虚化光斑。V8.3 的 82a54c1 已经证明「否定词会反向
    召唤该物体」（镜 11 candle-triggering negation），所以这里一律用**正向
    替代描述**改写背景句，不写任何 "no lantern / no bokeh"。

设计：只跑 B 版 6 镜，A 版直接用远端现存的 `FYJ83_<id>_seed<11000+id>_*.mp4`。
seed_base 固定 11000，参考图/造型锚/动作句/景深句/声音段逐字不动，
因此两次出片是严格单变量对照：
  CAM_PATCH（4 镜）：medium → large amplitude，加 handheld sway / jolt
  BG_PATCH （2 镜）：灯笼格栅虚焦 / lantern bokeh → 平滑光位正向描述

产出： templates/fengyunjue_v8_4_39s_shots.json
用法： python3 tools/v8_4_build_patch.py
"""
from __future__ import annotations
import importlib.util, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / 'templates' / 'fengyunjue_v8_4_39s_shots.json'
OUT = ROOT / 'output' / 'v8_4_cam_bg_probe' / 'fengyunjue_v8_4_cam_bg_shots.json'

spec = importlib.util.spec_from_file_location('v83', ROOT / 'tools' / 'v8_3_build_ref2va.py')
v83 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v83)
lint = v83.v6c.lint

# 变量 1：运镜密度（残留 3）。原句取自 v8_3_build_ref2va.CAM，逐字对应。
CAM_PATCH = {
    '08': ('The camera trucks right with medium amplitude at fast speed, running level '
           'with the dash as rails streak past.',
           'The camera trucks right with large amplitude at fast speed with a light '
           'handheld sway, running level with the dash as rails streak past.'),
    '21': ('The camera pushes in with medium amplitude at normal speed as the blade rises.',
           'The camera pushes in with large amplitude at fast speed, a light handheld '
           'sway on the lens as the blade rises.'),
    '23': ('The camera shakes with medium amplitude at fast speed on the kick impact.',
           'The camera shakes with large amplitude at fast speed on the kick impact, '
           'one handheld jolt that settles.'),
    '25': ('The camera whips right with medium amplitude at fast speed, following the '
           'staff head.',
           'The camera whips right with large amplitude at fast speed, following the '
           'staff head.'),
}

# 变量 2：灯笼虚化光斑（残留 4）。原句取自 v8_3_build_ref2va.BG，纯正向替代。
BG_PATCH = {
    '07': ('A lattice of warm paper lanterns slides out of focus behind his head, dark '
           'timber framing the edges.',
           'Cool dawn light on dark timber framing sits behind his head, the far wall '
           'a smooth grey haze.'),
    '16': ('Soft warm lantern bokeh and a blur of red silk sit behind her, the tassels '
           'catching the light.',
           'A smooth even wash of warm gold light and softly blurred red silk sit behind '
           'her, the tassels catching the glow.'),
}

PROBE_IDS = sorted(set(CAM_PATCH) | set(BG_PATCH))


def patch_one(shot):
    """精确替换；校验 old 在该镜提示词中恰好出现一次，其余字符不变。"""
    sid = shot['id']
    text = shot['h3_prompt']
    changes = []
    for kind, table in (('CAM', CAM_PATCH), ('BG', BG_PATCH)):
        if sid not in table:
            continue
        old, new = table[sid]
        n = text.count(old)
        if n != 1:
            raise ValueError(f'{sid} {kind}: 期望 1 处命中，实际 {n} 处')
        text = text.replace(old, new)
        changes.append(kind)
    return text, changes


def main():
    data = json.loads(SRC.read_text(encoding='utf-8'))
    before = {s['id']: s['h3_prompt'] for s in data['shots']}
    audit, fails = [], []
    for s in data['shots']:
        new, changes = patch_one(s)
        if changes:
            if s['flow']['mode'] != 'REF2VA':
                fails.append((s['id'], '探针镜必须是 REF2VA'))
            s['h3_prompt'] = new
            audit.append((s['id'], ','.join(changes), len(before[s['id']]), len(new)))
            rc, log = lint(new, s['h3_mode'], s['flow']['duration'], 'v84_' + s['id'])
            if rc:
                fails.append((s['id'], log.strip()[:400]))
    # 未改动的镜必须逐字不变
    touched = {a[0] for a in audit}
    drift = [sid for sid, p in before.items()
             if sid not in touched and p != next(s['h3_prompt'] for s in data['shots'] if s['id'] == sid)]
    if drift:
        fails.append(('untouched', f'未改动镜出现漂移: {drift}'))
    # 07/16 不得残留灯笼/bokeh 触发词
    for sid in BG_PATCH:
        p = next(s['h3_prompt'] for s in data['shots'] if s['id'] == sid)
        bad = [w for w in ('lantern', 'bokeh', 'out of focus behind') if w in p.lower()]
        if bad:
            fails.append((sid, f'背景句仍含触发词 {bad}'))
    # 4 镜必须真的升到 large
    for sid in CAM_PATCH:
        p = next(s['h3_prompt'] for s in data['shots'] if s['id'] == sid)
        if 'large amplitude' not in p:
            fails.append((sid, '未升到 large amplitude'))

    data['title'] = '风云决·群侠 V8.4 运镜/光斑定点探针（独立于 8 角色归位主模板）'
    data['mechanism'] = ('V8.4 main template + 6-shot single-variable A/B patch: '
                         '4 large/handheld camera moves, 2 positive-rewrite backgrounds; '
                         'seed_base 11000; A = FYJ83 source clips')
    data['probe_ids'] = PROBE_IDS
    data['patch_audit'] = [dict(id=a, variable=b, chars_before=c, chars_after=d)
                           for a, b, c, d in audit]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')

    print('探针镜', PROBE_IDS)
    for sid, var, a, b in audit:
        print(f'  {sid} [{var:3s}] {a} -> {b} chars')
    print('lint 失败', len(fails))
    for sid, log in fails:
        print('---', sid, '\n', log)
    print('产出', OUT)
    return 1 if fails else 0


if __name__ == '__main__':
    import sys
    sys.exit(main())
