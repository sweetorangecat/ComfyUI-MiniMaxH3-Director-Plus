#!/usr/bin/env python3
"""V9 第2集 39 镜「短剑被拉成长直剑」定点收敛：同 seed A/B/C 机制对照。

背景（docs/风云决-V9-第二集可生成档与五镜探针复核.md）：
39 镜沿用 V8.4 21 镜 C 版验证过的「贴胸 + 护格可辨 + 不举过肩 + 左手空」姿态法，
换镜换场景（timber veranda / 钉帖）后仍复发：H3 把短剑拉成约一人长的长直剑。
查定妆图 linghuchong_v4.jpg 只有脸/衣/发型，**没有任何兵器**，
所以「short jian sword」在 subject_definitions 里是纯文字、无图像锚点，
retention_analysis 又明写只保留 identity/clothing/hairstyle，兵器完全由模型自由生成。

根因假设：长度先验不是靠形容词（short）能压住的，V8.4 B 版已证
「one single-handed jian + short crossguard + other hand empty」无效；
有效的是姿态/构图/物理接触这类可验证的几何约束。

单变量口径（与 V8.4 21 镜 A/B/C、V8.6 三方对照一致）：
  seed 12039 / reference_image_1 = linghuchong_v4.jpg / BG·CAM·声音段·TAIL 全不动
  A FYJ9F_A39  原句复跑（基线，验证可复现）
  B FYJ9F_B39  贴身近景 + 刀尖入木的几何约束（把长度锁进一臂可及范围）
  C FYJ9F_C39  换 T2VA 道具特写（不挂无兵器的定妆图，让画面里只有手/短刃/帖/柱）

用法： python3 tools/v9_fix39_probe.py
产出： output/v9_fix39_probe/{A,B,C}.json + manifest.json
提交： /root/fyj_v9f/submit.sh（前缀 FYJ9F，独立目录，不碰任何 V8.x / V9E2 主流程）
"""
from __future__ import annotations
import importlib.util, json, os, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / 'output' / 'v9_ep2_ledger' / '39.json'
OUT = ROOT / 'output' / 'v9_fix39_probe'


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'tools' / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ep2 = load('v9ep2', 'v9_build_ep2_shots.py')
v6c = ep2.v6c
v83 = ep2.v83
v8 = ep2.v8

BASE = json.loads(SRC.read_text(encoding='utf-8'))
P0 = BASE['10']['inputs']['prompt']

OLD_CORE = ('In a medium close shot the blue-green robed swordsman holds one short '
            'single-handed jian sword close to his chest and makes one compact wrist flick '
            'that pins a hero-post letter to a timber post, the short crossguard and wrapped '
            'hilt clearly in his right fist, the blade never rising above his own shoulder '
            'and his left hand staying empty, then the blade holds a fixed slant; he does '
            'not turn or spin his body')
assert P0.count(OLD_CORE) == 1, '基线 CORE 未唯一命中'

# ---- B：换构图 + 换冲突对象，用几何关系压长度，不加长度形容词
NEW_CORE_B = ('In a tight close shot on the right fist and the timber post the blue-green '
              'robed swordsman makes one short forward jab that drives the blade tip and the '
              'hero-post letter into the wood, the round crossguard and wrapped hilt staying '
              "against his chest and the tip stopping in the post within one forearm's reach, "
              'his left hand out of frame, then the blade holds still against the wood; he '
              'does not turn or spin his body')

# ---- C：换 T2VA 机制，不锁脸，只留手/短刃/帖/柱（沿用 39 的 CAM 与 SOUND）
CORE_C = ('A tight close shot of one hand in a slate blue-green sleeve pressing a short jian '
          'sword with a round crossguard against a folded hero-post letter on a timber post, '
          'one compact wrist flick finishing in the first moment and burying the blade tip in '
          'the wood with the crossguard still against the palm, the blade no longer than the '
          'forearm and the letter pinned flat, no face and no second person appears anywhere '
          'in the frame')
DETAIL_C = ('The fibrous paper grain, the ridged vermilion seal and the worn wood grain stay '
            'sharp under a soft side light, the post filling the right third of the frame and '
            'the far veranda falling away into cool haze, with visible film grain and clear '
            'depth between the near hand and the far mist.')
CAM_C = ('The camera pushes in with small amplitude at normal speed toward the pinned letter, '
         'never tilting and never circling.')
SOUND_C = ('One short thud of a blade tip into wood, a faint paper rustle, a low gust and a '
           'distant blade ring.')

SPEC_C = dict(t2=True, detail='close', no_person=False, core=CORE_C,
              detail_text=DETAIL_C, cam=CAM_C, sound=SOUND_C)
PROMPT_C, DD_C = ep2.build_t2va({'id': '39'}, SPEC_C)

VARIANTS = {
    'A': dict(mode='ref2va', prompt=P0, prefix='FYJ9F_A39',
              note='原句复跑基线（贴胸护格姿态法，V8.4 21 镜 C 版口径）'),
    'B': dict(mode='ref2va',
              prompt=P0.replace(OLD_CORE, NEW_CORE_B), prefix='FYJ9F_B39',
              note='贴身近景 + 刀尖入木几何约束，单变量只换 CORE'),
    'C': dict(mode='t2va', prompt=PROMPT_C, prefix='FYJ9F_C39',
              note='换 T2VA 道具特写，不挂无兵器的定妆图'),
}
assert P0 != VARIANTS['B']['prompt']
assert NEW_CORE_B in VARIANTS['B']['prompt'] and OLD_CORE not in VARIANTS['B']['prompt']

# T2VA 账本骨架：从同集的 T2VA 镜 46 复制结构，再逐字段覆盖，避免手搓节点图
T2_SKELETON = ROOT / 'output' / 'v9_ep2_ledger' / '46.json'
assert T2_SKELETON.exists()


def build(v):
    d = json.loads((SRC if v['mode'] == 'ref2va' else T2_SKELETON)
                   .read_text(encoding='utf-8'))
    n10 = d['10']['inputs']
    if v['mode'] == 'ref2va':
        assert n10['seed'] == 12039
        assert d['18']['inputs']['noise_seed'] == 12039
    else:
        # T2VA 骨架来自 46 镜（seed 12046），同 seed 对照必须回拨到 39 镜的 12039
        assert n10['seed'] == 12046
        n10['seed'] = 12039
        d['18']['inputs']['noise_seed'] = 12039
    n10['prompt'] = v['prompt']
    d['24']['inputs']['filename_prefix'] = v['prefix']
    if v['mode'] == 't2va':
        assert n10['mode'] == 'T2VA'
        assert not any(k.startswith('reference_image_') for k in n10)
        assert '31' not in d
    else:
        assert n10['mode'] == 'REF2VA'
        assert d['31']['inputs']['image'] == 'linghuchong_v4.jpg'
        assert n10['reference_image_1'] == ['31', 0]
    # 悬空引用自检
    for nid, node in d.items():
        for key, val in node.get('inputs', {}).items():
            if isinstance(val, list) and len(val) == 2 and isinstance(val[0], str) \
                    and val[0].isdigit():
                assert val[0] in d, f'{v["prefix"]}: node {nid}.{key} -> missing {val[0]}'
    return d


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    built, fails = {}, []
    for tag, v in VARIANTS.items():
        rc, log = v6c.lint(v['prompt'], v['mode'], 4, 'v9fix39_' + tag)
        if rc:
            fails.append(f'{tag}: lint\n{log.strip()[:400]}')
        low = v['prompt'].lower()
        for banned in ('large amplitude', 'handheld', 'negative:', 'cinematic',
                       'lantern bokeh', 'paper lantern'):
            if banned in low:
                fails.append(f'{tag}: 禁用触发词 {banned}')
        used = {int(m) for m in __import__('re').findall(r'<Picture\s+(\d+)>', v['prompt'])}
        expected = {1} if v['mode'] == 'ref2va' else set()
        if used != expected:
            fails.append(f'{tag}: <Picture N> {sorted(used)} != {sorted(expected)}')
        built[tag] = build(v)
        print(f'{tag} {v["prefix"]} mode={v["mode"]} lint_rc={rc} '
              f'prompt_len={len(v["prompt"])} nodes={len(built[tag])}')

    if fails:
        print('SELF_CHECK_FAILED')
        for f in fails:
            print(' -', f)
        return 1
    for tag, d in built.items():
        (OUT / f'{tag}.json').write_text(json.dumps(d, ensure_ascii=False), encoding='utf-8')
    manifest = dict(title='V9 39 镜短剑残留同 seed A/B/C 机制对照',
                    seed=12039, reference='linghuchong_v4.jpg',
                    source=str(SRC.relative_to(ROOT)),
                    t2_skeleton=str(T2_SKELETON.relative_to(ROOT)),
                    variables='只换 CORE / 换机制；BG·CAM·声音段·TAIL·seed·参考图全不动',
                    variants={k: dict(prefix=v['prefix'], mode=v['mode'], note=v['note'])
                              for k, v in VARIANTS.items()},
                    check_passed=True)
    (OUT / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=1),
                                       encoding='utf-8')
    print('V9_FIX39_PROBE_OK', 'out=', OUT)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
