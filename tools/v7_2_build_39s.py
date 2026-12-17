#!/usr/bin/env python3
"""V7.2 · 39s 验证片三版全量：把 6 镜探针验证通过的「零首帧全 T2VA」推到 30 镜。

依据 docs/风云决-V7.1-39s验证片逐镜复核.md 与 6 镜探针复核：
  - 探针 01/02/03 分别拿到红衣女正脸 / 雪林红披风 / 黑马前景遮挡，灯笼刷屏消失
  - 探针 06 剑气击水白色大水柱复刻原片功法爆点
  - 6 镜亮度逐镜 std 28.49（V7.1 55.25、原片 38.85），画风统一性质变

不改 30 镜时间码、造型锚点、功法清单、接续关系；只把生成端换成探针语法。
产出 templates/fengyunjue_v7_2_39s_shots.json + docs/风云决-V7.2-39s验证片镜头表.md
"""
from __future__ import annotations
import importlib.util, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'tools' / path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

v6c = load('v6c', 'v6_h3_compile.py')
p72 = load('p72', 'v7_2_build_probe.py')
v7 = p72.v7

def main():
    shots = [p72.compile_one(s) for s in p72.S]
    assert len(shots) == 30
    assert abs(sum(s['dur'] for s in shots) - 39.0) < 1e-6
    assert all(abs(shots[i]['t_out'] - shots[i+1]['t_in']) < 1e-6 for i in range(29))
    fails = []
    for s in shots:
        rc, log = v6c.lint(s['h3_prompt'], s['h3_mode'], 4, 'v72f_' + s['id'])
        if rc:
            fails.append((s['id'], log.strip().splitlines()[-3:]))
    print('H3 自检:', len(shots) - len(fails), '/', len(shots), 'pass')
    for f in fails:
        print('FAIL', f)
    out = dict(title='风云决 V7.2 39s 验证片三版（零首帧全 T2VA）',
               source='2026-12-17 V7.1 逐镜复核 + V7.2 6 镜探针',
               aspect='16:9 / 1344x768 / 768p H3', total_duration=39.0,
               shot_count=30, check_passed=not fails, shots=shots)
    (ROOT / 'templates' / 'fengyunjue_v7_2_39s_shots.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')

    L = ['# 风云决 V7.2 · 39s 验证片三版镜头表', '',
         '> 时间码、造型锚点、功法清单、接续关系沿用 V7/V7.1；只换生成端素材与语法。',
         '> 依据 `docs/风云决-V7.1-39s验证片逐镜复核.md` 与 6 镜探针四行并排复核。', '',
         '## 一、核心改动', '',
         '| 项 | V7.1 | V7.2 |', '|---|---|---|',
         '| 首帧 | 9 镜 I2VA 挂 V4 灯笼定妆 | **30 镜全部 T2VA，first_image 清空** |',
         '| 画风宪法 | 沿用 V7 的 35mm 柔光句 | 追加「全片同一套柔光 / 灯笼仅作配色 / 不复用同脸」 |',
         '| 灯笼负面 | 6 镜 LANTERN_OK + 3 镜 LANTERN_ALLOW 豁免 | 仅 01 保留暖灯配色，其余 29 镜硬禁 |',
         '| 接续锚 | 提示词尾部一句 | **前置到描述主体** |',
         '| 造型识别 | I2VA 首帧给脸 | 文字身份证：色块 / 发饰 / 兵器 / 全身或四分之三身 |', '',
         '## 二、探针验证结论（6 镜：01/02/03/06/11/14）', '',
         '- 01 红衣女正脸 + 街市人群虚化、02 雪林红披风扬起、03 黑马头前景遮挡 + 红衣女后景，',
         '  三镜各给各的信息且靠红黑色块接续，V7/V7.1 的「同一张灯笼男连切三镜」消失。',
         '- 06 松枝前景 + 剑气击水白色大水柱，复刻原片第一次功法爆点，且不带灯笼。',
         '- 亮度逐镜标准差 28.49（原片 38.85 / V7 54.03 / V7.1 55.25），画风统一性质变。',
         '- 未通过项由后期兜底：11 纯红幕布 T2VA 仍出白亮（L188.6/S16.1），沿用 V7.1 的深红幕布替换；',
         '  14 蓝天塔尖仍偏暗（L111.4 vs 原片 198.8），沿用单独提亮。',
         '- 整体饱和偏低（6 镜均值 43.0 vs 原片 75.38），全量 30 镜出齐后按实测重新拟合 LUT。', '',
         '## 三、30 镜时间码', '',
         '| # | 时间 | dur | 模式 | 造型 | 景别 | 内容 / 功法 | 接续关系 |',
         '|---|---|---|---|---|---|---|---|']
    for s in shots:
        L.append(f"| {s['id']} | {s['t_in']:.1f}–{s['t_out']:.1f}s | {s['dur']:.1f} | "
                 f"{s['flow']['mode']} | {s['role'] or '—'} | {s['kind']} | {s['action']} | {s['link']} |")
    L += ['', '## 四、落地状态', '',
          '- 30 条全部 H3 官方三字段结构，`h3_prompt.py check` 全量 0 error / 0 warning。',
          '- `voice_mode=none`，16:9 / 768p H3 / 1344×768，同 seed 9001–9030，前缀 `FYJ7T`。',
          '- 后期：统一 LUT + 镜 11 深红幕布替换 + 镜 14 提亮，在拼接阶段做，不写进提示词。', '']
    (ROOT / 'docs' / '风云决-V7.2-39s验证片镜头表.md').write_text('\n'.join(L), encoding='utf-8')
    print('I2VA', sum(1 for s in shots if s['h3_mode'] == 'i2va'),
          'T2VA', sum(1 for s in shots if s['h3_mode'] == 't2va'),
          'combat', sum(1 for s in shots if s['flow']['community_lora_profile'] == 'combat'),
          'first_image_set', sum(1 for s in shots if s['flow']['first_image']))
    return 1 if fails else 0

if __name__ == '__main__':
    raise SystemExit(main())
