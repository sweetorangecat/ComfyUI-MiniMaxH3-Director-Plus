#!/usr/bin/env python3
"""V8.4 · 剧本层人物归位：8 张定妆图全部启用，修 5 镜身份/兵器/名句错位。

V8 把定妆图从 8 张收敛到 4 张时删掉了郭靖/黄蓉/乔峰/令狐冲，
结果 13 镜「弯弓 + 战阵」被挂到小龙女脸上（古墓派不用弓）、
17 镜黄蓉双辫回眸也用小龙女脸、21 镜郭靖名句落在杨过脸上。
8 张图其实一直都在 docs/assets/V4群侠定妆/ 与服务器 input/，
本编译器只扩 CAST 与 pics_for 绑定，不生成新图。

依据 docs/风云决-剧本层人物身份诊断与V8.4纠偏.md
用法： python3 tools/v8_4_build_ref2va.py
"""
from __future__ import annotations
import importlib.util, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'tools' / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


v83 = load('v83', 'v8_3_build_ref2va.py')
# 必须用 v83 内部实际引用的那个 v8 模块实例，否则扩 CAST 扩到另一个实例上
v8 = v83.v8

# ---------- 扩到 8 张定妆图（5–8 为 V8 收敛时丢掉的 4 位） ----------
CAST_EXT = {
    5: dict(file='guojing_v4.jpg', key='guojing', label='brown-clad archer',
            desc='a broad-faced young man in coarse ochre-brown crossed-collar robes '
                 'with a high-bound topknot and a square honest face, steady eyes and '
                 'a weathered open-air complexion'),
    6: dict(file='huangrong_v4.jpg', key='huangrong', label='twin-bun young heroine',
            desc='a bright-eyed young woman with two braided buns and pale green-white '
                 'layered robes, a small jade pendant at the waist, a lively sidelong '
                 'smile and a clear full face'),
    7: dict(file='qiaofeng_v4.jpg', key='qiaofeng', label='fur-collared warrior',
            desc='a broad-shouldered man with a weathered face and loose bound hair in '
                 'dark heavy robes with a thick fur collar, heavy brows and a clear '
                 'full face'),
    8: dict(file='linghuchong_v4.jpg', key='linghuchong', label='blue-green robed swordsman',
            desc='a lean young man with loosely tied hair and a carefree half smile in '
                 'slate blue-green robes with an open collar, a short jian sword with a '
                 'visible crossguard in his hand and a clear full face'),
}
v8.CAST.update(CAST_EXT)

KEY2NUM = {'red': 1, 'white': 2, 'black': 3, 'taoist': 4,
           'guojing': 5, 'huangrong': 6, 'qiaofeng': 7, 'linghuchong': 8}

# 逐镜定妆图绑定：只改 5 镜，其余 25 镜沿用 V8.3 已验证的绑定
PIC_OVERRIDE = {
    '13': 'guojing',     # 弯弓射雕归郭靖
    '17': 'huangrong',   # 双辫回眸归黄蓉
    '19': 'taoist',      # 太极起势明确张三丰
    '21': 'linghuchong', # 独孤九剑归令狐冲
    '28': 'qiaofeng',    # 按案归乔峰
}


_ORIG_PICS = v83.pics_for


def pics_for(s):
    ov = PIC_OVERRIDE.get(s['id'])
    if ov:
        return [KEY2NUM[ov]]
    return _ORIG_PICS(s)


v83.pics_for = pics_for
v83.CAST_PIC_OVERRIDE = {}

# ---------- 逐镜正文：人物 / 兵器 / 一次性动作 ----------
P = dict(v83.CORE_PATCH)
P.update({
    '13': 'In three-quarter profile the brown-clad archer draws a longbow to full in one '
          'single pull, the bowstring taut at his cheek, the nocked arrow pointing up and '
          'right, one eye narrowed along the shaft; battle banners and a dense crowd of '
          'armoured soldiers sway behind him and he holds the drawn bow still.',
    '17': 'The twin-bun young heroine in pale green-white robes turns back over one '
          'shoulder with a quick bright smile, both braids swinging once and settling, '
          'her ribbon ends lifting in the same gust that moves the market lanterns.',
    '19': 'The white-haired Taoist grandmaster in black-and-white wide robes raises one '
          'open palm toward the sky in a slow Taiji opening, the other sleeve following '
          'and then falling still, beard and hem settling after the lift.',
    '21': 'The blue-green robed swordsman holds one short single-handed jian sword close '
          'to his chest and makes one compact diagonal flick from upper left to lower '
          'right without ever lifting the weapon above his own head, the short '
          'crossguard and wrapped hilt clearly in his right fist and the straight blade '
          'tip stopping just above his shoulder, then stops with the blade held on a '
          'fixed slant, his left hand empty and his body facing the same direction in '
          'every frame.',
    '28': 'The fur-collared warrior brings one heavy palm down once onto a low wooden '
          'desk, a wine bowl jumping and a ring of dust lifting off the boards, then '
          'leaves the hand resting flat as the ripples settle.',
})
v83.CORE_PATCH = P

# 28 镜 BG/CAM 里写死的 qin 必须去掉，否则乔峰按案又会长出琴
v83.BG['28'] = ('Blossom branches hang above and a low wooden desk holds one wine bowl, '
                'warm lanterns soft behind the seated figure.')
v83.CAM['28'] = ('The camera pushes in with medium amplitude at normal speed toward the '
                 'palm as it meets the desk.')
v83.LINK_FIX['13'] = ("The bow and arrow point the same way as the blade's direction in "
                      "the previous shot.")

SRC = ROOT / 'templates' / 'fengyunjue_v8_3_39s_shots.json'
OUT = ROOT / 'templates' / 'fengyunjue_v8_4_39s_shots.json'
PATCH_IDS = set(PIC_OVERRIDE)


def main():
    data = json.loads(SRC.read_text(encoding='utf-8'))
    out, fails = [], []
    for s in data['shots']:
        t = dict(s)
        fl = dict(t['flow'])
        if t['id'] in v83.T2VA_IDS:
            t['h3_mode'] = 't2va'
            t['h3_prompt'] = v83.build_t2va(t)
            fl['mode'] = 'T2VA'
            fl['reference_images'] = []
            fl['first_image'] = ''
            fl['voice_mode'] = 'none'
            t['cast_pictures'] = []
            mode, dur = 't2va', 4
        else:
            pics = v83.pics_for(t)
            t['h3_mode'] = 'ref2va'
            t['h3_prompt'] = v83.build_ref2va(t)
            fl['mode'] = 'REF2VA'
            fl['first_image'] = ''
            fl['voice_mode'] = 'none'
            fl['reference_images'] = [v8.CAST[p]['file'] for p in pics]
            t['cast_pictures'] = [v8.CAST[p]['key'] for p in pics]
            mode, dur = 'ref2va', 4
        t['flow'] = fl
        rc, log = v83.v6c.lint(t['h3_prompt'], mode, dur, 'v84_' + t['id'])
        if rc:
            fails.append((t['id'], log.strip()[:400]))
        out.append(t)
    print('镜头数', len(out), 'REF2VA', sum(1 for x in out if x['h3_mode'] == 'ref2va'),
          'T2VA', sum(1 for x in out if x['h3_mode'] == 't2va'))
    print('本轮改绑镜', sorted(PATCH_IDS))
    for t in out:
        if t['id'] in PATCH_IDS:
            print(' ', t['id'], t['flow']['reference_images'], t['cast_pictures'])
    print('自检失败', len(fails))
    for sid, log in fails[:8]:
        print('---', sid, '\n', log)
    data['shots'] = out
    data['title'] = '风云决·群侠 V8.4 39s（8 位金庸角色归位，人物/兵器/名句对位）'
    data['mechanism'] = 'REF2VA 26 shots + T2VA 4 empty shots; 8 costume references; identity-nameplate layer'
    data['check_passed'] = not fails
    data['probe_ids'] = sorted(PATCH_IDS)
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    print('产出', OUT)
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
