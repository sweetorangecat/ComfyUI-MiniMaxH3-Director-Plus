#!/usr/bin/env python3
"""V8.5 剧本层编译器：把「30 张造型明信片」重构成一条有钩子的短剧。

定位（重要，别再走偏）：
  V3–V8.4 全在修画面机制（切点 / LUT / 锁脸 / 运镜 / 名牌），
  用户反复说的「没戏 / 感觉很垃圾」是**剧本层**问题：无钩子、无冲突对象、
  无情绪曲线、无反转、无结尾钩子。本编译器不生成视频、不改 H3 提示词，
  只产出两份机器可读档：
    1. templates/fengyunjue_v8_5_39s_script.json  —— 30 镜剧本层档案（含重跑清单）
    2. templates/fengyunjue_v8_5_titles_config.json —— 后期层配置（供 v8_5_titles.py）

核心设定：「一场约战前的八个瞬间」。
  所有人物不是轮番亮相，而是都在赶赴同一场决战；观众到 20 镜才明白。
  这个设定解释了原片「一个瞬间被切走」的动作碎片，且不需要重拍 30 镜。

用法： python3 tools/v8_5_build_script.py
"""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
V84 = ROOT / 'templates' / 'fengyunjue_v8_4_39s_shots.json'
OUT_SCRIPT = ROOT / 'templates' / 'fengyunjue_v8_5_39s_script.json'
OUT_TITLES = ROOT / 'templates' / 'fengyunjue_v8_5_titles_config.json'

# 每镜：act 幕 / beat 戏剧功能 / cast 人物 / rival 对手或冲突对象 /
# conflict 谁在打谁、为什么（一句人话） / emotion 情绪值 0-10 / peak 爆点 /
# sub 字幕 / card 字卡 / name 名牌 / link 接续 / rerun 是否必须重跑 / hint 提示词增量
S = [
 ('01','立','设问钩子：第一秒就给「有人挑衅」','东方不败','画外的无礼者',
  '她听见有人直呼张真人无礼，抬眼望向镜头外，红披风未动而杀意已起',6,True,
  '风往哪里吹',None,'东方不败','开场设问 → 04 镜由张三丰作答',True,
  '站定慢推改为抬眼望向画外 + 背后一道人影掠过，前 1.5s 内出现冲突源'),
 ('02','立','点将第二拍：她转身迎向挑衅','东方不败','画外的无礼者',
  '红披风扬起，她转身朝挑衅方向去',6,False,'吹到海角天涯之巅',None,None,
  '同色块 + 同人连切（01→02→03）',False,None),
 ('03','立','赴约动线建立','东方不败','同一场约战',
  '黑马前景遮挡，她已上马赴约',7,False,'云往哪里飞',None,None,
  '同人连切 + 前景遮挡',False,None),
 ('04','立','钩子作答：张真人的分量','张三丰','无礼者',
  '拂尘横扫作答，一袖之内把 01 镜的挑衅压回去',7,False,
  '你们怎么可以对张真人这么无礼？',None,'张三丰','设问 → 6.7s 揭晓，形成 3 秒呼应',False,None),
 ('05','立','功法痕迹：赶路的人留下的','—','—',
  '剑气划云，是赴约者掠过的痕迹',5,False,'茫茫人海中',None,None,
  '气口镜 + 功法痕迹（空镜也有动态）',False,None),
 ('06','立','爆点 1：证明「惹不起」','—','—',
  '剑气击水成巨柱，全片第一个功法爆点，环境物理反馈兑现钩子',9,True,
  '何处是停歇',None,None,'气口 → 功法爆点 → 07 视线接续',False,None),
 ('07','立','点将：杨过','杨过','离散与这一日',
  '抬眼，听见风里的动静',7,False,'究竟为了谁',None,'杨过',
  '视线接续（07 抬眼 → 08 疾行）',False,None),
 ('08','立','赴约动线合流','杨过','同一场约战',
  '低身疾行，与 03 镜的马、20 镜的双人奔跃是同一条路',8,False,
  '为谁在留恋',None,None,'同人动作接续',False,None),
 ('09','立','点将：小龙女','小龙女','离散',
  '侧脸柔光，她也在等这一日',6,False,'为谁在留恋',None,'小龙女',
  '新造型建立（09→10→18→22→23 复现）',False,None),
 ('10','立','幕末收在静，反衬第二幕','小龙女','—',
  '抚琴手部极特写，音功起；第一幕最静的一镜',6,True,'寻寻觅觅',None,None,
  '静 → 11 红幕炸开',False,None),
 ('11','破','章节钩子：从「梦」翻成「不由你」','—','江湖本身',
  '红幕不再空窗，一句反问把情绪从敬畏翻成紧张',8,True,'人间',
  '世人皆有武侠梦\n可江湖从不问你愿不愿意',None,'纯色幕布段落分隔',False,None),
 ('12','破','赴约者亮兵器','杨过','约战对手',
  '剑横于面、手按剑柄，武器方向直指 13 镜的弓',8,False,'刀光',None,None,
  '武器方向匹配 → 13 持械瞄准',False,None),
 ('13','破','爆点 2：第一个明确的「打谁」','郭靖','战阵 / 千军',
  '满弓朝天，背后是密集甲士与旗幡——全片第一次给出冲突对象',10,True,
  '弯弓','侠之大者，为国为民','郭靖','战阵群像 + 兵器 → 14 气口',False,None),
 ('14','破','亮度峰值气口','—','—',
  '雄鹰掠过塔尖，给爆点 2 留一口气',7,False,'人心',None,None,
  '气口镜 / 全片亮度峰值',False,None),
 ('15','破','红衣压场','东方不败','在场所有人',
  '珠钗流苏不动，她也在场且压得住场面',8,False,'看似终点',None,None,
  '新造型建立 + 同人连切（15→16）',False,None),
 ('16','破','她看见有人来了','东方不败','来者',
  '眼波微动，只换景别与神态',8,False,'又回到起点',None,None,
  '同人连切',False,None),
 ('17','破','情感落点：弯弓的人在为谁','黄蓉','送别',
  '双辫少女回眸浅笑，是 13 镜郭靖满弓的情感对位',7,False,
  '在你怀里',None,'黄蓉','郭靖↔黄蓉隔 4 镜呼应',False,None),
 ('18','破','音功转袖法','小龙女','—',
  '白衣扬袖起势，从 10 镜的静转到动',8,False,'我沉睡到永远',None,None,
  '白衣造型复现 + 袖法起势',False,None),
 ('19','破','内家起势，与 28 隔镜对答','张三丰','外家 / 乔峰',
  '单掌上托太极起势，九镜之后由乔峰一掌按案作答',9,False,
  '命运的手',None,None,'招式连镜起点（19→20→21→23）',False,None),
 ('20','破','反转 1（事件层）：原来都在赴同一场约','杨过 / 小龙女','同一场决战',
  '林间双人奔跃，与 03/08 的动线合流；观众此刻才明白不是亮相是赴战',9,True,
  '推我向前',None,None,'动作接续 → 21 正邪对线',False,None),
 ('21','决','正邪对线','令狐冲','东方不败（红）',
  '短剑贴胸一次性斜劈，青衫对红袍，笑傲江湖的正反对线',9,False,
  '我随你而摇',None,'令狐冲','长剑招式（21→12 武器呼应）',False,None),
 ('22','决','反转 2（动机层）：不是亮相，是决裂','小龙女','黑衣人',
  '过肩对峙，冷蓝浅景深；前 20 镜建立的「点将」在此翻案',9,True,
  '随你而飞',None,None,'过肩对峙 → 23 交手',False,None),
 ('23','决','交手碎片','小龙女 / 杨过','彼此',
  '白衣高踢、蓝衣格挡，0.7s 明确腿法交手',10,False,'爱恨纠结',None,None,
  '明确腿法交手（0.7s 碎片）',False,None),
 ('24','决','决战信号','小龙女','—',
  '抬手抚钟，钟鸣是开打的信号',8,False,'难分难解',None,None,
  '动作余韵 → 25 棍法再起',False,None),
 ('25','决','棍法连镜起','杨过','战阵',
  '长棍横扫，旗幡人群',9,False,'又何苦再缠绵',None,None,
  '棍法连镜（25→26）',False,None),
 ('26','决','爆点 3：全片动作峰值','杨过','对手兵器',
  '兵器相交一瞬，暖橙光里两件武器锁死',10,True,'等待了你',None,None,
  '招式连镜 → 27 红衣结印',False,None),
 ('27','决','红衣压场再起','东方不败','全场',
  '握拳结印内功，红柱人群冷暖撞',9,False,'誓言了我',None,None,
  '红衣复现 + 内功结印',False,None),
 ('28','决','第三幕唯一的「落」：外家作答前的静','乔峰','张三丰（内家）/ 命运',
  '一掌按案、酒碗震起，回答 19 镜的太极起势；此处故意压低，给 29 蓄力',7,False,
  '既然要追寻',None,'乔峰','文戏气口 / 音功意象复现 10',False,None),
 ('29','决','情绪收束','杨过','这一场决战',
  '怒目正脸、发丝飞扬，全片情绪最高点',10,False,'又何必后悔',None,None,
  '情绪特写收束 → 30 反转',True,
  '2.0s 静态正脸改为带一次性动作的情绪峰值（发丝/衣袂/拳锋有一次爆发并定住）'),
 ('30','决','反转 3（主题层）+ 结尾钩子','观众','—',
  '第八个人不是画面里的任何一个，是看的人；把「世人皆有武侠梦」闭环',10,True,
  '天上一天 地下万年','第八个人，是你',None,'0.2s 闪切 → 主题层反转',True,
  '0.2s 扩成约 1.2s 结尾镜，留一帧空镜给字卡落点'),
]

# 字卡绝对时间窗（不按镜号，因为 30 镜只有 0.2s，字卡必须有可读长度）
CARDS = [
 dict(text='这江湖，有八个人惹不起', t0=0.00, t1=1.70, role='hook'),
 dict(text='世人皆有武侠梦\n可江湖从不问你愿不愿意', t0=13.90, t1=15.30, role='chapter'),
 dict(text='侠之大者，为国为民', t0=16.10, t1=17.50, role='famous_line'),
 dict(text='第八个人，是你', t0=37.85, t1=39.04, role='ending_hook'),
]

ACT = {'立': (0.0, 13.9), '破': (13.9, 27.1), '决': (27.1, 39.0)}


def main():
    base = json.loads(V84.read_text(encoding='utf-8'))
    shots = {s['id']: s for s in base['shots']}
    assert len(shots) == 30 and len(S) == 30, '镜头数不匹配'
    assert [x[0] for x in S] == [s['id'] for s in base['shots']], '镜号顺序不匹配'

    out, subs, names, reruns = [], [], [], []
    for (sid, act, beat, cast, rival, conflict, emo, peak, sub, card, name,
         link, rerun, hint) in S:
        b = shots[sid]
        t0, t1 = b['t_in'], b['t_out']
        a0, a1 = ACT[act]
        assert a0 - 0.01 <= t0 < a1 + 0.01, f'{sid} 幕归属与时间窗冲突'
        out.append(dict(
            id=sid, act=act, t_in=t0, t_out=t1, dur=b['dur'], beat=beat,
            cast=cast, rival=rival, conflict=conflict, emotion=emo, peak=peak,
            subtitle=sub, card=card, nameplate=name, link=link,
            kind=b['kind'], cast_pictures=b['cast_pictures'],
            rerun=rerun, rerun_hint=hint,
        ))
        subs.append(dict(text=sub, t0=t0, t1=t1, id=sid,
                         kind='line' if sid == '04' else 'lyric'))
        if name:
            names.append(dict(text=name, t0=t0, t1=t1, id=sid))
        if rerun:
            reruns.append(dict(id=sid, t_in=t0, t_out=t1, hint=hint))

    # 自检
    peaks = {a: [x['id'] for x in out if x['act'] == a and x['peak']] for a in ACT}
    assert all(peaks.values()), f'每幕至少一个爆点：{peaks}'
    assert len(names) == 8, f'名牌应为 8 位，实际 {len(names)}'
    assert len(subs) == 30
    assert sum(1 for x in out if x['rerun']) == 3, '重跑清单应为 3 镜（最小改动验证）'
    emo = [x['emotion'] for x in out]
    assert emo[0] >= 6 and max(emo) == 10, '情绪曲线起点/峰值异常'

    script = dict(
        title='风云决·群侠 39s 短剧剧本层重构（一场约战前的八个瞬间）',
        platform='抖音 / 快手 竖屏信息流投放的横版国风武侠混剪',
        logline='八位惹不起的人，都在赶赴同一场决战；第九个瞬间，留给看的人。',
        structure='三段式 立(0-13.9) / 破(13.9-27.1) / 决(27.1-39.0)',
        hook='这江湖，有八个人惹不起（0.0-1.7s 清单式钩子）',
        ending_hook='第八个人，是你（37.85-39.04s 主题层反转）',
        reversal=[
            '事件层 @20：不是轮番亮相，是奔赴同一场约战',
            '动机层 @22：不是亮相，是决裂',
            '主题层 @30：第八个人是观众，闭环「世人皆有武侠梦」',
        ],
        peak_shots=peaks,
        act_windows=ACT,
        rerun_shots=reruns,
        source_template='templates/fengyunjue_v8_4_39s_shots.json',
        note='剧本层只定义戏；提示词增量见 rerun_hint，后期层见 v8_5_titles_config.json',
        shots=out,
    )
    OUT_SCRIPT.write_text(json.dumps(script, ensure_ascii=False, indent=2), encoding='utf-8')

    cfg = dict(
        source_video='/root/ComfyUI/output/FYJ84_final_39s.mp4',
        out_video='/root/ComfyUI/output/FYJ85_final_39s_storyboard.mp4',
        preview='/root/fyj_v85/preview_storyboard_640.mp4',
        font='/root/ComfyUI/custom_nodes/ComfyUI-ZMG-Nodes/fonts/Songti.ttc',
        subtitles=subs, cards=CARDS, nameplates=names,
    )
    OUT_TITLES.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding='utf-8')

    print('=== V8.5 剧本层编译器自检 ===')
    print('镜头数', len(out), '| 幕爆点', peaks, '| 名牌', len(names), '| 字幕', len(subs))
    print('情绪曲线', '-'.join(str(x) for x in emo))
    print('需重跑镜', [x['id'] for x in reruns])
    for x in reruns:
        print('  ', x['id'], f"{x['t_in']:.1f}-{x['t_out']:.1f}s", x['hint'])
    print('产出', OUT_SCRIPT.name, '/', OUT_TITLES.name)


if __name__ == '__main__':
    main()
