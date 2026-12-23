#!/usr/bin/env python3
"""V9.3 世界设定册 / 人物归位档编译器（零 GPU，不改任何已交付成片与 V9.1 权威总表）。

要回答的硬伤（用户 12-23 提出）：
  1. 郭靖 / 杨过 / 黄蓉「都很奇怪」——三位定妆图与东方不败、张三丰不同源，
     且缺角色辨识符号（黄蓉竟是女童双丫髻、杨过是中年浪子且自带剑鞘、郭靖是偶像剧男主）。
  2. 八位群侠「不是一个时期的人」——跨《天龙》《射雕》《神雕》《倚天》《笑傲》
     五部，北宋 1090 → 明中期约 1509，约 419 年，正史里绝无可能同框。

定案：**不删人、不推翻 8 张定妆图与 90 镜**；补「梦 / 英雄帖跨时代召集」世界设定，
把时代错位从 bug 变成全片设定与卖点；同时给出 3 张定妆图同源重制清单与逐人辨识符号。

本档只读 V9 剧本档、V9.1 发行总表、第 1/2/3 集可生成档与字卡配置，
产出 templates/fengyunjue_v9_3_world_bible.json；不执行 ffmpeg、不生成图、不改字卡权威总表。

用法： python3 tools/v9_3_build_world.py
"""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
T = ROOT / 'templates'
DST = T / 'fengyunjue_v9_3_world_bible.json'

SCRIPT = json.load(open(T / 'fengyunjue_v9_120s_script.json'))
RELEASE = json.load(open(T / 'fengyunjue_v9_1_release.json'))
SHOTS = {s['id']: s for s in SCRIPT['shots']}
EP_SHOTS = {ep: json.load(open(T / f'fengyunjue_v9_ep{ep}_40s_shots.json'))['shots']
            for ep in (2, 3)}

# ── 1. 年代表（故事内年代，来源：澎湃《金庸武侠小说历史朝代考》、
#    百度百科《金庸武侠大全之门派与武功》年代排序、新垣平《剑桥简明金庸武侠史》书摘）
CHRONOLOGY = [
    dict(cast='乔峰', work='天龙八部', dynasty='北宋', year=1090, year_end=1094,
         note='大宋元丰六年（宋神宗），八人中故事年代最早'),
    dict(cast='郭靖', work='射雕英雄传', dynasty='南宋', year=1204, year_end=1227,
         note='郭靖杨康之名寓靖康之耻；与黄蓉同书'),
    dict(cast='黄蓉', work='射雕英雄传', dynasty='南宋', year=1204, year_end=1227,
         note='与郭靖同书同代'),
    dict(cast='杨过', work='神雕侠侣', dynasty='南宋末', year=1236, year_end=1260,
         note='杨康之子，衔接射雕；与小龙女同书'),
    dict(cast='小龙女', work='神雕侠侣', dynasty='南宋末', year=1236, year_end=1260,
         note='与杨过同书同代'),
    dict(cast='张三丰', work='倚天屠龙记', dynasty='元末', year=1337, year_end=1359,
         note='张真人；活跃期约 1300 后，倚天结束时仍健在'),
    dict(cast='令狐冲', work='笑傲江湖', dynasty='明中期', year=1509, year_end=1509,
         note='无明确朝代，据武当/张三丰与《鹿鼎记》「前朝令狐冲大侠」推断为明；'
              '《剑桥简明金庸武侠史》定 1509 前后'),
    dict(cast='东方不败', work='笑傲江湖', dynasty='明中期', year=1509, year_end=1509,
         note='与令狐冲同书同代'),
]

# ── 2. 世界设定：把「不是一个时期」变成设定
WORLD_RULE = {
    'genre': '不是历史正剧，是「梦的江湖」——跨作品群侠同框的类型片',
    'premise': '世人皆有武侠梦：不同朝代的侠客，被同一张英雄帖召进同一个梦、同一日、同一处',
    'rules': [
        dict(id='R1', name='帖无朝代',
             text='英雄帖是跨时代的召集令，不写年号、不问出处；八位只认帖不认彼此的年代',
             anchor='31 英雄帖拍案 / 58「九张帖，只发出八张」/ 60「发帖的人，不在八人之中」'),
        dict(id='R2', name='梦无古今',
             text='同框发生在梦里，故北宋的乔峰可与明中期的东方不败同赴一战，观众不作史学考据',
             anchor='11 章节卡「世人皆有武侠梦 / 可江湖从不问你愿不愿意」是全剧世界观的明示'),
        dict(id='R3', name='第九人是观众',
             text='做梦的人不在任何朝代：观众是第九人、也是发帖人，梦与帖都不受朝代限制',
             anchor='90「第九个人，是你 / 这张帖，是你发的」把观众拉进因果起点'),
    ],
    'why_not_delete': [
        '用户明确要「金庸群侠 + 名句」群像，参考的抖音原片本身就是跨作品群侠混剪',
        '删到同一时期等于推翻 8 张定妆图、90 镜、V8.6/V9.2 已交付 40s 成片与 REF2VA 机制',
        '跨时代恰是「武侠梦」类型魅力所在，补设定比删人物收益高得多',
    ],
    'forbidden_in_script': [
        '同一朝代', '同一时期', '同时代的人', '同一年间的江湖',
    ],
    'cost': '纯剧本层 + 可选 2 条零 GPU 字卡；画面层逐字不动',
}

# ── 3. 定妆图同源诊断（8 张逐张）
VISUAL_BIBLE = {
    'canonical_style': {
        'source': '以东方不败 dongfang_v4.jpg / 张三丰 zhangsanfeng_v4.jpg 为准',
        'look': 'AI 国风渲染定妆：35mm 胶片细颗粒、高调柔光、暖灯笼散景、青金/红金调、'
                '正面清晰全脸、浅景深虚化前景、雾化烟尘',
        'why': 'V7.8 起确立的 4 色块造型锚与 H3 REF2VA 锁脸机制均按此口径校准',
    },
    'diagnosis': [
        dict(cast='东方不败', file='dongfang_v4.jpg', source_type='ai_render',
             status='基准', problem=None),
        dict(cast='张三丰', file='zhangsanfeng_v4.jpg', source_type='ai_render',
             status='基准', problem=None),
        dict(cast='郭靖', file='guojing_v4.jpg', source_type='live_action_still',
             status='需重制', problem='写实影视剧照质感、棕粗布交领束发的通用古装男主；'
                                '缺郭靖的质朴厚重与大漠/弓的辨识符号'),
        dict(cast='杨过', file='yangguo_v4.jpg', source_type='live_action_still',
             status='需重制', problem='中年浪子脸、灰绿衣，非黑衣散发少年/中年杨过；'
                                '背后自带黑剑鞘（V8.6 29 镜「背后细剑鞘」即由此而来）；'
                                '缺断臂空袖与玄铁重剑'),
        dict(cast='黄蓉', file='huangrong_v4.jpg', source_type='live_action_still',
             status='需重制', problem='古装女童双丫髻、童颜白衣，非《射雕》少女黄蓉；'
                                '与郭靖同框像父女，正是「很奇怪」的最强来源'),
        dict(cast='小龙女', file='xiaolongnv_v4.jpg', source_type='ai_render',
             status='待校验', problem='需确认是否与两张基准同口径'),
        dict(cast='令狐冲', file='linghuchong_v4.jpg', source_type='ai_render',
             status='待校验', problem='需确认是否与两张基准同口径；短剑护格须入图'),
        dict(cast='乔峰', file='qiaofeng_v4.jpg', source_type='ai_render',
             status='待校验', problem='需确认是否与两张基准同口径；毛领粗袍须入图'),
    ],
    'root_cause': '「整体画风不一致 / 猜不出谁是谁」的根因之一在参考图层：'
                  '8 张定妆图不是同一渲染口径，LUT、切点、运镜都修不掉。',
    'note': '本轮只出诊断与重制提示词，不生成图片、不替换已交付成片的参考图。',
}

# ── 4. 三位人物归位（用户点名的「都很奇怪」）
CAST_FIX = {
    '郭靖': dict(
        symbol='赭褐劲装、高束发、质朴方脸、腰间弯弓与箭囊',
        weapon='弓（弯弓射雕，13/50 镜）；弓只作压帖道具时不得放箭（34 镜）',
        one_shot_action='一眼顺箭杆眯起，拉满后定住，不转身不旋身',
        one_line='拙、正、重：侠之大者，为国为民',
        current_gap='定妆图无弓、无大漠质感、脸偏偶像剧',
        image_prompt='AI 国风渲染定妆，正面清晰全脸，35mm 胶片细颗粒高调柔光、暖灯笼散景、'
                     '青金调；赭褐色粗布劲装、高束发、质朴厚重方脸，左侧腰间一张弯弓与箭囊清晰可辨，'
                     '浅景深虚化前景，雾化烟尘，与红衣东方不败同一渲染口径',
        priority='P0'),
    '杨过': dict(
        symbol='黑衣散发、右侧空袖（断臂）、玄铁重剑（阔身无锋钝剑）',
        weapon='玄铁重剑；严禁 staff / 长棍 / 长枪 / 背后剑鞘',
        one_shot_action='一次性抬眼、拳锋捣向镜头后定住；重剑只做一次性劈/格挡',
        one_line='孤、烈、执：赴这一日，惧再离散',
        current_gap='定妆图为中年浪子脸、灰绿衣、背后自带黑剑鞘；'
                    '25/26 镜正文写 staff 却挂杨过，即由此误配',
        image_prompt='AI 国风渲染定妆，正面清晰全脸，35mm 胶片细颗粒高调柔光、暖灯笼散景、'
                     '青金调；黑色粗布长袍、长发披散、右侧衣袖空荡掖在腰带（断臂），'
                     '左手拄一柄阔身无锋的玄铁重剑且剑尖点地，无剑鞘、无长杆、无第二件兵器，'
                     '浅景深虚化前景，雾化烟尘，与红衣东方不败同一渲染口径',
        priority='P0'),
    '黄蓉': dict(
        symbol='少女双辫、浅绿白衫、灵动慧黠（非女童、非双丫髻）',
        weapon='无兵器；用拾帖、回眸、俯身等小动作立人设',
        one_shot_action='俯身拾帖、一次性回眸浅笑，不语、不转身不旋身',
        one_line='慧、柔、藏：欲他平安回来，惧说出口的送别',
        current_gap='定妆图为古装女童双丫髻童颜，与郭靖同框像父女；'
                    'V9 人物设定册 2.0 写「双辫、浅绿白衫」与图不符',
        image_prompt='AI 国风渲染定妆，正面清晰全脸，35mm 胶片细颗粒高调柔光、暖灯笼散景、'
                     '青金调；十七八岁少女，两条细辫垂肩，浅绿内衫外罩素白窄袖襦衣，'
                     '眼神灵动慧黠带一点狡黠笑意，无珠钗、无双丫髻、无童颜，'
                     '浅景深虚化前景，雾化烟尘，与红衣东方不败同一渲染口径',
        priority='P0'),
}

# ── 5. 可选零 GPU 字卡增量（不回改 V9.1 权威 suspense 链、不动 V9.2 已交付验证片）
WORLD_CARDS = [
    dict(id='03', text='这江湖，没有朝代', function='问（世界设定宣告）',
         why='03 赴约动线建立镜，e7 气口，未被 12 suspense / 9 cards / hooks 占用'),
    dict(id='14', text='不在同一个朝代，却在同一日', function='惊（点破设定）',
         why='14 亮度峰值气口，e7，字幕仅「人心」，中部字位可容纳'),
]
# 现有权威字卡镜号（新卡必须避开）
USED = ({x['id'] for x in RELEASE['suspense']} |
        {x['id'] for x in RELEASE['cards']} |
        {x['id'] for x in RELEASE['hooks']['open']} |
        {x['id'] for x in RELEASE['hooks']['close']})

# ── 6. 执帖人 4 镜：跨时代送帖的机制化身（承接 V9.1 eyes，补可生成字段）
EYES_SHOTS = [
    dict(near_shot='32', cast='执帖人', kind='空镜', h3_mode='t2va',
         core='A straw-hatted figure seen only from behind passes once across a quiet '
              'notice stall holding one unsealed letter, no face and no front view '
              'anywhere in the frame, the single pass finishing in the first moment.',
         note='只露背影/斗笠，不挂人物参考图；落在 32 接帖连切附近'),
    dict(near_shot='43', cast='执帖人', kind='道具特写', h3_mode='t2va',
         core='One hand presses a letter flat onto a wet stone railing while a mooring '
              'rope sways once and stops, no face and no figure appears anywhere in the frame.',
         note='一只手 + 缆绳，避开换脸与兵器先验'),
    dict(near_shot='58', cast='执帖人', kind='道具特写', h3_mode='t2va',
         core='Eight letters lie stacked in one pile with a ninth letter resting on top, '
              'a corner lifting once in the night air and settling, no person and no face '
              'in the frame.',
         note='与 58 镜「九张帖，只发出八张」悬念字幕同镜语义呼应，'
              '但 suspense 在中部字位、画面为道具特写，不冲突'),
    dict(near_shot='89', cast='执帖人', kind='空镜', h3_mode='t2va',
         core='On an empty stone terrace one letter lies on the bare slab with a single '
              'corner turned up by the night wind and holding still, no person, no face '
              'and no figure appears anywhere in the frame.',
         note='给 90「这张帖，是你发的」递道具；不进 90 镜硬清单'),
]

# ── 7. 86/88 悬念字幕与画面语义对调的裁定（同属自洽问题，一并定案）
SUSPENSE_FIX = {
    'finding': '86 镜画面为「灯笼渐定」，却配「剑落在石台上，没人拾」；'
               '88 镜画面正是「短剑落石台、无人拾」，却配「灯灭了，帖还在」。两句整体对调。',
    'ruling': '88 改用「剑落在石台上，没人拾」（与 CORE 逐字对应）；'
              '86 精确改为「灯影定了，帖还在」（与灯笼渐定对应，且避免与 90 镜'
              '「single hanging lantern goes dim」的灯灭意象重复）。',
    'function_unchanged': {'86': '疑（虐点）', '88': '惊（虐点）'},
    'status': '本轮在权威源 tools/v9_1_build_release.py 修定并重编派生配置',
}

# ── 8. 审核项重估（诚实标注哪些仍依赖 GPU/资产层）
AUDIT_DELTA = [
    dict(item='情节逻辑自洽', before=2, after=7,
         reason='数字矛盾已由 V9.1 统一；本轮补跨时代世界设定与 86/88 字幕裁定。'
                '但不同源定妆图仍在画面层，未满分'),
    dict(item='代入感优先', before=3, after=5,
         reason='执帖人 4 镜可生成档就绪（T2VA、无新定妆图），'
                '但尚未生成画面，仅机制与文案层成立'),
    dict(item='情绪过山车 / 爽虐交替', before=5, after=7,
         reason='86–89 虐点字幕落位，且 86/88 与画面对齐后「离散的代价」视听一致'),
    dict(item='每集一个反转', before=4, after=4,
         reason='@22 仍只是字卡层反转，画面层未兑现，不涨分'),
    dict(item='平台适配与算法优化', before=5, after=9,
         reason='V9.1 已补齐 4 平台物料与「1 主片 + 3 切片」形态；'
                '本轮只做可执行性确认，非 V9.3 新增功劳'),
]
SCORE_BEFORE = 68


def main():
    # --- 年代自检
    casts = {c['cast'] for c in CHRONOLOGY}
    assert casts == {'东方不败', '张三丰', '杨过', '小龙女', '郭靖', '黄蓉',
                     '令狐冲', '乔峰'}, '年代表未覆盖 8 位群侠'
    span = max(c['year'] for c in CHRONOLOGY) - min(c['year'] for c in CHRONOLOGY)
    assert span == 419, ('年代跨度计算错误', span)
    assert len({c['work'] for c in CHRONOLOGY}) == 5, '应跨 5 部作品'
    # 与剧本档 cast 对齐
    script_casts = {c for x in SCRIPT['shots'] for c in x['cast'].split(' / ')
                    if c not in ('—', '八人', '观众')}
    assert script_casts == casts, ('年代表与剧本档人物不符', script_casts ^ casts)

    # --- 世界设定自检
    assert len(WORLD_RULE['rules']) == 3
    assert {r['id'] for r in WORLD_RULE['rules']} == {'R1', 'R2', 'R3'}
    anchor_blob = ' '.join(r['anchor'] for r in WORLD_RULE['rules'])
    for sid in ('11', '31', '58', '60', '90'):
        assert sid in anchor_blob, ('世界设定锚点缺镜', sid)
    for bad in WORLD_RULE['forbidden_in_script']:
        assert bad not in anchor_blob and bad not in WORLD_RULE['premise']

    # --- 定妆图诊断自检
    diag = VISUAL_BIBLE['diagnosis']
    assert len(diag) == 8 and {d['cast'] for d in diag} == casts
    p0 = [d['cast'] for d in diag if d['status'] == '需重制']
    assert set(p0) == {'郭靖', '杨过', '黄蓉'}, ('重制清单应为用户点名 3 位', p0)
    assert [d['source_type'] for d in diag if d['cast'] in p0] == ['live_action_still'] * 3
    assert {d['source_type'] for d in diag if d['status'] == '基准'} == {'ai_render'}

    # --- 人物归位自检
    assert set(CAST_FIX) == {'郭靖', '杨过', '黄蓉'}
    for name, v in CAST_FIX.items():
        for k in ('symbol', 'weapon', 'one_shot_action', 'one_line',
                  'current_gap', 'image_prompt', 'priority'):
            assert v.get(k), (name, k)
        assert v['priority'] == 'P0'
        assert 'AI 国风渲染' in v['image_prompt'] and '同一渲染口径' in v['image_prompt']
    assert 'staff' in CAST_FIX['杨过']['weapon'] and '严禁' in CAST_FIX['杨过']['weapon']
    assert '女童' in CAST_FIX['黄蓉']['current_gap']

    # --- 字卡增量自检（避开权威镜号、落气口镜、≤16 字）
    for c in WORLD_CARDS:
        assert c['id'] in SHOTS, ('字卡镜号越界', c['id'])
        assert c['id'] not in USED, ('与权威字卡/悬念链同镜', c['id'])
        assert len(c['text']) <= 16, ('字卡超 16 字', c['id'])
        assert SHOTS[c['id']]['episode'] == 1 and SHOTS[c['id']]['emotion'] <= 7
    assert len({c['id'] for c in WORLD_CARDS}) == len(WORLD_CARDS)

    # --- 执帖人镜自检
    assert len(EYES_SHOTS) == 4
    assert {e['near_shot'] for e in EYES_SHOTS} == {'32', '43', '58', '89'}
    for e in EYES_SHOTS:
        assert e['h3_mode'] == 't2va' and e['near_shot'] in SHOTS
        assert 'no face' in e['core'], ('执帖人不得露正脸', e['near_shot'])
        assert len(e['core']) > 80

    # --- 审核重估自检
    audit_items = {a['item'] for a in RELEASE['audit']}
    for d in AUDIT_DELTA:
        assert d['item'] in audit_items, ('审核项名不符', d['item'])
        assert 0 <= d['before'] <= d['after'] <= 10
    # 精确口径：13 项平均 *10 → 原分 68；每涨 1 分对总分贡献 10/13≈0.77
    delta = sum(d['after'] - d['before'] for d in AUDIT_DELTA)
    score_after = round(SCORE_BEFORE + delta * 10 / 13)
    assert score_after > SCORE_BEFORE and score_after < 85

    doc = {
        'title': '风云决·群侠 V9.3 世界设定册与人物归位档',
        'trigger': '用户 2026-12-23：郭靖/杨过/黄蓉都很奇怪，'
                   '而且和张三丰、东方不败也不是一个时期的人',
        'verdict': '不删人、不推翻 8 张定妆图与 90 镜；'
                   '补跨时代召集的世界设定，把时代错位变成设定与卖点；'
                   '3 张不同源定妆图列入 P0 同源重制',
        'chronology': dict(entries=CHRONOLOGY, span_years=span,
                           works=len({c['work'] for c in CHRONOLOGY}),
                           earliest='乔峰 1090 北宋', latest='东方不败/令狐冲 约 1509 明中期',
                           sources=['澎湃新闻《金庸武侠小说历史朝代考》',
                                    '百度百科《金庸武侠大全之门派与武功》年代排序',
                                    '新垣平《剑桥简明金庸武侠史》书摘（新京报）']),
        'world_rule': WORLD_RULE,
        'visual_bible': VISUAL_BIBLE,
        'cast_fix': CAST_FIX,
        'world_cards': dict(cards=WORLD_CARDS,
                            status='可选零 GPU 增量；装配 120s 时并入字卡层，'
                                   '不回改 V9.1 权威 suspense 链、不动 V9.2 已交付 40s 验证片'),
        'eyes_shots': dict(shots=EYES_SHOTS,
                           status='optional_add，不进 90 镜硬清单；需 GPU 才兑现代入感'),
        'suspense_fix_86_88': SUSPENSE_FIX,
        'audit_delta': dict(items=AUDIT_DELTA, score_before=SCORE_BEFORE,
                            score_estimate_after=score_after,
                            note='V9.3 定案状态相对 V9 审核基线（68 分）的重估，'
                                 '含 V9.1 已兑现但当时未计入的 4 分平台物料；'
                                 '仅按有据可依的 5 项变动估算，其余 8 项未重估，'
                                 '因画面/资产层未兑现，不虚涨分数'),
        'boundary': '剧本层 + 资产层诊断；零 GPU、零出图、'
                    '不改 V8.6/V9.2 已交付成片、不改 V9 90 镜机器档与 V9.1 权威 suspense 链。',
    }
    DST.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding='utf-8')
    print('V9_3_WORLD_OK', DST.name)
    print('  年代跨度 %d 年 / %d 部作品 / 8 位群侠' % (span, len({c['work'] for c in CHRONOLOGY})))
    print('  P0 同源重制', ', '.join(p0))
    print('  世界设定字卡', [(c['id'], c['text']) for c in WORLD_CARDS])
    print('  执帖人镜', [e['near_shot'] for e in EYES_SHOTS])
    print('  审核 %d → 约 %d（仅 5 项有据变动）' % (SCORE_BEFORE, score_after))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
