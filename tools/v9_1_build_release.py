#!/usr/bin/env python3
"""V9.1 字卡与分平台发行文案总表编译器。

阶段五「剧本优化与交付」的可执行产物：把 V9 审核出的四类结构问题
（数字矛盾 / 无代入视角 / 对白缺失 / 时长形态）落成零 GPU 的字卡层修订
与分平台发行物料，并做机器自检，保证与 90 镜机器档不打架。

输出：templates/fengyunjue_v9_1_release.json
依赖：templates/fengyunjue_v9_120s_script.json、templates/fengyunjue_v9_120s_cuts.json
"""
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = os.path.join(ROOT, 'templates')
V9 = json.load(open(os.path.join(T, 'fengyunjue_v9_120s_script.json')))
CUTS = json.load(open(os.path.join(T, 'fengyunjue_v9_120s_cuts.json')))
SHOTS = {x['id']: x for x in V9['shots']}
DST = os.path.join(T, 'fengyunjue_v9_1_release.json')

# ── 1. 数字统一：八位群侠 = 帖上八个名字；第九人 = 发帖人 = 观众 ──────────
NUMBER_RULE = {
    'v9_problem': '「八个人惹不起」+「发帖人不在八人之中」+「第八个人，是你」三者互斥：八位已满，'
                  '再加发帖人应为第九人，观众无法定位「你」替换了谁。',
    'v9_1_fix': '统一为「第九个人，是你」，并进一步揭晓「这张帖，是你发的」——'
                '观众从旁观者变成因果起点，同时补上代入感。',
    'canonical': {
        'eight': '英雄帖上的八个名字（东方不败 / 张三丰 / 杨过 / 小龙女 / 郭靖 / 黄蓉 / 令狐冲 / 乔峰）',
        'ninth': '发帖人 = 第九个人 = 观众',
        'closing_line': '第九个人，是你',
        'closing_twist': '这张帖，是你发的',
        'theme_anchor': '世人皆有武侠梦（11 镜，不变的落点）',
    },
    'forbidden': ['第八个人，是你'],
    'rejected_alternative': '把八人之一虚位化、结尾揭晓「第八个人是你」更炸，但要删一位群侠镜头、'
                            '与 8 张定妆图 REF2VA 机制冲突；按执行落地优先原则不采用。',
    'cost': '仅字卡层，零 GPU，不动 V8.6 已交付成片',
}

# ── 2. 执帖人：画面内的观众眼睛（不新增定妆图） ─────────────────────────
EYES = {
    'name': '执帖人（送帖少年）',
    'function': '不是第九位高手，是观众的眼睛：跟着他看八人、跟着他发现帖，'
                '结尾字卡把身份交还给观众。解决「8 人群像无代入视角」。',
    'mode': 'T2VA 空镜 / 道具特写，只露手、背影、斗笠，不露正脸',
    'cast_picture': None,
    'why_ai_friendly': '手 / 背影 / 道具避开换脸与兵器先验风险，且无需新增定妆图',
    'optional_add': [
        {'near_shot': '32', 'content': '斗笠背影从帖摊前掠过，手里一张未封的帖', 'kind': '空镜'},
        {'near_shot': '43', 'content': '渡口缆绳轻晃，一只手把帖压在石栏上', 'kind': '道具特写'},
        {'near_shot': '58', 'content': '八张帖叠成一摞，最上面还压着第九张', 'kind': '道具特写'},
        {'near_shot': '89', 'content': '空石台上，一张帖被夜风翻起一角', 'kind': '空镜'},
    ],
    'status': 'optional_add，不进 90 镜硬清单；不补也能靠字卡层成立',
}

# ── 3. 悬念字幕链：承担对白功能（H3 voice_mode=none 下的最优解） ──────────
# 落在气口/低值镜，避开剧情字卡镜；每句 ≤16 字；与歌词行不同字位。
SUSPENSE = [
    {'id': '05', 'text': '有人先动了', 'function': '问'},
    {'id': '10', 'text': '八张帖，同一日', 'function': '疑'},
    {'id': '22', 'text': '名牌不是名字，是帖上的名字', 'function': '惊（第1集独立反转）'},
    {'id': '28', 'text': '原来不是一路人', 'function': '悟'},
    {'id': '36', 'text': '帖子只写了一行', 'function': '问'},
    {'id': '43', 'text': '渡口没有人等', 'function': '疑'},
    {'id': '51', 'text': '他们都在赶同一日', 'function': '惊'},
    {'id': '58', 'text': '九张帖，只发出八张', 'function': '悟（铺垫第九人）'},
    {'id': '75', 'text': '话没说完，人先走了', 'function': '问'},
    # V9.3 裁定（12-23）：原 86/88 两句与第 3 集画面整体对调——
    # 86 镜 CORE 是「灯笼渐定」，88 镜 CORE 才是「短剑落石台、无人拾」。
    # 88 改回画面原句；86 精确改为「灯影定了，帖还在」，避免与 90 镜灯灭意象重复。
    {'id': '86', 'text': '灯影定了，帖还在', 'function': '疑（虐点）'},
    {'id': '88', 'text': '剑落在石台上，没人拾', 'function': '惊（虐点）'},
    {'id': '89', 'text': '只剩一个空位', 'function': '悟（虐点，让位 90 反转）'},
]

# 字幕 ↔ 画面语义对齐裁定（V9.3 落地，权威源在此，派生配置不得自行改文本）
SUSPENSE_ALIGN = {
    '86': dict(text='灯影定了，帖还在', shot_beat='灯笼渐定 / 光静成一汪',
               old_text='剑落在石台上，没人拾'),
    '88': dict(text='剑落在石台上，没人拾', shot_beat='短剑落石台、无人拾',
               old_text='灯灭了，帖还在'),
}

# ── 4. 集首 / 集尾钩子（集尾升级为「下一秒」式） ────────────────────────
HOOKS = {
    'open': [
        {'id': '01', 'text': '这江湖，有八个人惹不起', 'episode': 1,
         'note': '红衣正脸 + 东方不败名牌，设问式清单钩子'},
        {'id': '31', 'text': '谁发的英雄帖？', 'episode': 2,
         'note': '英雄帖拍案、朱印未干，强道具钩子'},
        {'id': '61', 'text': '不是来赴约的', 'episode': 3,
         'note': 'V9.1 新增：红幕炸开青衫对红袍，把动机层反转前置成集首钩子'},
    ],
    'close': [
        {'id': '30', 'text': '谁有资格让这八个人同时动身？\n下一秒，帖就到了', 'episode': 1,
         'upgrade_from': '谁有资格让这八个人同时动身？',
         'points_to': '31 镜英雄帖拍案'},
        {'id': '60', 'text': '可发帖的人，不在八人之中\n下一秒，红幕就要掀开', 'episode': 2,
         'upgrade_from': '原来他们赴的是同一场约\n可发帖的人，不在八人之中',
         'points_to': '61 镜红幕炸开正邪对线'},
        {'id': '90', 'text': '第九个人，是你\n这张帖，是你发的', 'episode': 3,
         'upgrade_from': '第八个人，是你',
         'points_to': '全剧主题闭环，落在 T2VA 空镜'},
    ],
    'rule': '集尾一律「悬念 + 下一秒」双行，指向下一集第一个动作，而非静态设问',
}

# ── 5. 剧情字卡（8 组，V9 原 7 组的修订版） ────────────────────────────
CARDS = [
    {'id': '11', 'text': '世人皆有武侠梦\n可江湖从不问你愿不愿意', 'change': '不变', 'type': '章节反问'},
    {'id': '13', 'text': '侠之大者，为国为民', 'change': '不变', 'type': '原典名句'},
    {'id': '30', 'text': '谁有资格让这八个人同时动身？\n下一秒，帖就到了', 'change': '升级为下一秒式', 'type': '集尾钩子'},
    {'id': '31', 'text': '谁发的英雄帖？', 'change': '不变', 'type': '集首钩子'},
    {'id': '50', 'text': '侠之大者，为国为民', 'change': '不变', 'type': '原典名句（二次呼应）'},
    {'id': '60', 'text': '可发帖的人，不在八人之中\n下一秒，红幕就要掀开', 'change': '升级为下一秒式', 'type': '集尾钩子 + 事件层反转'},
    {'id': '61', 'text': '不是来赴约的', 'change': 'V9.1 新增', 'type': '集首钩子（动机层前置）'},
    {'id': '90', 'text': '第九个人，是你\n这张帖，是你发的', 'change': '数字统一 + 反转加码', 'type': '主题层反转'},
]

# ── 6. 虐点补位（第3集 86–89 从「静」改「虐」） ────────────────────────
CRUELTY = {
    'shots': ['86', '87', '88', '89'],
    'v9': '收束气口，情绪性质为「静」',
    'v9_1': '离散的代价，情绪性质为「虐」：按镜号 86 灯影渐定 / 87 水雾落回 / '
            '88 落剑无人拾 / 89 空石台，用字幕链给出代价，'
            '把 @90 从「高点续高点」变成「低点反转」',
    'cost': '纯字卡层，画面逐字不动',
    'evidence': 'V9 情绪曲线 86–89 = 6/5/6/5，是全剧最低谷，此前只当气口用，未兑现情绪价值',
}

# ── 7. 分平台发行物料 ──────────────────────────────────────────────────
PLATFORMS = [
    {
        'platform': '抖音', 'role': '主投',
        'format': '1×120s 完整版主投 + 3×40s 切片入合集（不强行三集联播）',
        'titles': ['这江湖，有八个人惹不起',
                   '八张英雄帖，第九个名字是你',
                   '金庸群侠同赴一战，看到最后一句破防'],
        'cover_shot': '01', 'cover_note': '红衣正脸 + 东方不败名牌 + 设问字卡，信息流缩略图可辨',
        'first_3s_copy': '这江湖，有八个人惹不起',
        'hashtags': ['#金庸', '#武侠', '#国风', '#风云决', '#AI短剧', '#群像', '#侠之大者'],
        'post_window': '19:00–22:00',
        'comment_pin': '第九个人是谁？评论区等你认领',
        'edit_note': '横版画面上下留白做字卡区，不硬裁 9:16，以免切掉兵器与名牌；'
                     '切片各自带集首钩子与集尾「下一秒」钩子',
    },
    {
        'platform': '快手', 'role': '引流',
        'format': '3×40s 切片优先，120s 完整版补投',
        'titles': ['八个人同时动身，就为一张帖',
                   '这才是国风武侠该有的样子',
                   '满弓那一下，我看了十遍'],
        'cover_shot': '13', 'cover_note': '郭靖满弓射雕 +「侠之大者」名句，动作与名句同框',
        'first_3s_copy': '江湖上惹不起的八个人，今天全动了',
        'hashtags': ['#国风武侠', '#金庸群侠', '#武侠梦', '#老铁爱看'],
        'post_window': '12:00–13:00 / 19:00–21:00',
        'comment_pin': '八个人里，你最像谁？',
        'edit_note': '名句字卡与名牌放大，静音播放也能读懂；口语化标题，去书面腔',
    },
    {
        'platform': '微信视频号', 'role': '情感向扩散',
        'format': '1×120s 完整版（情感向），不做切片',
        'titles': ['世人皆有武侠梦',
                   '一张英雄帖，八个人的江湖',
                   '看了三遍，最后一句才懂'],
        'cover_shot': '11', 'cover_note': '章节卡「世人皆有武侠梦」+ 红幕，社交转发识别度高',
        'first_3s_copy': '世人皆有武侠梦',
        'hashtags': ['#武侠', '#金庸', '#国风', '#任贤齐风云决'],
        'post_window': '20:00–22:00',
        'comment_pin': '转发给当年陪你追剧的人',
        'edit_note': '主题句停留延长，字卡字号加大；强化情怀与代际共鸣，不强调 AI 技术',
    },
    {
        'platform': 'B站', 'role': '深度沉淀',
        'format': '120s 完整版 + 简介长文；可另拆 P1/P2/P3 三集',
        'titles': ['【国风武侠】八张英雄帖与第九个人：一场约战前的九十个瞬间',
                   '用 AI 复刻金庸群侠，我拆了原片 231 帧',
                   '三集短剧剧本拆解：清单式钩子 + 三层反转'],
        'cover_shot': '60', 'cover_note': '八帖叠一帖的事件层反转画面，考据感强',
        'first_3s_copy': '英雄帖上写了八个名字',
        'hashtags': ['#国风', '#武侠', '#金庸', '#AI视频', '#短剧剧本', '#分镜'],
        'post_window': '周末 18:00–21:00',
        'comment_pin': '设定与镜号对照表在简介，欢迎捉虫',
        'edit_note': '简介放世界观、八人出处、九人结构、90 镜表与 V9.1 审核结论；'
                     '允许弹幕补充考据，叙事复杂度可高于信息流版本',
    },
]

# ── 8. 审核总表（按专家爆款公式逐条卡） ────────────────────────────────
AUDIT = [
    {'item': '前 3 秒黄金钩子', 'spec': '每集 3 秒内强冲突或悬念',
     'v9': '01 设问 / 31 英雄帖拍案 / 61 红幕炸开，三集各自独立',
     'verdict': '部分达标', 'score': 8, 'action': '集首钩子保持，61 补字卡「不是来赴约的」'},
    {'item': '开局爆点', 'spec': '第一集前段出现全剧最强爆点之一',
     'v9': '第1集 @06 剑气击水、@13 满弓（10 分），但全剧峰值在 @85',
     'verdict': '达标', 'score': 8, 'action': '不改动画面，靠切片封面强化 @13'},
    {'item': '每集一个反转', 'spec': '每集独立反转',
     'v9': '仅 @60 事件层、@90 主题层；第1集 20/22 已改伏笔',
     'verdict': '不达标', 'score': 4, 'action': '@22 悬念链「名牌不是名字，是帖上的名字」作第1集事件层小反转'},
    {'item': '每三集一个大爆点', 'spec': '三集一个高潮',
     'v9': '@85 动作峰值 + @90 主题反转', 'verdict': '达标', 'score': 9, 'action': '保持'},
    {'item': '爆点密度', 'spec': '每约 10 镜一个高潮',
     'v9': '18 个爆点，约每 5 镜一个', 'verdict': '达标', 'score': 10, 'action': '保持'},
    {'item': '结尾悬念', 'spec': '「下一秒会发生什么」式钩子驱动追更',
     'v9': '设问式（30）/ 陈述式（60）/ 主题式（90）',
     'verdict': '部分达标', 'score': 6, 'action': '三组集尾统一升级为「悬念 + 下一秒」双行'},
    {'item': '情绪过山车 / 爽虐交替', 'spec': '完整起伏，爽虐交替',
     'v9': '三集均值 8.00 / 7.73 / 8.27，全高位；气口是「静」不是「虐」',
     'verdict': '不达标', 'score': 5, 'action': '86–89 低谷改「离散的代价」虐点，给 @90 让出落差'},
    {'item': '代入感优先', 'spec': '观众代入单一主角视角',
     'v9': '8 人群像 + 8 名牌，无视角人物',
     'verdict': '不达标', 'score': 3, 'action': '执帖人 4 镜（可选）+「这张帖，是你发的」字卡层把身份交还观众'},
    {'item': '三层反转结构', 'spec': '事件层 → 动机层 → 主题层',
     'v9': '@60 / @62 / @90 分集落位', 'verdict': '达标', 'score': 10, 'action': '主题层加码「发帖人是你」'},
    {'item': '身份揭秘节奏', 'spec': '分批揭露，不一次揭完',
     'v9': '四条对线分三批、名牌分散到 20 个镜', 'verdict': '达标', 'score': 9, 'action': '保持'},
    {'item': 'AI 视频友好性', 'spec': '避免大规模战争、复杂特效',
     'v9': '一次性动作、空镜 T2VA、环境物理反馈、8 张定妆图 REF2VA',
     'verdict': '达标', 'score': 10, 'action': '执帖人只用手/背影/道具，延续同一原则'},
    {'item': '平台适配与算法优化', 'spec': '分平台适配并可执行',
     'v9': '仅 4 条原则，无标题/封面/话题/发布节奏/评论区物料',
     'verdict': '部分达标', 'score': 5, 'action': '补齐 4 平台发行物料与「1 主片 + 3 切片」形态'},
    {'item': '情节逻辑自洽', 'spec': '人物/数字/因果无矛盾',
     'v9': '八个人 / 第九个人 /「第八个人，是你」互斥',
     'verdict': '不达标', 'score': 2, 'action': '统一「第九个人，是你」+「这张帖，是你发的」'},
]

OUT = {
    'title': '风云决·群侠 V9.1 字卡与分平台发行文案总表',
    'stage': 'AI短剧剧本专家 · 阶段五「剧本优化与交付」：整体审核 + 平台优化',
    'source': 'fengyunjue_v9_120s_script.json（90 镜机器档）+ V9 三集短剧剧本体系文档',
    'principle': '零 GPU、不动任何已交付成片；本表只定义字卡层与发行物料',
    'number_rule': NUMBER_RULE,
    'eyes': EYES,
    'suspense': SUSPENSE,
    'suspense_fix': {
        'version': 'V9.3（2026-12-23）',
        'finding': '86 镜画面「灯笼渐定」与 88 镜画面「短剑落石台、无人拾」，'
                   '原 suspense 两句整体对调',
        'ruling': '88 用画面原句「剑落在石台上，没人拾」；'
                  '86 精确改「灯影定了，帖还在」，避开 90 镜灯灭意象',
        'alignment': SUSPENSE_ALIGN,
        'cost': '纯字卡层，零 GPU',
    },
    'hooks': HOOKS,
    'cards': CARDS,
    'cruelty': CRUELTY,
    'platforms': PLATFORMS,
    'audit': AUDIT,
    'layout': {
        'lyric_subtitle': 'y = h - 96，90 条《风云决》歌词三循环，逐字不动',
        'card': 'y = h*0.36–0.47，剧情字卡 / 钩子卡',
        'suspense': 'y = h*0.36–0.47，与 card 同区，故同镜不得并存两类',
        'nameplate': '沿用 V9 机器档 nameplate 字段，20 个镜不动',
        'rule': '双行字卡上限 2 行；单行 ≤16 字；字卡不压歌词行',
    },
    'landing': {
        'zero_gpu_now': ['数字统一', '悬念字幕链 12 条', '三组集尾下一秒钩子', '61 集首钩子',
                         '86–89 虐点字幕', '第1集 @22 独立反转'],
        'optional_shots': '执帖人 4 镜（T2VA 道具/背影，最便宜的补镜，不补也能成立）',
        'recompile': '90 镜字卡层按本表重编；第1集复用 V8.6 无字版 FYJ86_final_40s.mp4',
        'technical_debt': ['25/26 镜 staff 归属杨过', '29 镜定妆图自带剑鞘',
                           '01 镜抬眼望画外被站定正脸参考图压住'],
    },
}

# ── 自检 ───────────────────────────────────────────────────────────────
def check():
    assert len(V9['shots']) == 90 and abs(sum(x['dur'] for x in V9['shots']) - 120.0) < 1e-6
    assert len(CUTS if isinstance(CUTS, list) else CUTS.get('cuts', [])) > 0
    ids = set(SHOTS)
    # 悬念链
    assert len(SUSPENSE) == 12, '悬念链应 12 条'
    card_ids = {c['id'] for c in CARDS}
    susp_ids = [s['id'] for s in SUSPENSE]
    assert len(set(susp_ids)) == 12, '悬念链镜号重复'
    for sid in susp_ids:
        assert sid in ids, ('悬念链镜号越界', sid)
        assert sid not in card_ids, ('同镜并存 card 与 suspense', sid)
        assert len([s for s in SUSPENSE if s['id'] == sid][0]['text']) <= 16
    # V9.3 字幕 ↔ 画面语义对齐裁定（86/88 对调已修）
    by_susp = {s['id']: s for s in SUSPENSE}
    for sid, a in SUSPENSE_ALIGN.items():
        assert by_susp[sid]['text'] == a['text'], ('86/88 裁定未落地', sid)
        assert by_susp[sid]['text'] != a['old_text']
        assert len(a['text']) <= 16
    # 钩子 / 字卡
    assert [h['id'] for h in HOOKS['open']] == ['01', '31', '61']
    assert [h['id'] for h in HOOKS['close']] == ['30', '60', '90']
    assert len(CARDS) == 8
    for c in CARDS:
        assert c['id'] in ids
        assert c['text'].count('\n') <= 1, ('字卡超 2 行', c['id'])
    for h in HOOKS['close']:
        assert '下一秒' in h['text'] or h['id'] == '90', ('集尾非下一秒式', h['id'])
    # 数字一致性：只检查「生效文案」字段；诊断说明允许引用原句作对照
    active = [c['text'] for c in CARDS]
    active += [h['text'] for h in HOOKS['open']] + [h['text'] for h in HOOKS['close']]
    active += [s['text'] for s in SUSPENSE]
    for p in PLATFORMS:
        active += p['titles'] + [p['first_3s_copy'], p['comment_pin']]
    blob = ''.join(active)
    for bad in NUMBER_RULE['forbidden']:
        assert bad not in blob, ('生效文案残留旧数字句', bad)
    assert '第九个人，是你' in blob and '这张帖，是你发的' in blob
    # 执帖人
    assert len(EYES['optional_add']) == 4
    for a in EYES['optional_add']:
        assert a['near_shot'] in ids
    # 平台
    assert len(PLATFORMS) == 4
    for p in PLATFORMS:
        for k in ('platform', 'format', 'titles', 'cover_shot', 'first_3s_copy',
                  'hashtags', 'post_window', 'comment_pin', 'edit_note'):
            assert p.get(k), (p['platform'], k)
        assert p['cover_shot'] in ids
        assert len(p['titles']) == 3
    # 审核
    assert len(AUDIT) == 13
    scores = [a['score'] for a in AUDIT]
    OUT['audit_summary'] = {
        'items': len(AUDIT),
        'pass': sum(1 for a in AUDIT if a['verdict'] == '达标'),
        'partial': sum(1 for a in AUDIT if a['verdict'] == '部分达标'),
        'fail': sum(1 for a in AUDIT if a['verdict'] == '不达标'),
        'score_100': round(sum(scores) / (len(scores) * 10) * 100),
        'p0': ['情节逻辑自洽（数字矛盾）', '代入感优先'],
        'p1': ['每集一个反转', '情绪过山车 / 爽虐交替', '结尾悬念', '平台适配与算法优化'],
    }
    return OUT['audit_summary']


if __name__ == '__main__':
    summary = check()
    json.dump(OUT, open(DST, 'w'), ensure_ascii=False, indent=2)
    print('WROTE', os.path.relpath(DST, ROOT))
    print('AUDIT', json.dumps(summary, ensure_ascii=False))
    print('SUSPENSE', len(SUSPENSE), 'CARDS', len(CARDS), 'PLATFORMS', len(PLATFORMS),
          'EYES', len(EYES['optional_add']))
