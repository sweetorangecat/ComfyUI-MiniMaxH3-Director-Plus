#!/usr/bin/env python3
"""V9.4 · 原创群侠人物设定集编译器（零 GPU，不改任何已交付成片与字卡权威配置）。

用户 2026-12-23：「你也别指定什么作品的人物了，就自己借鉴各种武侠小说里的人物
去设计一些东西出来吧」。此前 V9.3 用「跨 5 部 / 419 年 / 梦的江湖」硬圆
「郭靖杨过黄蓉和张三丰东方不败不是一个时期」，本轮按用户新指令换轨：

  * 不再指名任何作品、任何原著人物、任何原著门派与原著名句；
  * 从武侠小说的**通用人物原型族**里提炼 8 位原创角色；
  * 8 位与现有 8 张定妆图 key 一一对应 —— 画面层零改动即可平替；
  * 原创人物天然「同一江湖、同一年、同一张帖」，跨时代补丁整套退休。

产出（全部为新增文件，不覆盖既有权威档）：
  templates/fengyunjue_v9_4_original_cast.json    角色设定册（机器可读，含自检与覆盖审计）
  templates/fengyunjue_v9_4_120s_script.json      90 镜别名版剧本档（只换名与名句）
  templates/fengyunjue_v9_4_cast_titles.json      8 条原创人物字卡候选 + 名句替换表

用法： python3 tools/v9_4_build_cast.py
"""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
T = ROOT / 'templates'
SRC_SCRIPT = T / 'fengyunjue_v9_120s_script.json'
DST_CAST = T / 'fengyunjue_v9_4_original_cast.json'
DST_SCRIPT = T / 'fengyunjue_v9_4_120s_script.json'
DST_TITLES = T / 'fengyunjue_v9_4_cast_titles.json'

# ─────────────────────────────────────────────────────────────────────────────
# 1. 同源渲染口径：所有 8 张定妆图共用，根治「3D 人物 / 影视剧照 / 不同源」
#    （身体侧转、脸清晰可辨 = H3 REF2VA 锁脸的前提；no 3D / no CG = 用户点名过的硬伤）
#    （v2 12-23 用户「人物更呆了」：旧口径写死 front-facing clear full face +
#     looking at camera → 全员证件照式站桩。改为「动作进行中的一瞬 + 脸清晰可辨」，
#     仍满足 H3 REF2VA 锁脸，但身体有方向、神情有戏）
STYLE_ANCHOR = (
    'AI Chinese wuxia costume portrait, candid mid-action moment, 35mm film fine grain, '
    'high-key soft light, warm lantern bokeh behind, teal-gold and red-gold palette, '
    'face clearly lit and easy to recognise, off-centre natural framing, slight low '
    'camera angle, shallow depth of field with a softly blurred foreground, fine misted '
    'dust haze, cinematic still photograph, one single subject only; '
    'no 3D render, no CG or plastic skin, no live-action TV drama screenshot look, '
    'no stiff posed mugshot, no deadpan blank stare, no symmetrical front-on standing '
    'pose with both arms hanging straight down, no spinning or twirling pose, '
    'no extra weapons, no background figures'
)

# 12-23 用户「人物更呆了」：静止句式是病灶，lint 禁止再出现
STIFF_EN = ['looking at camera', 'front-facing', 'held perfectly still',
            'held still', 'perfectly still', 'standing straight', 'not moving']

# 正向描述里禁止出现的闯祸词（V8.x 血泪史：转圈 / 长枪 / 3D / 弯弓射雕 / 举过头顶）
FORBIDDEN_EN = ['3d render', 'plastic', 'spin', 'spinning', 'twirl', 'rotate',
                'spear', 'long pole', 'halberd', 'crossbow', 'raise a bow',
                'above his head', 'above her head', 'crowd of warriors']
FORBIDDEN_ZH = ['转圈', '旋身', '旋转', '长枪', '3D', '弯弓射雕', '举过头顶', '影视剧照']

# ─────────────────────────────────────────────────────────────────────────────
# 2. 八位原创群侠：原型族 → 原创角色 → 定妆图 key
#    borrowed_traits 只写「武侠小说里反复出现的那类人」，不写书名、不写原角色名。
CAST = [
    dict(
        key='red', slot=1, file='dongfang_v4.jpg', replaces='东方不败',
        name='苏绛衣', title='绛衣令主', palette='红金',
        archetype='艳色掌权者／以微物为杀器的阴柔魁首',
        borrowed_traits=[
            '新派武侠常见「以艳丽压场、以针线丝帛等柔物作兵器」的教主型人物',
            '「位高而不动、一抬眼便定生死」的气场写法',
            '红衣、珠钗流苏、静止中显杀意的造型语汇',
        ],
        bone='掌一教之令，却从不亲自出手；她到场，就是全场最重的一句台词',
        look='绛红宽袍配玄金暗纹，披风厚重垂落不动，鬓边珠钗与流苏一丝不晃，身体侧转、脸清晰可辨',
        props=['一枚细针', '一缕红线', '绛红披风'],
        forbidden_props=['长兵', '弓', '剑', '第二人物'],
        martial='引线穿烛',
        action='手腕一次性轻抖，红线横过烛台后即停，身体与披风全程不转',
        env_feedback='烛焰侧偏一寸而不灭，帘幕下摆同向微扬一层，尘雾沿红线走向斜掠',
        shot_role='开场设问钩子（01）、压场与红衣复现（23/53）、正邪对线另一端',
        signature_line='烛火偏一寸，人就少一个',
        portrait_prompt=(
            'a composed young woman in deep crimson-red flowing robes with dark-gold '
            'woven patterns, body angled three-quarter to the viewer, her heavy cape '
            'caught mid-swing by a draft, pearl-and-tassel hair ornaments just '
            'beginning to sway, one thin silver needle pinched between two fingers '
            'raised at shoulder height with a single red thread drawn taut toward the '
            'edge of the frame, a cool amused smile at one corner of her mouth, '
            'heavy-lidded eyes sliding sideways toward the viewer, chin slightly '
            'lifted,'
        ),
    ),
    dict(
        key='taoist', slot=4, file='zhangsanfeng_v4.jpg', replaces='张三丰',
        name='云忘机', title='白首道尊', palette='黑白',
        archetype='以柔克刚的内家祖师／白首道门宗师',
        borrowed_traits=[
            '武侠小说里「年岁最高、出手最慢、却无人敢先动」的祖师型人物',
            '内家拳以静制动、后发先至的功法想象',
            '黑白宽袍、白须、拂尘、单掌起势的道门造型语汇',
        ],
        bone='八人里最不该来的一位，来了便没人敢问「谁发的帖」',
        look='黑白两色宽袍，雪白长须与高束白发，拂尘搭在臂弯，身体侧转、脸清晰可辨',
        props=['拂尘', '宽袖'],
        forbidden_props=['剑', '弓', '长杆', '转圈起势'],
        martial='单掌托天',
        action='单掌一次性缓缓上托后定住，另一袖随之抬起再落定，不划弧、不旋身',
        env_feedback='袖落带起一线低尘斜掠，身后灯笼光晕轻轻一稳，白须与袍角随后静止',
        shot_role='19 内家起势、24 隔镜留答、74 与外家掌的招式连镜答点',
        signature_line='掌抬起来，风就慢了',
        portrait_prompt=(
            'an elderly Taoist grandmaster with white hair in a high topknot and a long '
            'snow-white beard drifting to one side, wide black-and-white layered robes '
            'with one sleeve falling outward mid-motion, a white horsetail fly-whisk '
            'swung across the crook of his arm, the other open palm pushing upward at '
            'chest height as his stance sinks into a slight forward lean, bright amused '
            'eyes and a faint knowing smile as he turns his head toward the viewer,'
        ),
    ),
    dict(
        key='black', slot=3, file='yangguo_v4.jpg', replaces='杨过',
        name='萧断雁', title='断袖孤剑', palette='玄黑',
        archetype='残缺之身／以钝重之剑胜巧的孤客',
        borrowed_traits=[
            '武侠小说反复书写的「身有残缺、被江湖放逐、偏不肯低头」的孤侠',
            '「不靠锋利靠沉劲」的重剑想象，以及十六年式漫长等待的情感底色',
            '黑衣散发、一侧空袖、沉默寡言的造型语汇',
        ],
        bone='右边袖子是空的，所以左手那柄剑从不多挥一寸',
        look='玄黑粗布劲装，长发松散披肩，右侧袖管空垂束于腰侧，左手拄一柄无锋厚背重剑，身体侧转、脸清晰可辨',
        props=['无锋厚背重剑（单手持）', '右侧空袖'],
        forbidden_props=['背后剑鞘', '双剑', '长枪', '断臂特效'],
        martial='沉剑坠石',
        action='左臂一次性下压，重剑剑身贴身落到固定斜角后停住，全程不过肩、不抡臂',
        env_feedback='石台浮尘被剑风压出一圈，衣袂与发梢同向扬起一次即落，地面细纹可见',
        shot_role='02/20 双人动线、42 低身疾行、68 情感落点、第三集决裂主力',
        signature_line='袖是空的，剑不空',
        portrait_prompt=(
            'a lean solitary swordsman with a weathered face in plain dark-black '
            'close-fitting robes, long loose hair over the shoulders lifted by a '
            'breeze, body angled three-quarter to the camera with his face turned '
            'toward the viewer and both shoulders visible from the front, a quiet '
            'defiant half-smile and steady narrowing eyes, his right arm is missing '
            'below the shoulder: the empty right sleeve is folded and tied flat at the '
            'waist with a cloth belt, the right shoulder and the whole right side of '
            'the torso fully covered by black cloth, no bare shoulder, no exposed '
            'skin, no amputation stump, no visible wound, on the viewer left side '
            'there is only the empty sleeve, no hand and no forearm on that side at '
            'all; the sword is held only in his left hand at his left side, onto the '
            'viewer right, one blunt thick-backed heavy iron sword hanging point-down '
            'and trailing a thin line of dust where its tip brushes the ground, '
            'no scabbard on the back,'
        ),
    ),
    dict(
        key='white', slot=2, file='xiaolongnv_v4.jpg', replaces='小龙女',
        name='白疏桐', title='素衣', palette='素白',
        archetype='不食人间烟火的隐世女侠／以袖法见长',
        borrowed_traits=[
            '武侠小说里「久居山中不问年岁、语少而情深」的隐世女子',
            '以广袖、身法、静气代替硬兵器的柔功想象',
            '素白广袖、冷调柔光、不施粉黛的造型语汇',
        ],
        bone='她不答话，也不必答话；袖子收了，就是答案',
        look='素白层叠广袖长衫，长发仅以一枚素簪束起，冷蓝柔光落在侧脸，身体侧转、脸清晰可辨',
        props=['广袖', '一枚素簪', '腰间小玉铃'],
        forbidden_props=['弓', '箭', '剑', '长杆'],
        martial='广袖收风',
        action='一侧广袖一次性向内收拢后定住，脚步不动、身体不旋',
        env_feedback='袖口带起一线薄尘，近处灯影随之微定，玉铃轻响一次即静',
        shot_role='05/37 气口、27 与萧断雁隔镜相对、62 过肩决裂',
        signature_line='不说话，也算答了',
        portrait_prompt=(
            'a serene young woman in layered pure-white wide-sleeved robes, long hair '
            'held by a single plain hairpin with the ends lifting gently in a breeze, a '
            'small jade bell at the waist swinging one notch, one wide sleeve sweeping '
            'inward across her chest mid-motion, her body angled three-quarter and '
            'leaning slightly forward as if she has just stopped walking, face turned '
            'toward the viewer with calm distant eyes and a faint unreadable smile, '
            'cool pale-blue soft light on her cheek,'
        ),
    ),
    dict(
        key='guojing', slot=5, file='guojing_v4.jpg', replaces='郭靖',
        name='顾长弓', title='北地弓侠', palette='赭褐',
        archetype='质朴厚重／守一城而立于战阵的北地弓手',
        borrowed_traits=[
            '武侠小说里「天资钝而心志坚、把一身本事交给身后百姓」的厚重型侠客',
            '大漠、边城、旗幡、密集甲士构成的战阵意象',
            '赭褐劲装、高束发、方阔面庞、长弓的造型语汇',
        ],
        bone='他拉弓从不为了射谁，是为了让身后的人不必抬头',
        look='赭褐粗织劲装外罩深褐短披肩、宽皮带束腰与皮护腕，高束发利落，浓眉朗目、鼻梁挺直、下颌方正，'
             '神色沉稳而有锋（英挺正气的少年侠者，不是憨厚村夫），长弓斜背肩后不遮脸、弦不上箭，身体侧转、脸清晰可辨',
        props=['一张长弓（可作压帖道具）', '皮护腕'],
        forbidden_props=['放箭动作', '弯弓射雕式造型', '长枪', '女式发饰'],
        martial='满弓定风',
        action='侧身三分之二，一次性把长弓拉满至颊边后定住，一眼顺箭杆眯起，此后全程不动、不放箭',
        env_feedback='弓弦绷紧时旗幡与甲士盔缨同向一倾，地面低尘沿同一方向掠过，弓梢纹丝不颤',
        shot_role='13 首次满弓、49/50 战阵爆点、34 弓弦压帖、26 收弓回望',
        signature_line='一弓所守，是身后万家',
        portrait_prompt=(
            'a young wuxia hero with thick dark brows, clear bright eyes, a straight '
            'nose and a firm square jaw, caught mid-stride and turned three-quarter '
            'toward the viewer, wearing a well-cut ochre-brown coarse-woven martial '
            'coat with a dark brown short shoulder cape, wide leather belt and leather '
            'wrist guards, hair in a neat high topknot with a few loose strands '
            'lifting in the wind, one hand gripping the leather strap at his chest '
            'where an unstrung long bow is slung behind his shoulder with the '
            'bowstring clearly slack, no arrow nocked, his short cape lifting in the '
            'wind, brows slightly knit above a warm confident half-smile, chin lifted, '
            'hero half-body shot from a slight low angle,'
        ),
    ),
    dict(
        key='huangrong', slot=6, file='huangrong_v4.jpg', replaces='黄蓉',
        name='叶灵绡', title='双鬟', palette='浅绿白',
        archetype='玲珑心窍／以智取胜任的世家少女',
        borrowed_traits=[
            '武侠小说中「出身不凡、机变百出、先看清局势再出手」的少女型人物',
            '以机巧、暗器、话术代替蛮力的智斗写法',
            '双辫、浅绿白衫、腰间玉佩、灵动侧眸的造型语汇（明确不是女童）',
        ],
        bone='别人看帖上写了什么，她先看帖角被谁折过',
        look='浅绿与月白层叠衫裙，两条编辫垂于肩前，腰间一枚小玉佩，明净少女面容而非童颜，身体侧转、脸清晰可辨',
        props=['腰间玉佩', '拾起的一张英雄帖'],
        forbidden_props=['弓', '箭', '长兵', '女童双丫髻'],
        martial='拾帖辨风',
        action='一次性俯身拾帖、抬眼回眸一次，两条辫梢随势摆一下即停，不转身不旋身',
        env_feedback='同一阵风把身后市集灯笼与辫梢同向掀起一层，帖角被风翻起一角后落定',
        shot_role='17 双辫回眸、37 拾帖、55 送别虐点、26 与顾长弓对线',
        signature_line='先看帖角，再看人心',
        portrait_prompt=(
            'a bright-eyed young woman, clearly a young adult not a child, with two '
            'braided plaits over the shoulders in pale green and moon-white layered '
            'robes, caught mid-step turning half around, one folded paper invitation '
            'pinched between two fingers and raised near her cheek with its corner '
            'fluttering, plaits and sleeve swinging partway, a mischievous lopsided '
            'grin and one eyebrow arched, eyes darting sideways toward the viewer as if '
            'she has just noticed something, a small jade pendant swinging at her waist,'
        ),
    ),
    dict(
        key='linghuchong', slot=8, file='linghuchong_v4.jpg', replaces='令狐冲',
        name='谢行舟', title='青衫酒客', palette='青绿',
        archetype='不拘礼法／嗜酒而剑不循常法的浪子剑客',
        borrowed_traits=[
            '武侠小说里「被门规逐出、偏偏最看得清正邪」的洒脱浪子',
            '「不按套路出招」的短剑快腕想象，以及酒葫芦、随口而笑的松弛感',
            '青绿长衫、松系发带、开领、短剑护格可辨的造型语汇',
        ],
        bone='八人里唯一一个带着酒来的，也是唯一一个敢先笑的',
        look='青绿长衫开领，发带松系，腰悬小酒葫芦，右手一柄短单手剑贴胸、护格与缠柄清晰可辨，身体侧转、脸清晰可辨',
        props=['短单手剑（护格可辨）', '腰间小酒葫芦'],
        forbidden_props=['长剑', '长枪', '背后剑鞘', '第二根长杆'],
        martial='贴胸寸抖',
        action='短剑贴胸，从左上到右下一次性紧凑斜抖后停住，剑尖不过肩、左手始终空着、身体朝向逐帧不变',
        env_feedback='剑风把近处一线尘雾斜切开，酒葫芦穗子轻摆一次即止，袖口定在同一角度',
        shot_role='21 短剑 C 版口径、39 短剑钉帖、61 集首对线、63 招式连镜',
        signature_line='酒不问路，剑不问名',
        portrait_prompt=(
            'a lean carefree young man in slate blue-green robes with an open collar '
            'and loosely tied hair ribbon, body angled three-quarter mid-motion, head '
            'tilted with a cocky lopsided grin and one eyebrow raised, a small wine '
            'gourd swinging at the waist, one short single-handed jian sword held '
            'close to the chest with a clearly visible crossguard and wrapped hilt in '
            'his right fist, blade tip stopping just above his own shoulder, his left '
            'hand empty and swung back behind him, no scabbard on the back,'
        ),
    ),
    dict(
        key='qiaofeng', slot=7, file='qiaofeng_v4.jpg', replaces='乔峰',
        name='雷破山', title='裂掌', palette='苍褐',
        archetype='草莽出身／外家刚猛、义气千云的帮主型豪雄',
        borrowed_traits=[
            '武侠小说里「一出场就压得住满堂、以一身外家硬功立信」的豪雄',
            '拍案、酒碗、豪饮与「话说到头便动手」的爽感写法',
            '厚重深色袍、毛领、阔肩、风霜面孔的北地造型语汇',
        ],
        bone='他讲道理只讲一句，第二句在案上',
        look='深色厚重宽袍配厚毛领，阔肩，松束发，风霜面孔与浓眉，面前低木案上一只酒碗，身体侧转、脸清晰可辨',
        props=['一只酒碗', '低木案', '空掌'],
        forbidden_props=['琴', '弓', '长兵', '抡臂'],
        martial='一掌按案',
        action='单掌一次性落在低木案上，落定后手掌平放不动，不抡臂、不旋身',
        env_feedback='酒碗跳起半寸、一圈尘从案板浮起再落定，案上帖纸未动',
        shot_role='28 拍案、34 接帖伏笔、74 与云忘机招式连镜作答',
        signature_line='一掌落案，话就到头了',
        portrait_prompt=(
            'a broad-shouldered weathered man in heavy dark robes with a thick fur '
            'collar, loosely bound hair with strands falling across his brow, heavy '
            'brows drawn in and a broad crooked grin breaking through, head turned '
            'slightly toward the viewer, leaning forward over a low wooden desk as one '
            'empty palm presses down hard on its top, a single wine bowl beside it '
            'rocking, a thin ring of dust lifting from the wood,'
        ),
    ),
]

ALIAS = {c['replaces']: c['name'] for c in CAST}
KEY_ORDER = [c['key'] for c in CAST]

# 具名作品名句 → 原创句（13 / 50 镜字卡，归属顾长弓）
QUOTE_REPLACEMENT = {'侠之大者，为国为民': '一弓所守，是身后万家'}
ORIGINAL_QUOTE = '一弓所守，是身后万家'

# V9.1 权威定案：结尾为「第九个人，是你 / 这张帖，是你发的」，
# 「第八个人，是你」已列入 number_rule.forbidden；V9 旧剧本档未同步，别名版顺手对齐。
ENDING_FIX = {'第八个人': '第九个人'}
CANONICAL_CLOSING = '第九个人，是你'
FORBIDDEN_CLOSING = '第八个人，是你'

# ─────────────────────────────────────────────────────────────────────────────
# 3. 世界设定改写：原创人物 = 同一江湖，V9.3 的 419 年跨时代补丁整套退休
WORLD = {
    'verdict': '不再借用任何具体作品的人物与朝代；8 位原创群侠本就同代同框，'
               'V9.3「跨 5 部 / 419 年 / 梦无古今」的世界设定册整体退休存档',
    'premise': '同一个江湖、同一年、同一张英雄帖：八位互不统属的侠客，被一张没写落款的帖召到同一场约',
    'rules': [
        dict(id='R1', name='帖不问出处',
             text='英雄帖不写年号、不写门派、不写师承；八位只认帖，不认彼此的来路',
             anchor='31 英雄帖拍案 / 58 八帖同色 / 60「发帖的人，不在八人之中」'),
        dict(id='R2', name='同此一江湖',
             text='八人同代同地同年，无须「梦的江湖」或跨时代召集令来解释同框',
             anchor='29 路口八条动线合流 / 60 八帖叠成一帖'),
        dict(id='R3', name='第九人是观众',
             text='发帖的人不在八人之中，做梦/看帖的人是第九人，也是因果起点',
             anchor='90「第九个人，是你 / 这张帖，是你发的」'),
    ],
    'retired': [
        'V9.3 年代表（8 位 / 5 部作品 / 419 年）',
        'V9.3 R2「梦无古今」与「跨作品群侠同框的类型片」定位',
        'V9.3 forbidden_in_script 的「同一朝代/同一时期」禁用句（V9.4 反而允许）',
    ],
    'forbidden_in_script': ['北宋', '南宋', '元末', '明中期', '朝代', '跨时代',
                            '不同时期', '原著', '书名号作品名', '侠之大者'],
    'cost': '零 GPU；剧本层别名替换 + 字卡层 8 条原创句；8 张定妆图 key 与 90 镜 cast_pictures 逐字不动',
}

# 8 条原创人物字卡：只给候选落位，不覆盖 V9.2 EP1 权威配置
TITLE_CARDS = [
    dict(text=c['signature_line'], role='人物句', cast=c['name'], key=c['key'],
         suggested_shot={'苏绛衣': '01', '云忘机': '19', '萧断雁': '02',
                         '白疏桐': '05', '顾长弓': '13', '叶灵绡': '17',
                         '谢行舟': '21', '雷破山': '28'}[c['name']],
         note='候选字卡，装配 120s 时择机并入；不改动 V9.2 第 1 集字卡配置')
    for c in CAST
]


def apply_alias(obj):
    """递归替换文本里的旧名与具名名句；非文本字段一律原样返回。"""
    if isinstance(obj, str):
        s = obj
        for old, new in ALIAS.items():
            s = s.replace(old, new)
        for old, new in QUOTE_REPLACEMENT.items():
            s = s.replace(old, new)
        for old, new in ENDING_FIX.items():
            s = s.replace(old, new)
        return s
    if isinstance(obj, list):
        return [apply_alias(x) for x in obj]
    if isinstance(obj, dict):
        return {k: apply_alias(v) for k, v in obj.items()}
    return obj


def lint_cast():
    """设定册自检：8 人覆盖、key/槽位/旧名唯一、必填字段、闯祸词、提示词同源。"""
    errs = []
    if len(CAST) != 8:
        errs.append(f'角色数 {len(CAST)} != 8')
    for field in ('key', 'slot', 'file', 'replaces', 'name'):
        vals = [c[field] for c in CAST]
        if len(set(vals)) != 8:
            errs.append(f'{field} 不唯一: {vals}')
    if set(KEY_ORDER) != {'red', 'white', 'black', 'taoist',
                          'guojing', 'huangrong', 'qiaofeng', 'linghuchong'}:
        errs.append('key 集合与 V8.4 八张定妆图不一致')
    for c in CAST:
        for f in ('archetype', 'borrowed_traits', 'bone', 'look', 'props',
                  'forbidden_props', 'martial', 'action', 'env_feedback',
                  'shot_role', 'signature_line', 'portrait_prompt', 'palette'):
            if not c.get(f):
                errs.append(f"{c['name']} 缺字段 {f}")
        blob = (c['portrait_prompt'] + ' ' + c['action'] + ' ' +
                c['env_feedback'] + ' ' + c['martial']).lower()
        for w in FORBIDDEN_EN:
            if w in blob:
                errs.append(f"{c['name']} 正向描述含闯祸词 EN:{w}")
        # 12-23 用户「人物更呆了」：静止/证照式句式一律拒收
        for w in STIFF_EN:
            if w in c['portrait_prompt'].lower():
                errs.append(f"{c['name']} 定妆提示词含僵硬句式: {w}")
        zh = ' '.join([c['action'], c['env_feedback'], c['look'], c['martial'],
                       ' '.join(c['borrowed_traits'])])
        # 「不旋身 / 禁转圈」是约束语而非闯祸词，先剥掉否定式再扫
        for neg in ('不', '禁', '无', '勿', '避免', '禁止'):
            for w in FORBIDDEN_ZH:
                zh = zh.replace(neg + w, '')
        for w in FORBIDDEN_ZH:
            if w in zh:
                errs.append(f"{c['name']} 正向描述含闯祸词 ZH:{w}")
        # 兵刃与功法一致性
        if c['key'] == 'guojing' and '长弓' not in ' '.join(c['props']):
            errs.append('顾长弓 缺长弓')
        if c['key'] in ('white', 'huangrong') and any(
                x in ' '.join(c['props']) for x in ('弓', '箭', '剑')):
            errs.append(f"{c['name']} 不该持弓/箭/剑")
        if c['key'] == 'linghuchong' and '短单手剑' not in ' '.join(c['props']):
            errs.append('谢行舟 缺短单手剑')
        # 12-23 用户点名「断臂还漏出来有点过分了」：Qwen 把 empty sleeve
        # 理解成截肢裸肩，必须把「衣料完全覆盖、不露皮肉/残端」写进正向提示词
        # （cfg=1.0 时 negative_prompt 基本不生效，不能只靠负面侧）。
        if c['key'] == 'black':
            for phrase in ('fully covered by black cloth', 'no bare shoulder',
                           'no exposed skin', 'no amputation stump'):
                if phrase not in c['portrait_prompt']:
                    errs.append(f"萧断雁 正向提示词缺防裸露约束: {phrase}")
            # 12-23 用户「确定好杨过被砍的手臂」：原著杨过被郭芙砍断右臂，
            # 画面必须交代「画面左＝空袖无手、剑只在左手＝画面右」，
            # 否则手和空袖落在同一侧，会被读成右手握剑。
            for phrase in ('on the viewer left side there is only the empty sleeve',
                           'held only in his left hand'):
                if phrase not in c['portrait_prompt']:
                    errs.append(f"萧断雁 正向提示词缺左右手交代: {phrase}")
    for w in STIFF_EN:
        if w in STYLE_ANCHOR.lower():
            errs.append(f'STYLE_ANCHOR 含僵硬句式: {w}')
    return errs


def lint_script(src, dst):
    """别名版剧本档自检：只换名，画面层与结构字段逐字不动。"""
    errs = []
    a, b = src['shots'], dst['shots']
    if len(a) != 90 or len(b) != 90:
        errs.append(f'镜数 {len(a)}/{len(b)} != 90')
    for x, y in zip(a, b):
        for f in ('id', 'dur', 't_in', 't_out', 'episode', 'act', 'peak',
                  'reuse', 'cast_pictures', 'emotion', 'kind'):
            if x.get(f) != y.get(f):
                errs.append(f"镜 {x['id']} 结构字段 {f} 被改动")
    # 只扫 90 镜正文；顶层 v94_alias 是映射表，key 本身就是旧名，不算残留
    raw = json.dumps(dst['shots'], ensure_ascii=False)
    for old in ALIAS:
        if old in raw:
            errs.append(f'别名版仍残留旧名 {old}')
    for new in ALIAS.values():
        if new not in raw:
            errs.append(f'别名版缺新名 {new}')
    for q in QUOTE_REPLACEMENT:
        if q in raw:
            errs.append(f'别名版仍残留具名作品名句 {q}')
    if ORIGINAL_QUOTE not in raw:
        errs.append('别名版缺原创替代句')
    if FORBIDDEN_CLOSING in raw:
        errs.append('别名版仍残留 V9.1 禁用结尾句')
    if CANONICAL_CLOSING not in raw:
        errs.append('别名版缺 V9.1 权威结尾句')
    if abs(sum(x['dur'] for x in b) - 120.0) > 1e-6:
        errs.append('总时长 != 120.0s')
    if sum(1 for x in b if x['peak']) != sum(1 for x in a if x['peak']):
        errs.append('爆点数变化')
    if sum(1 for x in b if x['reuse']) != sum(1 for x in a if x['reuse']):
        errs.append('复用镜数变化')
    return errs


def coverage_audit():
    """扫描全量模板，给出「若全量改名」的影响面；本轮不实际应用。"""
    rows = []
    for f in sorted(T.glob('fengyunjue_*.json')):
        if '_v9_4_' in f.name:      # 排除本轮自产档，避免自指膨胀
            continue
        txt = f.read_text(encoding='utf-8')
        hits = {k: txt.count(k) for k in ALIAS if k in txt}
        if hits:
            rows.append(dict(file=f.name, hits=hits,
                             total=sum(hits.values()),
                             quote_hits={q: txt.count(q) for q in QUOTE_REPLACEMENT if q in txt}))
    return rows


def main():
    errs = lint_cast()
    src = json.loads(SRC_SCRIPT.read_text(encoding='utf-8'))
    dst = apply_alias(src)
    dst['title'] = dst['title'] + '（V9.4 原创群侠别名版）'
    dst['v94_alias'] = ALIAS
    dst['v94_note'] = ('只替换人物名/称谓与原著名句；镜号、时长、峰值、复用、'
                       'cast_pictures、ai_video_hint 的画面口径均沿用 V9 原档')
    dst.pop('source_template', None)
    dst['source_template'] = 'templates/fengyunjue_v9_120s_script.json'
    errs += lint_script(src, dst)

    rows = coverage_audit()
    cast_doc = {
        'title': '风云决·群侠 V9.4 原创群侠人物设定册与原型借鉴档',
        'trigger': '用户 2026-12-23：你也别指定什么作品的人物了，就自己借鉴各种武侠小说里的人物去设计一些东西出来吧',
        'principle': [
            '不出现任何具体作品名、原著人物名、原著门派名、原著名句',
            '只从武侠小说反复出现的通用人物原型族里提炼特质，再组合成原创角色',
            '8 位与 V8.4 起沿用的 8 张定妆图 key 一一对应，画面层零改动可平替',
            '每位配：造型色块 / 兵刃 / 一次性功法 + 环境物理反馈 / 镜头功能 / 原创人物句 / 同源定妆图提示词',
        ],
        'world_rule': WORLD,
        'style_anchor': STYLE_ANCHOR,
        'portrait_prompts': [dict(key=c['key'], name=c['name'], file=c['file'],
                                 prompt=c['portrait_prompt'] + ' ' + STYLE_ANCHOR)
                             for c in CAST],
        'cast': CAST,
        'alias_map': ALIAS,
        'quote_replacement': QUOTE_REPLACEMENT,
        'ending_fix': {'from': FORBIDDEN_CLOSING, 'to': CANONICAL_CLOSING,
                       'authority': 'templates/fengyunjue_v9_1_release.json / number_rule.canonical.closing_line'},
        'original_quotes': [c['signature_line'] for c in CAST],
        'timeline': [dict(slot=c['slot'], key=c['key'], name=c['name'],
                          title=c['title'], palette=c['palette'],
                          archetype=c['archetype']) for c in CAST],
        'portrait_assets': {
            'dir': 'docs/assets/V9.4原创群侠定妆/',
            'format': '1344x768 JPG，文件名按 REF2VA key，可直接替换服务器 input/ 同名图',
            'delivered': [
                dict(key='guojing', name='顾长弓', file='guojing_v4.jpg', replaces='郭靖', priority='P0'),
                dict(key='black', name='萧断雁', file='yangguo_v4.jpg', replaces='杨过', priority='P0'),
                dict(key='huangrong', name='叶灵绡', file='huangrong_v4.jpg', replaces='黄蓉', priority='P0'),
                dict(key='red', name='苏绛衣', file='dongfang_v4.jpg', replaces='东方不败', priority='P1'),
                dict(key='taoist', name='云忘机', file='zhangsanfeng_v4.jpg', replaces='张三丰', priority='P1'),
                dict(key='white', name='白疏桐', file='xiaolongnv_v4.jpg', replaces='小龙女', priority='P1'),
                dict(key='linghuchong', name='谢行舟', file='linghuchong_v4.jpg', replaces='令狐冲', priority='P1'),
                dict(key='qiaofeng', name='雷破山', file='qiaofeng_v4.jpg', replaces='乔峰', priority='P1'),
            ],
            'review': 'docs/assets/风云决-V9.4-八张定妆图同源复核.json',
            'status': '8 张全部同源重制完成（3 P0 + 5 P1），12-24 换轨为 Qwen-Image 2.1 C 清透冷冽口径'
                      '（冷调晨雾 + 虚化石拱门，八张共用背景），已覆盖部署到 /root/ComfyUI/input/；'
                      '12-24 15:22 萧断雁单条返修为短空袖贴肩收口 + 东亚骨相 + 中式交领袍，'
                      '15:58 再补全手五指握剑，其余七张未动',
            'style': {'anchor': 'templates/fengyunjue_v9_4_style_c_anchors.json',
                      'prompts': 'templates/fengyunjue_v9_4_style_c_prompts.json',
                      'black_short_sleeve_variants': 'templates/fengyunjue_v9_4_black_short_sleeve_prompts.json',
                      'subject_definitions': 'templates/fengyunjue_v9_4_subject_definitions.json（REF2VA 镜头层身份句，black 四镜已同步）',
                      'probe': 'docs/assets/风云决-V9.4-风格试片三联对比.jpg',
                      'supersedes': 'REAL_V3_ANCHOR（1990s 港片 35mm 灰褐低饱和 --real 口径）'},
            'deployed': {'at': '2026-12-24 11:26', 'backup': '/root/v94_input_backup_20261224_2/',
                         'earlier_backup': '/root/v94_input_backup_20261224/',
                         'batch': 'V94QW34，编号 298–305，八条一次通过无返修',
                         'contact_sheet': 'docs/assets/风云决-V9.4-八张同源参考图接触表.jpg',
                         'verification': '8 张 md5 与本地一致、与 _2 备份逐张 CHANGED、远端均 1344x768',
                         'incremental': {
                             'at': '2026-12-24 15:22', 'file': 'yangguo_v4.jpg',
                             'trigger': '用户「杨过断断臂太长了吧」「怎么特么变外国人了」',
                             'backup': '/root/v94_input_backup_20261224_3/',
                             'batch': 'V94QW36/black__ss7（编号 311–313 之一，seed_shift=487）',
                             'change': '萧断雁短空袖贴肩收口 + 东亚骨相 + 中式交领袍；'
                                       'FACE_PHRASES lint 已加入 tools/v9_4_qwen21.py',
                             'verification': '本地/远端 md5 一致、与 _3 备份 CHANGED、接触表重出；其余七张未动'},
                         'grip_incremental': {
                             'at': '2026-12-24 15:58', 'file': 'yangguo_v4.jpg',
                             'trigger': '用户「用两个指头握剑啊？」',
                             'backup': '/root/v94_input_backup_20261224_4/',
                             'batch': 'V94QW37/black__gg2（编号 314–316 之一，seed_shift=631）',
                             'change': '萧断雁补全手五指握剑；GRIP_PHRASES lint 已加入 tools/v9_4_qwen21.py',
                             'verification': '本地/远端 md5 一致 25a32bc4167c88cbc08eacf4c0eda59d、'
                                             '与 _4 备份 CHANGED、接触表重出；其余七张未动'},
                         'lockface_probe': {
                             'at': '2026-12-24 20:09', 'shots': ['70', '73', '79'],
                             'guard': 'submit.sh 的 v83 老图覆盖行已换成 tools/v9_4_input_guard.py --check',
                             'contact_sheet': 'docs/assets/风云决-V9.4-C口径锁脸探针新旧对照.jpg',
                             'finding': 'C 口径 reference + 身份定义同步后锁脸明显改善；'
                                        '73 镜短空袖清楚可辨、79 镜全手五指握剑成立'}},
            'not_deployed': '12-24 20:09 已首次真实重跑 3 镜 REF2VA 并出新旧对照接触表；'
                            '余下 60/63 镜未重跑、成片未重新装配，'
                            '重跑前须按 --keys 逐批同步身份定义并过 input 守卫',
        },
        'coverage_audit': {
            'scope': 'templates/fengyunjue_*.json 历史档旧名出现次数（排除本轮 V9.4 自产档；只报告，不实际应用）',
            'files_with_old_names': len(rows),
            'total_old_name_hits': sum(r['total'] for r in rows),
            'rows': rows,
            'applied_this_round': ['templates/fengyunjue_v9_4_120s_script.json'],
            'not_applied': 'V9.2 EP1 字卡配置、V9.1 发行总表、V9.3 世界设定册、'
                           '第 2/3 集可生成档等一律保持原样（历史档不动）',
        },
        'self_check': {'errors': errs, 'passed': not errs,
                       'cast_count': len(CAST), 'alias_count': len(ALIAS),
                       'shots': len(dst['shots']),
                       'duration': sum(x['dur'] for x in dst['shots'])},
        'deliverables': [
            'templates/fengyunjue_v9_4_original_cast.json',
            'templates/fengyunjue_v9_4_120s_script.json',
            'templates/fengyunjue_v9_4_cast_titles.json',
            'docs/assets/V9.4原创群侠定妆/*.jpg（8 张同源定妆图）',
            'docs/assets/风云决-V9.4-input锁脸清单.json（C 定案八张 md5，提交前守卫）',
            'docs/assets/风云决-V9.4-C口径锁脸探针新旧对照.jpg（70/73/79 三镜新旧逐帧对照）',
            'templates/fengyunjue_v9_4_subject_definitions.json（REF2VA 镜头层身份句）',
            'tools/v9_4_input_guard.py、tools/v9_4_shot_sync.py（守卫与身份同步器）',
            'docs/assets/风云决-V9.4-八张定妆图同源复核.json',
            'docs/风云决-V9.4-原创群侠人物设定与原型借鉴.md',
        ],
    }
    titles_doc = {
        'title': '风云决·群侠 V9.4 原创人物字卡候选（不覆盖任何权威字卡配置）',
        'source_policy': 'V9.2 第 1 集字卡配置逐字不动；本档仅供 120s 装配时择机并入',
        'quote_replacement': QUOTE_REPLACEMENT,
        'cards': TITLE_CARDS,
        'nameplate_alias': ALIAS,
    }
    if errs:
        for e in errs:
            print('FAIL', e)
        raise SystemExit(1)
    DST_CAST.write_text(json.dumps(cast_doc, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    DST_SCRIPT.write_text(json.dumps(dst, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    DST_TITLES.write_text(json.dumps(titles_doc, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print('PASS 设定册自检：', len(CAST), '位原创角色 /', len(ALIAS), '条别名 /',
          len(dst['shots']), '镜 /', sum(x['dur'] for x in dst['shots']), 's')
    print('PASS 别名版结构：id/dur/peak/reuse/cast_pictures 与原档逐镜一致')
    print('覆盖审计：', len(rows), '个模板含旧名，共',
          sum(r['total'] for r in rows), '处；本轮只应用到 V9.4 新档')
    print('产出：', DST_CAST.name, DST_SCRIPT.name, DST_TITLES.name)


if __name__ == '__main__':
    main()
