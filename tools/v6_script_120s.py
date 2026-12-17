#!/usr/bin/env python3
"""《风云决·群侠》2 分钟版（V6）完整视频脚本：90 镜结构化单一数据源。

依据（承接整段对话的「结果」）：
- 原片实测：tools/detect_shots.py 从 231 帧(0.2s) 得 29 切点 / 30 镜 / 39s / 平均 1.30s / 最短 0.6s
- 量化诊断：docs/风云决-原片vs成片逐镜对比诊断.md（原片 105.6 亮度 / 0.26 暗部 / 0.09 高光 /
  75 饱和 / 13.25 边缘密度；V3/V4 暗、闷、空、过饱和）
- V5 改造清单：删共用光照宪法、三层构图、景别跳幅、动作进行中、按镜分冷暖、明确高光源
- 8 位金庸影视造型锚点定妆图（docs/assets/风云决-群侠定妆/*_v4.jpg）复用为 FL2VA 首帧

按「AI 视频脚本创作专家」规范产出：视频概述 → 分镜表 → 中英对照画面提示词 →
配音/字幕/情绪标注 → 自检交付；提示词按
主体 → 动作 → 场景载体 → 光线与色彩 → 镜头与运镜 → 风格 → 画质 → 负面词 编译。

曲式：任贤齐《风云决》(2009) 三遍循环，切点节拍沿用原片实测 30 个 dur（3×39.0=117.0s），
末镜留白扩到 3.2s 收 120.0s。
"""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / 'templates' / 'fengyunjue_v6_120s_shots.json'
OUT_DOC = ROOT / 'docs' / '风云决-群侠-2分钟完整视频脚本.md'

SONG = '任贤齐《风云决》(2009)'
ASPECT = '2.1:1 宽银幕 / 1536×720 / 24fps'
TOTAL = 120.0

STYLE = ('A cinematic live-action frame from a 1990s Hong Kong Jin Yong wuxia '
         'television/film adaptation; shot on 35mm film with subtle grain and gentle '
         'halation on highlights; photorealistic period costume with real fabric weight '
         'and visible embroidery; muted naturalistic film color grading; '
         'widescreen 2.1:1 framing')
NEG = ('deformed hands, extra limbs, flicker, morphing face, plastic AI skin, game CG, '
       'anime, ink-wash painting, text, watermark, logo, oversaturated teal-orange '
       'grading, flat even lighting, empty blurred background, static posed portrait')
QUALITY = 'high detail skin and fabric, natural film contrast'

ROLES = {
    'dongfang':    ('东方不败', '红衣金绣、雌雄莫辨、傲气', 'dongfang_v4.jpg'),
    'huangrong':   ('黄蓉', '双丫髻、浅绿白衫、俏皮', 'huangrong_v4.jpg'),
    'xiaolongnv':  ('小龙女', '白衣玉簪、清冷疏离', 'xiaolongnv_v4.jpg'),
    'zhangsanfeng':('张三丰', '道髻木簪、白须灰蓝道袍', 'zhangsanfeng_v4.jpg'),
    'yangguo':     ('杨过', '长发半束、灰袍空袖、忧郁', 'yangguo_v4.jpg'),
    'linghuchong': ('令狐冲', '青衫酒葫芦、洒脱不羁', 'linghuchong_v4.jpg'),
    'qiaofeng':    ('乔峰', '毛领深袍、粗犷豪迈', 'qiaofeng_v4.jpg'),
    'guojing':     ('郭靖', '褐蓝粗袍、敦厚木讷', 'guojing_v4.jpg'),
    'none':        ('群像/空镜', '不锁脸，T2VA 自由生成', None),
}

# 原片实测节拍（30 镜），三遍循环构成 90 镜；末镜留白 3.2s
BASE_DURS = [3.7, 1.2, 1.0, 0.8, 1.4, 2.0, 0.8, 1.0, 1.0, 1.0,
             1.4, 0.8, 1.4, 1.2, 0.8, 0.8, 2.0, 2.2, 1.4, 1.2,
             1.5, 0.8, 0.7, 1.5, 0.6, 1.0, 1.8, 1.8, 2.0, 0.2]
DURS = BASE_DURS * 3
DURS[-1] = 3.2
assert round(sum(DURS), 1) == TOTAL

# 原片歌词乐句（30 句），三遍循环；对应曲式三遍
BASE_LYRICS = [
 '风往哪里吹','吹到海角天涯之巅','云往哪里飞','飞过千山万水之边','茫茫人海中','何处是停歇',
 '究竟为了谁','为谁在留恋','为谁在留恋','寻寻觅觅','人间','刀光','剑影','人心','看似终点',
 '又回到起点','在你怀里','我沉睡到永远','命运的手','推我向前','我随你而摇','随你而飞',
 '爱恨纠结','难分难解','又何苦再缠绵','等待了你','誓言了我','既然要追寻','又何必后悔','天上一天 地下万年']
LYRICS = BASE_LYRICS * 3

# 12 场 / 四幕：id, 名称, 幕, 曲式, 情绪, 场景族, 镜数
SCENES = [
 ('S01','繁华街市·开局钩子','第一幕 开局','第 1 遍 前奏+主歌起','繁华、惊艳','江南夜市 / 雪林 / 金殿 / 云海',8),
 ('S02','雪林金殿·群侠亮相','第一幕 开局','第 1 遍 主歌','轻快→凝视','窗棂 / 案头 / 雪原 / 夜宴',8),
 ('S03','红袖擦镜·情绪沉底','第二幕 文戏','第 1 遍 预副歌→副歌','沉底→亮起','花树 / 雪夜 / 校场 / 夜街',7),
 ('S04','破晓金光·副歌爆发','第二幕 文戏','第 1 遍 副歌','爆发','竹林 / 道观 / 长街 / 城楼',7),
 ('S05','夜宴酒肆·文戏铺陈','第二幕 文戏','第 2 遍 前奏+主歌起','热闹、暖','夜宴长桌 / 酒肆',8),
 ('S06','雪夜追寻·错过与凝望','第二幕 文戏','第 2 遍 主歌','冷、悬','雪山长阶 / 雪林 / 隘口',8),
 ('S07','道观竹林·名句字卡','第三幕 武戏','第 2 遍 预副歌','静、蓄力','道观 / 石壁 / 竹林',7),
 ('S08','校场城楼·武戏起势','第三幕 武戏','第 2 遍 副歌','起势、集结','校场 / 城楼 / 花火夜',7),
 ('S09','破晓再起·命运的手','第三幕 武戏','第 3 遍 前奏+主歌起','最亮、开阔','云海 / 破晓林 / 金殿',8),
 ('S10','掌风醉剑·动作碎片','第三幕 武戏','第 3 遍 主歌','快切、碎片','花树 / 刀锋 / 雪原 / 夜宴',8),
 ('S11','城楼集结·群像高点','第四幕 收束','第 3 遍 副歌','高点、并肩','竹林 / 雪夜 / 校场 / 夜街',7),
 ('S12','灯火阑珊·收束留白','第四幕 收束','第 3 遍 副歌+尾奏','余味、点题','城楼 / 道观 / 长街 / 灯火',7),
]
assert sum(s[6] for s in SCENES) == 90

# 名句字卡 / 台词采样：镜号 -> 文本（覆盖该镜歌词字幕）
CARDS = {
 1:'（开场台词采样）你们怎么可以对张真人这么无礼？',
 21:'（名句字卡）侠之大者，为国为民',
 41:'（名句字卡）他强由他强，清风拂山冈',
 49:'（名句字卡）飞雪连天射白鹿，笑书神侠倚碧鸳',
 62:'（名句字卡）问世间情为何物，直教人生死相许',
 77:'（名句字卡）虽千万人吾往矣',
 84:'（名句字卡）教单于折箭，五湖四海，共饮此杯',
 90:'（片尾落款）世人皆有武侠梦',
}

# 每镜：scene, role, kind, palette, scene_cn, action_cn, camera_cn, light_cn, en_core, extra_neg
def S(scene, role, kind, pal, sc, ac, cam, li, en, extra=''):
    return dict(scene=scene, role=role, kind=kind, palette=pal, scene_cn=sc,
                action_cn=ac, camera_cn=cam, light_cn=li, en_core=en, extra=extra)

SHOTS = [
# ── S01 繁华街市·开局钩子（01-08）──────────────────────────────────────
S('S01','dongfang','大全景','gold','夜·江南繁华街市·灯笼如昼、人声鼎沸',
  '东方不败红衣金绣立于牌楼台阶，背对满街人潮缓缓回身一眼扫过镜头；挑担商贩、执扇看客、执灯侍女、茶楼栏杆围观者尽数入画',
  '大全景起缓慢推近至中近景；前景灯笼串与商贩遮挡，中景主角，背景三层屋檐纵深；低机位略仰',
  '成排灯笼与烛火作主光，强暖金逆光勾红衣金边，暗部只压在屋檐下，留出明确高光',
  'The crimson-and-gold robed androgynous master turns back on carved paifang steps to look into camera, gold embroidery and loose hair lifting; a bustling night market packed with lantern stalls, tea-house balconies, vendors with carrying poles, fan-holding onlookers and lantern-bearing maids, three tiled rooflines receding; rows of amber lanterns and candlelight as key, strong golden rim light on the robe, dark only under the eaves, a genuinely bright highlight; wide establishing shot slowly pushing to medium close, foreground lantern strings and a passing vendor occluding frame, low upward angle',
  'no crowd-free void'),
S('S01','huangrong','中景','clash','雪后松林·清晨·一束低斜日',
  '黄蓉双丫髻浅绿白衫披猩红斗篷在雪枝间腾跃转身，回眸一笑，斗篷与发辫甩出弧线，定格在腾跃顶点',
  '中景低机位横向跟移一小段；前景雪枝划过，中景人物，背景松林纵深',
  '冷蓝雪光为底，一道低斜暖阳作逆光穿透雪雾，冷暖相撞但降饱和',
  'The twin-bun young heroine in pale green-white robes and a crimson cape leaps and twists between snow-laden pine branches, caught at the apex, smiling back over one shoulder, cape and braid sweeping an arc; snowy pine grove at dawn with drifting mist and branch depth; cold blue snow-light as ambient, one low warm sunbeam as backlight through the mist; medium low-angle shot with a short lateral track, foreground snow branch crossing frame',
  'no static standing pose'),
S('S01','none','中景','cold','雪山隘口·风雪·天地苍茫',
  '杨过灰袍空袖与小龙女白衣在飘雪中擦身交错，衣袖相拂，二人皆不停步、不回头',
  '中景近乎静止，仅一次极轻横移；前景飞雪，背景远山与一线天光',
  '冷白天光，雪地反光提亮中间调，无暖色，暗部只留在衣褶',
  'Yang Guo in charcoal grey with an empty right sleeve and Xiao Long Nu in pure white cross past each other in falling snow, sleeves brushing, neither stopping, both faces averted; windswept mountain pass under heavy snow with distant ridgelines and a thin band of sky; cold neutral daylight with snow-ground bounce lifting midtones, no warm fill, shadows only inside robe folds; static medium shot with one imperceptible lateral drift, foreground snowflakes, deep background',
  'no embrace, no eye contact'),
S('S01','none','中景','cold','雪林深处·枝影交错',
  '乔峰毛领深袍自雪枝间纵身跃起，斗篷炸开，抓在上升顶点，一拳后收',
  '中景低角度仰拍静止；前景断枝，背景雪雾与树冠',
  '冷调顶光穿过枝隙，雪粉被光打亮成细小高光点',
  'Qiao Feng in fur-trimmed dark robes leaps upward through snow-laden branches, cloak snapping open at the apex of the rise, one fist drawn back; deep snowy forest with interlacing bare branches and hanging snow spray; cool overhead daylight filtering through canopy, snow particles catching light as small bright specks; static medium low-angle shot, foreground broken branch, background snow mist and treetops',
  'no landing'),
S('S01','none','中景','gold','金殿长廊·烛火通明·人影幢幢',
  '两名侠客在半空交错、一袖横扫过画，长廊两侧站满执灯侍从与观礼人群，「茫茫人海」落在画面里',
  '中景一次缓慢横移；前景烛台与帷幔，中景交错二人，背景纵深长廊与人群',
  '金色烛火为主光，长廊尽头一片亮起的暖光作高光源，中段保留明暗过渡',
  'Two robed figures cross in mid-air above a palace corridor, one sleeve sweeping across frame, robes flaring; gilded lantern corridor lined with candle stands, draperies, lantern-bearing attendants and a crowd of onlookers receding into depth; golden candlelight as key, a bright glowing far end as highlight source, graded midtone transition; medium shot with one slow lateral drift, foreground candelabrum and drapery',
  'no empty corridor'),
S('S01','none','大全景','cold','云海之巅·破晓·万籁俱寂',
  '云海翻涌，屋檐一角与独立人影压在下三分之一，一只苍鹰掠过远天；全片第一个呼吸镜',
  '大全景静止、极轻下降；前景云絮，中景屋檐，背景远山与天光',
  '冷白破晓天光照亮云顶成大面积柔和高光，无暖色，檐下暗而不死',
  'A sea of clouds rolls beneath a tiled roof corner with one small solitary figure at its edge, a single hawk gliding across the far sky; vast mountain cloudscape at dawn with layered ridgelines; cold white dawn light illuminating cloud tops into a broad soft highlight, no warm fill, deep but not crushed shadow under the eaves; static extreme wide shot with an almost imperceptible downward drift, foreground cloud wisps, roof in lower third',
  'no crowd, no close-up'),
S('S01','yangguo','极特写','warm','夜·烛火旁·静',
  '杨过一只眼与半张脸的极特写，眼神从远处收回直视镜头，一缕发丝被烛火映亮',
  '极特写静止；前景一缕发丝虚化遮挡，背景完全暗下去只余烛晕',
  '单侧烛火作唯一主光，眼下与颧骨有明确高光，另一半脸沉入有层次的暗部',
  'An extreme close-up of one eye and half the face of the melancholy long-haired swordsman in charcoal grey, gaze returning from far away to look straight into camera, one loose hair strand lit by candle flame; dim candlelit interior at night; single candle as only key light from one side, crisp highlight on cheekbone and lower eyelid, other half of face in detailed shadow; static extreme close-up, foreground defocused hair strand occluding, near-black background with one soft candle halo',
  'no full face portrait'),
S('S01','linghuchong','中景','warm','夜街酒肆·灯笼与幌子',
  '令狐冲青衫斜倚酒肆栏边，抬手把酒葫芦递向镜头，笑意将起未起；背景有掌柜、食客与挑灯路人',
  '中景轻推；前景酒幌与灯笼，中景人物，背景酒肆内景与人群',
  '暖灯笼为主光，酒肆内一盏亮灯作高光源，暗部在檐下',
  'The carefree wandering swordsman in faded blue-green robes leans on a tavern railing and lifts a wine gourd toward camera, a roguish smile just beginning; night street tavern with lanterns, cloth signboards, an innkeeper, seated diners and lantern-carrying passers-by; warm lantern key light with one bright interior lamp as highlight source, shadow under the eaves; medium shot with a gentle push in, foreground tavern banner and lantern, background tavern interior and crowd',
  'no isolated portrait'),
# ── S02 雪林金殿·群侠亮相（09-16）────────────────────────────────────
S('S02','xiaolongnv','特写','warm','夜·窗棂旁·薄纱',
  '小龙女白衣玉簪侧脸贴近窗棂，睫毛微动，眼神疏离；与前镜的笑形成冷暖情绪对切',
  '特写静止；前景薄纱虚化，中景侧脸，背景窗外一点灯笼光斑',
  '窗外灯笼作侧逆光，勾出鬓发与耳廓高光，面部中间调柔和',
  'The ethereal white-robed swordswoman with a jade hairpin holds her profile close to a latticed window, lashes moving faintly, gaze detached; night chamber with gauze curtain and one distant lantern bokeh beyond the window; lantern light from outside as side backlight rimming temple hair and ear, soft midtone on the face; static close-up, foreground defocused gauze, background single lantern bokeh',
  'no frontal smile'),
S('S02','none','极特写','warm','案头·烛下·静物',
  '一只手拨开剑穗、抚过剑鞘上的旧刻痕，指尖停住；器物极特写承接「寻寻觅觅」',
  '极特写微距静止；前景剑穗，中景手与鞘，背景虚化烛火',
  '低位烛火擦过金属与织物，剑鞘边缘一道细亮高光',
  'A hand pushes aside a sword tassel and traces an old carved mark on a scabbard, fingertips coming to rest; candlelit desk with sword, tassel, worn leather and scattered papers; low candlelight raking across metal and fabric, one thin bright highlight along the scabbard edge; static macro extreme close-up, foreground tassel, background defocused candle flame',
  'no face, no extra fingers'),
S('S02','none','转场','warm','转场·红袖擦镜',
  '一大幅猩红衣袖自右向左横扫过整个画面，露出下一镜的雪白；原片标志性遮挡式转场',
  '满画幅遮挡式转场、横向快速掠过；无景别，纯运动',
  '红袖被侧光照出织纹与金线高光，遮挡瞬间整体偏暖亮',
  'A vast crimson embroidered sleeve sweeps from right to left across the entire frame, wiping the image and revealing cold white snow beneath; transitional wipe with no setting, only fabric in motion; side light catching gold thread and weave into a bright fabric highlight, warm and luminous during the wipe; full-frame occlusion wipe with fast lateral motion',
  'no face, no static cloth'),
S('S02','dongfang','极特写','cold','雪夜·刃光一瞬',
  '东方不败眼部与刀锋同框的极特写，刀锋自画外切入，寒光在瞳孔里一闪',
  '极特写静止；前景刀锋斜切画面，中景眼部，背景暗雪',
  '冷蓝刀光作唯一高光源，瞳仁一点反光，其余压暗但保留层次',
  'An extreme close-up pairing one proud eye with a sword blade entering from off-frame, a cold glint reflecting in the pupil; dark snowy night; cold blue blade-glint as only highlight source with a tiny catchlight in the iris, everything else in detailed shadow; static extreme close-up, blade slicing diagonally across foreground, dark snow in background',
  'no full face, no warm lantern'),
S('S02','none','大全景','cold','雪原·远处交锋',
  '雪原远处两道人影交错腾挪，剑气扫起雪雾；把「剑影」交给空间而不是特写',
  '大全景高机位静止；前景雪丘，中景交锋二人，背景雪山与低云',
  '冷白天光，雪雾被逆光照亮成一片亮区，人物成剪影',
  'Two distant figures weave and clash on a vast snowfield, a sword sweep throwing up a cloud of snow mist; open snow plain with drifts, distant mountains and low cloud; cold white daylight with backlit snow mist forming a bright zone, figures near-silhouette; static high-angle extreme wide shot, foreground snow ridge, background mountains',
  'no close-up'),
S('S02','none','空镜','cold','雪后枝头·空镜',
  '一枝积雪压弯、雪块坠落；第二个呼吸镜，静到极致',
  '空镜中景静止；前景枝影，背景素白天空',
  '均匀冷白天光，雪面有细碎高光，低对比但不闷',
  'A snow-laden branch bends under its weight and a clump of snow falls away; bare winter tree against a pale white sky; even cold daylight with tiny sparkling highlights on the snow surface, low contrast; static empty mid-shot, foreground branch shadow, plain sky background',
  'no figure, no lantern'),
S('S02','huangrong','极特写','warm','夜宴·斟酒',
  '黄蓉执壶斟酒的双手与半张笑眼极特写，酒线落入杯中',
  '极特写轻推；前景壶嘴与酒线，中景手与杯，背景暖光斑',
  '近处烛火作主光，酒面与杯沿有明确细小高光，暖而不过饱和',
  'A close extreme detail of the twin-bun heroine pouring wine, both hands, the wine stream falling into a cup, and half a smiling eye above; night banquet table with bronze ewer, cups and warm bokeh beyond; nearby candlelight as key, crisp small highlights on wine surface and cup rim, warm but not oversaturated; extreme close-up with a slight push in, foreground ewer spout and wine stream, background warm bokeh',
  'no full face'),
S('S02','huangrong','特写','gold','夜宴·烛火回照',
  '黄蓉抬眼、笑意收住，烛火在眸中一晃；与上镜成对切，情绪由暖转凝',
  '特写静止；前景烛台虚化，中景面部，背景宴席人影',
  '成排烛火作主光并留出成片高光区，面部中间调明亮',
  'The twin-bun young heroine raises her eyes and the smile fades, candlelight flickering once in her pupils; night banquet with rows of candles and indistinct diners behind; rows of candle flames as key with a bright highlight zone, luminous facial midtones; static close-up, defocused candelabrum in foreground, banquet figures in background',
  'no dark crushed face'),
# ── S03 红袖擦镜·情绪沉底（17-23）────────────────────────────────────
S('S03','xiaolongnv','近景','clash','花树下·暮色',
  '小龙女白衣立在花树下抬手接住一片落花，身后有两位侍女与石阶纵深；冷暖交接，情绪回暖',
  '近景缓慢推近；前景花枝，中景人物，背景侍女、石阶与暮色天空',
  '暮色冷蓝天光为底，一侧暖灯作侧光，花瓣边缘被逆光点亮',
  'The white-robed swordswoman stands beneath a flowering tree and raises a hand to catch a falling petal, two maids and a receding stone stair behind her; courtyard at dusk with blossom branches and open sky; cool blue twilight as ambient with one warm lantern as side key, backlight rimming petal edges; close shot slowly pushing in, foreground blossom branch, background maids, steps and dusk sky',
  'no isolated portrait'),
S('S03','none','中景','cold','雪夜·发丝与呼吸',
  '杨过与小龙女并肩侧影，发丝被风扬起，雪落肩头；冷调长镜把情绪沉到最低点',
  '中景静止；前景雪丝，中景二人侧影，背景雪松与一点冷月',
  '冷月与雪反光，仅极窄一道轮廓高光，低照度但暗部有层次',
  'Yang Guo and Xiao Long Nu stand side by side in profile, hair lifted by wind, snow settling on their shoulders; snowy pine grove at night under a cold moon; moonlight and snow bounce with only one narrow rim highlight, low exposure but full shadow detail; static medium shot, foreground snow streaks, background pines and a small cold moon',
  'no warm lantern, no frontal face'),
S('S03','yangguo','特写','gold','破晓·金光穿林',
  '杨过抬手挡住一道突然穿林的晨光，指缝间光斑散开；画面第一次真正亮起来',
  '特写轻推；前景手指与光斑，中景面部，背景林间光柱',
  '破晓金光作强逆光与高光源，光柱与尘粒可见，面部半明半暗',
  'The melancholy grey-robed swordsman raises a hand against a sudden shaft of dawn light breaking through trees, light scattering between his fingers; forest at daybreak with visible god-rays and floating dust; strong golden dawn backlight as highlight source, face half-lit half-shadowed; close shot with a gentle push in, foreground fingers and light specks, background forest light columns',
  'no flat even lighting'),
S('S03','qiaofeng','中景','gold','晨光校场·尘土飞扬',
  '乔峰沉肩推出一掌，掌风掀起地上尘土，衣袍与发髻前冲；动作进行中的爆发瞬间',
  '中景低机位短促前推；前景尘土，中景人物，背景校场旗幡与观者',
  '低角度晨光作侧逆光，尘粒被照成亮雾，人物有金边',
  'Qiao Feng in fur-trimmed dark robes drives a palm strike forward, the force lifting dust from the ground, robe and topknot surging with the motion; morning drill ground with banners and onlookers; low-angle dawn light as side backlight turning dust into a bright glowing haze with a golden rim on the figure; medium low-angle shot with a short push in, foreground dust, background banners and spectators',
  'no static stance'),
S('S03','linghuchong','中景','clash','夜街·灯笼阵',
  '令狐冲醉步旋身、剑尖挑落一盏灯笼，酒葫芦甩出弧线；背景成排灯笼与四五个避让路人',
  '中景跟随旋身一次环绕；前景灯笼串，中景人物，背景街巷纵深与路人',
  '成排灯笼作大面积暖高光，冷蓝夜色压在巷道尽头，冷暖对撞但降饱和',
  'The wandering swordsman in blue-green robes staggers into a drunken spin, sword tip flipping down a hanging lantern, wine gourd swinging in an arc; night street lined with lantern rows and four or five passers-by stepping aside; rows of lanterns as a broad warm highlight with cool blue night at the far end of the alley, muted clash; medium shot with one circling move following the spin, foreground lantern strings, background alley depth and figures',
  'no empty street'),
S('S03','none','近景','cold','塔檐·夜空',
  '一只苍鹰自塔檐振翅掠出画面，檐角铜铃晃动；0.8 秒动作碎片',
  '近景静止微仰；前景檐角与铜铃，中景苍鹰，背景夜空与星点',
  '冷月侧光，鹰翼边缘与铜铃有一道窄高光',
  'A hawk beats its wings and launches off a pagoda eave, a bronze bell on the corner swinging; temple pagoda eave against a cold night sky with a few stars; cold moonlight from the side with one narrow highlight on the wing edge and the bell; static near shot tilted slightly up, foreground eave and bell, background night sky',
  'no human figure'),
S('S03','none','极特写','warm','夜·两相对视',
  '一双眼与另一双眼在画面两侧对切的极特写，中间隔着虚化灯火；「纠结」落在视线上',
  '极特写静止；前景虚化灯焰，中景双眼，背景暗',
  '单盏灯作侧光，两处瞳孔各一点高光，其余层次压暗但可辨',
  'An extreme close-up holding one pair of eyes at each side of the frame, the two gazes locked across a defocused flame between them; dim night interior; one lamp as side key with a small catchlight in each pupil, the rest in detailed shadow; static extreme close-up, foreground defocused flame, dark background',
  'no full faces'),
# ── S04 破晓金光·副歌爆发（24-30）────────────────────────────────────
S('S04','xiaolongnv','近景','warm','竹林·双人交手',
  '小龙女白衣与蓝衣对手双臂相交、错步旋身，衣袖与竹叶同时翻卷',
  '近景短促横移；前景竹叶，中景双人，背景竹林纵深',
  '竹林间漏下的暖斜光作主光，叶隙有碎高光，背景冷绿压暗',
  'The white-robed swordswoman and a blue-robed opponent cross forearms and pivot past each other, sleeves and bamboo leaves curling together; bamboo grove with deep layered stalks; warm slanted light filtering between stalks as key with scattered leaf-gap highlights, cool green shadow behind; close shot with a short lateral move, foreground bamboo leaves, background grove depth',
  'no single figure'),
S('S04','zhangsanfeng','极特写','cold','道观·香烟缭绕',
  '张三丰白须道髻的眉眼极特写，眼皮微抬，一缕香烟掠过；锚住「张真人」台词采样',
  '极特写静止；前景香烟，中景眉眼，背景暗木梁',
  '一柱香前的冷白天光作侧光，白须与眉骨有细高光',
  'An extreme close-up of the white-bearded Taoist grandmaster, eyelids lifting slightly, one thread of incense smoke drifting across; Taoist hall with dark timber beams and incense; cool pale daylight from one side with fine highlights on white beard and brow bone; static extreme close-up, foreground incense smoke, background dark beams',
  'no full face portrait'),
S('S04','none','中景','warm','长街·提灯等候',
  '一位白衣女子提灯立于长街尽头回眸，街两侧有三三两两行人；「等待」落在纵深里',
  '中景静止；前景灯笼与石板，中景人物，背景长街纵深、屋檐与行人',
  '手中提灯作近处主光与高光源，街尾一盏亮灯呼应，暗部在两侧屋檐',
  'A white-robed woman holding a lantern stands at the far end of a long stone street and glances back, a few travellers scattered along both sides; long night street with tiled eaves, stone paving and receding depth; the hand lantern as near key and highlight source with one bright lamp answering at the street end, shadow under side eaves; static medium shot, foreground lantern and paving, background street depth and figures',
  'no empty street'),
S('S04','none','群像','clash','城楼前·群侠集结',
  '五位装束各异的侠客并肩立于城楼台阶，衣袂被风掀起，身后是执旗士卒与围观人群',
  '群像全景缓慢横移；前景旗角与尘土，中景五人，背景城楼与人群',
  '破晓暖光自侧面扫过，冷青城砖作背景，人物边缘金边与成片高光',
  'Five distinctly costumed wuxia figures stand shoulder to shoulder on a city-gate stair, sleeves lifted by wind, banner-bearing guards and a crowd of onlookers behind them; fortress gate at dawn with stone steps and banners; warm dawn light raking from the side against cool blue-grey brick, golden rims and a broad highlight across the group; group wide shot with a slow lateral move, foreground banner corner and dust, background gate and crowd',
  'fewer than five figures, no empty plaza'),
S('S04','guojing','近景','warm','花火夜·伸手',
  '郭靖褐蓝粗袍伸手拨开眼前纷落的花火与花枝，目光向前；前景大量火花形成明亮层次',
  '近景轻推；前景火花与花枝，中景人物，背景夜色人群',
  '花火作近处高光源，火星在脸侧形成细碎亮斑，暖但不糊',
  'The earnest ochre-and-blue robed young hero reaches out to push aside a shower of falling sparks and blossom branches, gaze fixed forward; night gathering with sparks, blossom and indistinct crowd; nearby firework sparks as highlight source forming fine bright specks beside the face, warm but crisp; close shot with a gentle push in, foreground sparks and branches, background night crowd',
  'no blurred empty background'),
S('S04','yangguo','特写','gold','晨光·回眸收束',
  '杨过在破晓金光里回身收剑，空袖随势垂落，眼神终于定住；不悲不喜',
  '特写缓慢拉远一点；前景剑锋虚化，中景人物，背景大面积晨光与林影',
  '大面积破晓金光作逆光与高光源，发丝金边明显，中间调明亮',
  'The grey-robed swordsman with an empty right sleeve turns back and lowers his sword in dawn light, the empty sleeve falling with the motion, his gaze finally settling; forest edge at daybreak with broad golden sky and tree shadows; broad dawn backlight as highlight source with a clear golden hair rim and luminous midtones; close shot slowly easing back, defocused blade in foreground, bright sky and trees behind',
  'no dark crushed face'),
S('S04','none','近景','warm','夜·灯火阑珊·第一遍收束闪切',
  '两三位侠客背影并肩走向灯笼深处，镜头不动，人影渐小；0.2 秒闪切，不作停留',
  '固定中景；前景灯笼串，中景背影，背景长街与暖光尽头',
  '街道尽头成片灯笼作大面积暖高光，前景压暗成框',
  'Two or three robed figures walk away shoulder to shoulder into a receding corridor of lanterns, growing smaller while the camera stays still; long lantern-lit night street with warm glowing far end; a mass of lanterns at the street end as a broad warm highlight, foreground darkened into a frame; static near-to-medium shot, foreground lantern strings, background street and warm glow',
  'no frontal face'),
# ── S05 夜宴酒肆·文戏铺陈（31-38）────────────────────────────────────
S('S05','none','大全景','gold','夜·金殿夜宴·满堂烛火',
  '十二人长桌夜宴全景：乐伎、执壶侍女、列席侠客、屏风与三层殿柱纵深，东方不败自屏风后回身入画；第二遍钩子',
  '大全景缓慢推近；前景酒器与烛台遮挡，中景长桌，背景殿柱与乐伎',
  '成排烛火与宫灯作主光，殿顶一片亮金作高光源，暗部只在柱后',
  'A grand night banquet wide shot with a twelve-seat long table, musicians, wine-pouring maids, seated wuxia guests, folding screens and three receding hall columns, the crimson-and-gold robed master turning into frame from behind a screen; rows of candles and palace lanterns as key, a bright gilded ceiling as highlight source, shadow only behind columns; wide establishing shot slowly pushing in, foreground wine vessels and candelabra occluding, background columns and musicians',
  'no empty hall'),
S('S05','huangrong','中景','clash','夜宴长桌·穿席',
  '黄蓉执壶侧身穿过席间，回眸一笑，斗篷扫过烛台；背景十余食客与乐伎',
  '中景横向跟移；前景烛台与酒器，中景人物，背景长桌与人影',
  '冷蓝夜色自窗外透入，暖烛火作主光，冷暖相撞、降饱和',
  'The twin-bun young heroine in pale green-white robes threads between banquet tables holding a bronze ewer, turning to smile back, her cape brushing a candelabrum; a crowded night banquet with a dozen diners and musicians; cool blue night through the windows as ambient with warm candlelight as key, muted clash; medium lateral tracking shot, foreground candelabra and wine vessels, background long table and figures',
  'no isolated portrait'),
S('S05','linghuchong','中景','warm','酒肆·对饮推杯',
  '令狐冲与乔峰隔案对饮，酒葫芦与粗陶碗相碰，二人同时仰头，笑与豪气并出',
  '中景静止；前景酒碗与桌沿，中景二人，背景酒肆幌子与三两食客',
  '头顶一串灯笼作大面积暖高光，桌面反光亮起，檐下压暗',
  'The blue-green robed wanderer and the fur-trimmed dark-robed warrior drink across a tavern table, a wine gourd striking a coarse clay bowl as both tilt their heads back; tavern interior with cloth signboards and a few diners; a row of overhead lanterns as a broad warm highlight with a bright tabletop reflection, shadow under the eaves; static medium shot, foreground bowls and table edge, background banners and figures',
  'no static posed portrait'),
S('S05','none','极特写','gold','案上·酒面烛影',
  '酒面被落座的震动晃出涟漪，烛影在酒中碎成金点；器物极特写，纯质感镜',
  '极特写微距静止；前景杯沿，中景酒面，背景虚化成排烛火',
  '烛火作唯一主光，酒面一片明确金色高光，杯壁有细亮边',
  'A wine surface ripples from the jar of a seated guest, candle reflections breaking into golden specks; banquet table with a bronze cup near rows of candles; candlelight as only key, one clear golden highlight on the wine surface, a thin bright edge along the cup rim; static macro extreme close-up, foreground cup rim, background defocused candle rows',
  'no face, no hands'),
S('S05','guojing','中景','warm','殿前·拱手行礼',
  '郭靖褐蓝粗袍在殿前拱手长揖，身后执灯侍从与围观人群让出一条道',
  '中景缓慢推近；前景灯笼与石板，中景人物，背景殿门与人群',
  '两侧宫灯作主光，殿门内一片亮光作高光源，中间调明亮',
  'The earnest ochre-and-blue robed young hero bows deeply with cupped hands before a palace hall, lantern-bearing attendants and onlookers parting into a path behind him; palace forecourt with stone paving and a lit doorway; side palace lanterns as key, one bright interior doorway as highlight source, luminous midtones; medium shot with a gentle push in, foreground lantern and paving, background gate and crowd',
  'no empty courtyard'),
S('S05','none','群像','gold','长桌两侧·满堂群像',
  '长桌两侧十余位装束各异的侠客与乐伎同时举杯，衣袖与烛影齐动；第二遍的「人海」镜',
  '群像全景缓慢横移；前景酒器，中景两列人物，背景屏风与殿柱',
  '成排烛火作主光，尽头宫灯连成一条高光带，暗部只在桌下',
  'More than ten distinctly costumed wuxia guests and musicians raise their cups together along both sides of a long table, sleeves and candle shadows moving at once; banquet hall with folding screens and receding columns; rows of candle flames as key, a continuous band of palace lanterns as the highlight zone at the far end, shadow only under the table; group wide shot with a slow lateral move, foreground wine vessels, two rows of figures, background screens and columns',
  'fewer than ten figures'),
S('S05','xiaolongnv','特写','warm','隔席·抬眼',
  '小龙女白衣隔着一桌烛火抬眼，睫毛与鬓发被侧光照亮，眼神疏离',
  '特写静止；前景虚化烛焰，中景面部，背景宴席人影',
  '近处烛火作侧光，颧骨与瞳孔有高光，背景沉入暖暗但可辨',
  'The white-robed swordswoman with a jade hairpin raises her eyes across a table of candle flames, lashes and temple hair lit from one side, gaze detached; crowded night banquet beyond; nearby candlelight as side key, highlights on cheekbone and pupil, background falling into legible warm shadow; static close-up, foreground defocused flame, background banquet figures',
  'no frontal smile'),
S('S05','dongfang','中景','clash','夜宴·掷杯起身',
  '东方不败红衣金绣把酒杯掷在案上起身，酒液溅起、金绣随动作一闪；全镜是动作进行中',
  '中景短促前推；前景飞溅酒液，中景人物，背景惊起的满堂宾客',
  '冷蓝窗光与暖烛火对撞，杯沿与金线有明确高光，降饱和',
  'The crimson-and-gold robed androgynous master slams a wine cup onto the table and rises, wine splashing and gold embroidery flashing with the motion; startled banquet guests behind; cool blue window light clashing with warm candlelight, crisp highlights on the cup rim and gold thread, muted saturation; medium shot with a short push in, foreground splashing wine, background rising crowd',
  'no static standing pose'),
# ── S06 雪夜追寻·错过与凝望（39-46）──────────────────────────────────
S('S06','yangguo','中景','cold','雪山长阶·雪夜独行',
  '杨过灰袍空袖独自踏上雪山长阶，半途回望，呼出的白气散进风雪',
  '中景静止略仰；前景雪阶与飞雪，中景人物，背景山门与冷月',
  '冷月与雪反光，仅一道窄轮廓高光，暗部保留衣褶层次',
  'The melancholy grey-robed swordsman with an empty sleeve climbs a long snow mountain stair alone and looks back halfway, his breath dispersing into the wind; stone steps, a mountain gate and a cold moon behind; moonlight and snow bounce with one narrow rim highlight, legible shadow detail in robe folds; static medium shot tilted slightly up, foreground snow steps and flakes, background gate and moon',
  'no warm lantern'),
S('S06','none','极特写','cold','雪夜·雪落睫毛',
  '一片雪落在睫毛上不化，眼睫微颤；极特写把「沉睡」压到最小尺度',
  '极特写微距静止；前景雪片虚化，中景眼睫，背景冷白雪雾',
  '均匀冷白天光，睫毛与雪晶有细高光，低对比但不死黑',
  'A single snowflake settles on an eyelash without melting, the lashes trembling faintly; pale snow mist behind; even cold daylight with tiny highlights on the lash and snow crystal, low contrast but no crushed black; static macro extreme close-up, foreground defocused snowflake, background cold white mist',
  'no full face'),
S('S06','none','大全景','cold','雪山隘口·两队遥对',
  '隘口两侧两队人马隔着风雪遥遥相对，旗角翻卷，中间一片空雪地；山雨欲来的群像大全景',
  '大全景高机位静止；前景雪丘与旗角，中景两队，背景雪山与低云',
  '冷白天光，雪雾被逆光照亮成亮区，人马成剪影，冷调但有高光',
  'Two bands of figures face each other across a windswept mountain pass in falling snow, banner corners snapping, an empty snowfield between them; ridgelines and low cloud behind; cold white daylight with backlit snow mist forming a bright zone, figures near-silhouette; static high-angle extreme wide shot, foreground snow ridge and banner, two groups mid-frame, background mountains',
  'no close-up'),
S('S06','none','极特写','warm','鞘口·手握剑柄',
  '一只手缓缓握紧剑柄，指节发白，鞘口铜箍被擦出一丝亮；动作前的蓄力极特写',
  '极特写静止；前景鞘口铜箍，中景手与柄，背景暗雪与一点火光',
  '低位火光擦过金属，铜箍一道细亮高光，其余压暗但可辨',
  'A hand slowly tightens its grip on a sword hilt, knuckles whitening, the bronze collar of the scabbard catching a thin gleam; dark snowy night with one distant fire glow; low firelight raking across metal, one thin bright highlight on the bronze collar, the rest in detailed shadow; static extreme close-up, foreground bronze collar, background dark snow and a small fire glow',
  'no face, no extra fingers'),
S('S06','none','中景','clash','雪林·擦身拔剑',
  '两道人影在雪林中擦身交错的同时拔剑，剑锋出鞘半截、雪粉被带起；0.8 秒级动作碎片',
  '中景短促横移；前景断枝与雪粉，中景双人，背景雪松纵深',
  '冷蓝雪光为底，一道暖火光作侧逆光，刃口一线高光',
  'Two figures cross past each other in a snowy forest and draw their swords in the same instant, blades half out of scabbards throwing up snow powder; deep snowy pines behind; cold blue snow-light as ambient with one warm fire glow as side backlight, a thin highlight along the blade edge; medium shot with a short lateral move, foreground broken branch and snow spray, background pine depth',
  'no static stance'),
S('S06','none','空镜','cold','雪面·一行脚印',
  '空镜：一行脚印从画面近处延伸向远处山门，风把边缘吹平；全片第三个呼吸镜',
  '空镜中景静止；前景脚印边缘，中景雪面，背景山门与素白天空',
  '均匀冷白天光，雪面细碎高光，低对比、无暖色',
  'An empty shot of one line of footprints running from the near frame toward a distant mountain gate, wind softening their edges; flat snowfield under a pale white sky; even cold daylight with tiny sparkling highlights on the snow surface, low contrast, no warm fill; static empty mid-shot, foreground footprint edges, background gate and plain sky',
  'no figure, no lantern'),
S('S06','xiaolongnv','特写','cold','雪夜·回身发丝',
  '小龙女白衣在雪夜里回身，发丝与白袖同时扬起，侧脸被雪光勾出一道亮边',
  '特写静止；前景飞雪虚化，中景侧脸与发丝，背景雪松与冷月',
  '冷月作侧逆光，发丝与耳廓有窄高光，面部中间调柔和不死黑',
  'The white-robed swordswoman turns back in a snowy night, hair and white sleeve lifting together, her profile edged by snow light; snowy pines and a cold moon behind; cold moonlight as side backlight with a narrow highlight on hair and ear, soft luminous facial midtones; static close-up, foreground defocused snowflakes, background pines and moon',
  'no frontal smile'),
S('S06','none','极特写','gold','夜街·灯笼被吹灭一瞬',
  '一阵风把一盏灯笼吹灭，火苗收成一点金线后暗下；极特写，转暗不转场',
  '极特写静止；前景纸罩织纹，中景火苗，背景虚化灯笼串',
  '火苗作唯一高光源，熄灭瞬间纸罩留一圈余亮高光，随后压暗',
  'A gust snuffs out a paper lantern, the flame shrinking to a single golden thread before going dark; blurred lantern rows beyond; the flame as only highlight source, a lingering bright ring on the paper shade at the instant of extinguishing, then falling to detailed shadow; static extreme close-up, foreground paper weave, background defocused lantern rows',
  'no face'),
# ── S07 道观竹林·名句字卡（47-53）────────────────────────────────────
S('S07','zhangsanfeng','大全景','gold','道观·晨光扫阶',
  '张三丰灰蓝道袍白须立于道观石阶顶端，晨光自殿脊斜扫过整片庭院，香烟与尘粒在光柱里浮起',
  '大全景静止略仰；前景石阶与香炉，中景人物，背景殿脊与晨空',
  '破晓金光作强侧逆光与高光源，光柱可见、地面一片亮金，暗部只在殿内',
  'The white-bearded Taoist grandmaster in grey-blue robes stands atop the stone steps of a Taoist temple as dawn light rakes across the whole courtyard from the roof ridge, incense smoke and dust floating in the light columns; roof ridge and bright morning sky behind; strong golden dawn side-backlight as highlight source with visible god-rays and a bright golden floor, shadow only inside the hall; static extreme wide shot tilted slightly up, foreground steps and incense burner, background roof and sky',
  'no crowd-free void'),
S('S07','zhangsanfeng','中景','warm','道观·拂尘一挥',
  '张三丰一挥拂尘，香烟被齐根切断又合拢，白须与袖口随动作一荡；文戏里唯一的「气势动作」',
  '中景缓慢推近；前景香炉与烟，中景人物，背景殿门与木柱',
  '殿前冷白天光作主光，拂尘银丝有一道细亮高光，中间调明亮',
  'The Taoist grandmaster sweeps a whisk once, cutting a curtain of incense smoke that closes again, white beard and sleeve swaying with the motion; temple doorway and timber columns behind; cool pale daylight in front of the hall as key, one thin bright highlight along the whisk strands, luminous midtones; medium shot with a gentle push in, foreground incense burner and smoke, background doorway and columns',
  'no static standing pose'),
S('S07','none','近景','gold','石壁·竹影摇过刻字',
  '竹影被风推过一面刻字石壁，字迹在明暗间一明一暗；名句字卡前的一镜留白',
  '近景静止；前景竹叶虚影，中景石壁刻痕，背景竹梢与天光',
  '斜射暖光擦过石面，刻痕边缘有细高光，背景冷绿压暗',
  'Bamboo shadows drift across a carved stone wall, the inscriptions brightening and dimming as the light shifts; bamboo tops and open sky beyond; warm slanted light raking the stone with fine highlights along carved edges, cool green shadow behind; static near shot, foreground defocused bamboo leaf shadows, mid-ground carved wall, background bamboo and sky',
  'no figure, no text overlay'),
S('S07','none','极特写','cold','碑刻·指尖拂过',
  '指尖拂过石碑上旧刻痕，石粉簌簌落下；极特写承接「飞雪连天射白鹿」字卡',
  '极特写微距静止；前景指尖，中景刻痕与石粉，背景虚化竹影',
  '冷白天光作侧光，石粉颗粒与刻痕内壁有细高光，低饱和',
  'Fingertips trace old carved strokes on a stone stele, fine stone dust falling away; bamboo shadows blurred behind; cool pale daylight from one side with tiny highlights on dust grains and inside the carved grooves, low saturation; static macro extreme close-up, foreground fingertips, mid-ground grooves and dust, background defocused bamboo',
  'no face, no extra fingers'),
S('S07','none','群像','clash','竹林·七八侠客错身',
  '七八位装束各异的侠客在竹林中彼此错身而过，无人停步，竹叶被衣袖带得翻卷；群像高密度镜',
  '群像中景缓慢横移；前景竹竿与竹叶，中景七八人，背景竹林纵深',
  '竹隙漏下的暖斜光作主光，冷绿背景，衣缘与叶隙有碎高光',
  'Seven or eight distinctly costumed wuxia figures pass through one another in a bamboo grove without stopping, sleeves flipping the leaves; deep layered stalks behind; warm slanted light through the gaps as key against cool green shadow, scattered highlights on robe edges and leaf gaps; group medium shot with a slow lateral move, foreground stalks and leaves, background grove depth',
  'fewer than seven figures'),
S('S07','none','中景','cold','竹林·剑气削落竹叶',
  '一道看不见的剑气横过，整排竹叶被齐齐削落、在空中悬停一瞬；纯动作事件镜',
  '中景静止；前景下落的竹叶，中景空竹径，背景竹林纵深',
  '冷白天光穿过竹隙，叶缘被逆光点亮成一线高光',
  'An unseen sword sweep passes through and a whole row of bamboo leaves is sliced off, hanging in the air for one instant; empty bamboo path with deep stalks behind; cold white daylight through the gaps with backlit leaf edges forming a line of highlights; static medium shot, foreground falling leaves, mid-ground empty path, background grove depth',
  'no human figure'),
S('S07','xiaolongnv','特写','warm','竹林·侧身回眸',
  '小龙女白衣在竹径尽头侧身回眸，一支竹叶从肩侧掠过；把字卡段收回人物',
  '特写静止；前景竹叶虚化，中景侧脸，背景竹径光斑',
  '竹隙暖光作侧光，鬓发与耳廓有高光，背景冷绿柔暗',
  'The white-robed swordswoman glances back at the end of a bamboo path, one leaf sweeping past her shoulder; bamboo path with light specks beyond; warm gap light as side key with highlights on temple hair and ear, cool green soft shadow behind; static close-up, foreground defocused bamboo leaf, background path bokeh',
  'no frontal smile, no isolated portrait'),
# ── S08 校场城楼·武戏起势（54-60）────────────────────────────────────
S('S08','none','大全景','gold','晨光校场·旗幡列阵',
  '校场旗幡成排、士卒列阵，低角度晨光把尘土与旗面照成一片亮金；武戏段开场大全景',
  '大全景静止；前景旗角与尘土，中景列阵，背景校场围墙与晨空',
  '低角度晨光作强侧逆光，旗面与尘雾成大面积高光，暗部只在墙根',
  'Rows of banners and ranked soldiers fill a morning drill ground, low dawn light turning dust and banner cloth into a broad golden brightness; drill-ground wall and morning sky behind; strong low-angle dawn side-backlight as highlight source across banners and dust haze, shadow only at the wall base; static extreme wide shot, foreground banner corner and dust, mid-ground ranks, background wall and sky',
  'no empty ground'),
S('S08','none','极特写','clash','弓弦·绷紧的指节',
  '弓弦被拉满，指节与弦在极特写里绷成一条线，弦上一点尘被震落',
  '极特写微距静止；前景弦与指节，中景弓身，背景虚化旗幡',
  '冷蓝晨光作侧光，弦与指甲有一道窄高光，暖旗色在背景压低饱和',
  'A bowstring is drawn to full tension, knuckles and string pulled into one line in extreme close-up, a speck of dust shaken off the string; blurred banners beyond; cool blue dawn light from one side with one narrow highlight on the string and fingernail, muted warm banner color behind; static macro extreme close-up, foreground string and knuckles, mid-ground bow limb, background defocused banners',
  'no face'),
S('S08','qiaofeng','中景','gold','校场·沉肩推掌',
  '乔峰沉肩推出第二掌，掌风把面前一排旗幡同时压弯，衣袍前冲',
  '中景低机位短促前推；前景尘土，中景人物，背景压弯的旗幡与观者',
  '低角度晨光作侧逆光，尘粒成亮雾，人物与旗缘有金边',
  'Qiao Feng in fur-trimmed dark robes drives a second palm strike forward, the force bending a whole row of banners at once, robe surging with the motion; morning drill ground with bending banners and onlookers; low-angle dawn light as side backlight turning dust into a bright haze with golden rims on the figure and banner edges; medium low-angle shot with a short push in, foreground dust, background banners and spectators',
  'no static stance'),
S('S08','none','群像','clash','城楼前·再集结',
  '五位侠客再次并肩立于城楼台阶，这次正面朝向镜头，身后执旗士卒与人群比第一遍更密',
  '群像全景缓慢推近；前景旗角与尘土，中景五人，背景城楼与人群',
  '破晓暖光自侧面扫过，冷青城砖作背景，人物边缘金边与成片高光',
  'Five distinctly costumed wuxia figures stand shoulder to shoulder facing camera on a city-gate stair, banner-bearing guards and a denser crowd behind them; fortress gate at dawn with stone steps and banners; warm dawn light raking from the side against cool blue-grey brick, golden rims and a broad highlight across the group; group wide shot with a slow push in, foreground banner corner and dust, background gate and crowd',
  'fewer than five figures, no empty plaza'),
S('S08','guojing','近景','warm','花火夜·再向前',
  '郭靖伸手拨开更密的花火与花枝，向前迈出半步，目光不变；第二遍的「追寻」',
  '近景轻推；前景火花与花枝，中景人物，背景夜色人群与灯',
  '花火作近处高光源，火星在脸侧成细碎亮斑，暖而清晰',
  'The earnest ochre-and-blue robed young hero pushes aside a thicker shower of sparks and blossom branches and steps half a pace forward, gaze unchanged; night gathering with sparks, lanterns and indistinct crowd; nearby firework sparks as highlight source forming fine bright specks beside the face, warm but crisp; close shot with a gentle push in, foreground sparks and branches, background night crowd',
  'no blurred empty background'),
S('S08','yangguo','特写','gold','晨光·再收剑',
  '杨过在晨光里回身收剑，空袖垂落，眼神定住；与第一遍同构但机位更近、光更亮',
  '特写缓慢拉远；前景剑锋虚化，中景人物，背景大面积晨光与林影',
  '大面积破晓金光作逆光与高光源，发丝金边明显，中间调明亮',
  'The grey-robed swordsman with an empty right sleeve turns back and lowers his sword in dawn light, the empty sleeve falling with the motion, his gaze settling; forest edge at daybreak with broad golden sky and tree shadows; broad dawn backlight as highlight source with a clear golden hair rim and luminous midtones; close shot slowly easing back, defocused blade in foreground, bright sky and trees behind',
  'no dark crushed face'),
S('S08','none','转场','clash','转场·红袖二擦镜',
  '猩红衣袖第二次自左向右横扫满画幅，露出第三遍的破晓金光；0.2 秒硬擦',
  '满画幅遮挡式转场、横向快速掠过；无景别，纯运动',
  '红袖被强侧光照出金线高光，擦过瞬间整体暖亮，露出端已带金光',
  'A vast crimson embroidered sleeve sweeps from left to right across the entire frame, wiping the image and revealing golden dawn light beneath; transitional wipe with no setting, only fabric in motion; strong side light catching gold thread into bright highlights, warm and luminous during the wipe, the revealed edge already golden; full-frame occlusion wipe with fast lateral motion',
  'no face, no static cloth'),
# ── S09 破晓再起·命运的手（61-68）────────────────────────────────────
S('S09','none','大全景','gold','云海破晓·万道金光',
  '云海之上万道金光同时穿出云层，屋檐、孤影与苍鹰同框；全片亮度最高点、第三遍钩子',
  '大全景静止、极轻下降；前景云絮与光柱，中景屋檐，背景远山与大片金天',
  '破晓金光作强逆光与大面积高光源，云顶被照成一片亮金，暗部只在檐下',
  'A thousand shafts of golden dawn light break through a sea of clouds at once, a tiled roof corner, one solitary figure and a hawk sharing the frame; layered ridgelines and a vast golden sky behind; strong golden dawn backlight as broad highlight source, cloud tops lit into bright gold, shadow only under the eaves; static extreme wide shot with an almost imperceptible downward drift, foreground cloud wisps and god-rays, roof in the lower third',
  'no flat even lighting'),
S('S09','yangguo','中景','gold','破晓林·抬手挡光',
  '杨过抬手挡住穿林晨光，指缝间光斑散开，半张脸被照亮；「命运的手」二次落点',
  '中景缓慢推近；前景手指与光斑，中景人物，背景林间光柱',
  '强金光作逆光与高光源，光柱与尘粒可见，面部半明半暗',
  'The melancholy grey-robed swordsman raises a hand against dawn light breaking through trees, light scattering between his fingers, half his face lit; forest at daybreak with visible god-rays and floating dust; strong golden backlight as highlight source, face half-lit half-shadowed; medium shot with a gentle push in, foreground fingers and light specks, background forest light columns',
  'no flat even lighting'),
S('S09','none','极特写','gold','叶尖·露珠透光',
  '叶尖一滴露珠被晨光照透，内部折射出一小片倒立的林影；极特写的「亮」',
  '极特写微距静止；前景叶尖，中景露珠，背景虚化金光与林影',
  '破晓金光作唯一高光源，露珠有明确高光点，背景柔亮不压黑',
  'A dewdrop on a leaf tip is lit through by dawn light, refracting a tiny inverted forest image inside; golden light and tree shadows blurred beyond; golden dawn as the only highlight source with a crisp specular point in the dewdrop, soft luminous background; static macro extreme close-up, foreground leaf tip, mid-ground dewdrop, background defocused golden grove',
  'no face, no hands'),
S('S09','huangrong','中景','clash','雪枝·二次腾跃',
  '黄蓉猩红斗篷在雪枝间二次腾跃，回眸时斗篷正好扫落一片雪雾',
  '中景低机位短促跟移；前景雪雾与断枝，中景人物，背景松林纵深',
  '冷蓝雪光为底，低斜暖阳作逆光，雪雾被照成亮片，冷暖相撞降饱和',
  'The twin-bun heroine in pale green-white robes and crimson cape leaps a second time between snow-laden pine branches, her cape sweeping down a cloud of snow mist as she smiles back; snowy pine grove at dawn; cold blue snow-light as ambient with one low warm sunbeam as backlight turning the mist into bright specks, muted clash; medium low-angle shot with a short track, foreground snow mist and broken branch, background pine depth',
  'no static standing pose'),
S('S09','none','群像','gold','金殿长廊·人海再起',
  '金殿长廊两侧人群比第一遍更密，两名侠客在半空交错、一袖横扫，尽头一片亮起的暖金',
  '群像中景缓慢横移；前景烛台与帷幔，中景交错二人，背景纵深人群与亮端',
  '金色烛火为主光，长廊尽头亮光作大面积高光源，中段保留明暗过渡',
  'Two robed figures cross in mid-air above a palace corridor, one sleeve sweeping across frame, with a denser crowd of attendants and onlookers lining both sides; gilded lantern corridor receding into a bright glowing far end; golden candlelight as key, the lit far end as broad highlight source, graded midtone transition; group medium shot with a slow lateral drift, foreground candelabrum and drapery, background depth and crowd',
  'no empty corridor'),
S('S09','none','大全景','cold','云顶·孤影与苍鹰',
  '云顶孤影与一只苍鹰在画面两端对望，云海缓慢翻涌；第三遍的呼吸镜',
  '大全景静止；前景云絮，中景屋檐孤影，背景远山与冷白天空',
  '冷白破晓天光照亮云顶成大面积柔和高光，无暖色，檐下暗而不死',
  'One solitary figure on a roof corner and a hawk face each other from opposite sides of the frame above a slowly rolling sea of clouds; layered ridgelines and cold white sky behind; cold white dawn light illuminating cloud tops into a broad soft highlight, no warm fill, deep but not crushed shadow under the eaves; static extreme wide shot, foreground cloud wisps, roof and distant sky',
  'no crowd, no close-up'),
S('S09','yangguo','极特写','warm','烛下·一只眼再直视',
  '杨过一只眼的极特写第三次直视镜头，眼神已不游移；与第一遍形成人物弧线',
  '极特写静止；前景发丝虚化，中景眼部，背景一点烛晕',
  '单侧烛火作唯一主光，眼下与瞳孔有明确高光，暗部保留层次',
  'An extreme close-up of one eye of the melancholy grey-robed swordsman looking straight into camera with a settled gaze, one defocused hair strand in front; dim candlelit interior; single candle as only key light from one side, crisp highlights on lower eyelid and pupil, detailed shadow on the other side; static extreme close-up, foreground defocused hair, near-black background with one soft candle halo',
  'no full face portrait'),
S('S09','linghuchong','中景','warm','酒肆·再递葫芦',
  '令狐冲第三次把酒葫芦递向镜头，这次笑意已完全展开；背景食客与挑灯路人更密',
  '中景轻推；前景酒幌与灯笼，中景人物，背景酒肆内景与人群',
  '暖灯笼为主光，酒肆内亮灯作高光源，暗部在檐下',
  'The carefree wandering swordsman in blue-green robes lifts a wine gourd toward camera with a full roguish smile, a denser crowd of diners and lantern-carrying passers-by behind; night street tavern with lanterns and cloth signboards; warm lantern key light with one bright interior lamp as highlight source, shadow under the eaves; medium shot with a gentle push in, foreground tavern banner and lantern, background tavern interior and crowd',
  'no isolated portrait'),
# ── S10 掌风醉剑·动作碎片（69-76）────────────────────────────────────
S('S10','xiaolongnv','近景','clash','花树·再接落花',
  '小龙女第三次抬手接落花，这次花瓣在掌心被风又吹起；镜头比第一遍略远',
  '近景缓慢推近；前景花枝，中景人物与掌心，背景侍女与石阶',
  '暮色冷蓝为底，一侧暖灯作侧光，花瓣边缘被逆光点亮',
  'The white-robed swordswoman raises a hand to catch a falling petal and the wind lifts it off her palm again, two maids and a receding stone stair behind; courtyard at dusk with blossom branches; cool blue twilight as ambient with one warm lantern as side key, backlight rimming petal edges; close shot slowly pushing in, foreground blossom branch, background maids and steps',
  'no isolated portrait'),
S('S10','none','极特写','warm','案头·剑穗与手',
  '手指再次拨开剑穗，这次剑穗在半空甩出一圈弧线；器物极特写加动作',
  '极特写微距静止；前景甩动的剑穗，中景手与鞘，背景虚化烛火',
  '低位烛火擦过织物与金属，穗丝与鞘沿有细亮高光',
  'Fingers push aside a sword tassel again and the tassel swings a full arc through the air; candlelit desk with sword, worn leather and papers; low candlelight raking across fabric and metal, thin highlights along tassel strands and scabbard edge; static macro extreme close-up, foreground swinging tassel, background defocused candle flame',
  'no face, no extra fingers'),
S('S10','none','转场','warm','转场·红袖三擦镜',
  '猩红衣袖第三次横扫满画幅，这次自右上斜向左下，露出雪白；系列标志性转场收束',
  '满画幅遮挡式转场、斜向快速掠过；无景别，纯运动',
  '红袖被侧光照出织纹与金线高光，擦过瞬间整体暖亮',
  'A vast crimson embroidered sleeve sweeps diagonally from upper right to lower left across the entire frame, wiping the image and revealing cold white snow; transitional wipe with no setting, only fabric in motion; side light catching gold thread and weave into a bright fabric highlight, warm and luminous during the wipe; full-frame occlusion wipe with fast diagonal motion',
  'no face, no static cloth'),
S('S10','dongfang','极特写','cold','雪夜·刀锋再入画',
  '东方不败眼部与刀锋第三次同框，刀锋这次贴着瞳孔边缘掠过，寒光一闪',
  '极特写静止；前景刀锋斜切，中景眼部，背景暗雪',
  '冷蓝刀光作唯一高光源，瞳仁一点反光，其余压暗但可辨',
  'An extreme close-up pairing one proud eye with a sword blade grazing past the edge of the pupil, a cold glint flashing; dark snowy night; cold blue blade-glint as only highlight source with a tiny catchlight in the iris, everything else in detailed shadow; static extreme close-up, blade slicing diagonally across foreground, dark snow in background',
  'no full face, no warm lantern'),
S('S10','none','大全景','cold','雪原·再交锋',
  '雪原远处两道人影第三次交错，这次剑气扫出两道交叉雪雾；大全景把空间给足',
  '大全景高机位静止；前景雪丘，中景交锋二人，背景雪山与低云',
  '冷白天光，交叉雪雾被逆光照亮成亮区，人物成剪影',
  'Two distant figures cross a third time on a vast snowfield, two crossing arcs of snow mist thrown up by sword sweeps; open snow plain with drifts, distant mountains and low cloud; cold white daylight with backlit crossing mist forming bright zones, figures near-silhouette; static high-angle extreme wide shot, foreground snow ridge, background mountains',
  'no close-up'),
S('S10','none','空镜','cold','雪枝·再坠落',
  '一枝积雪第三次压弯、雪块坠落，这次镜头略近，能看见雪晶散开；呼吸镜收束',
  '空镜中景静止；前景枝影与散开的雪晶，背景素白天空',
  '均匀冷白天光，雪面与雪晶有细碎高光，低对比不闷',
  'A snow-laden branch bends a third time and a clump of snow falls, the crystals scattering visibly in a slightly closer frame; bare winter tree against a pale white sky; even cold daylight with tiny sparkling highlights on snow surface and crystals, low contrast; static empty mid-shot, foreground branch shadow and scattered crystals, plain sky background',
  'no figure, no lantern'),
S('S10','huangrong','极特写','warm','夜宴·再斟酒',
  '黄蓉执壶第三次斟酒，酒线这次拉得更长，笑眼在画面上缘一闪',
  '极特写轻推；前景壶嘴与长酒线，中景手与杯，背景暖光斑',
  '近处烛火作主光，酒面与杯沿明确细小高光，暖不过饱和',
  'A close extreme detail of the twin-bun heroine pouring wine a third time, the wine stream drawn longer, half a smiling eye flashing at the upper edge of frame; night banquet table with bronze ewer, cups and warm bokeh; nearby candlelight as key, crisp small highlights on wine surface and cup rim, warm but not oversaturated; extreme close-up with a slight push in, foreground ewer spout and long wine stream, background warm bokeh',
  'no full face'),
S('S10','huangrong','特写','gold','夜宴·再抬眼',
  '黄蓉第三次抬眼，这次笑意没有收住，烛火在眸中一晃；三遍完成情绪闭环',
  '特写静止；前景烛台虚化，中景面部，背景宴席人影',
  '成排烛火作主光并留出成片高光区，面部中间调明亮',
  'The twin-bun young heroine raises her eyes a third time and this time keeps the smile, candlelight flickering once in her pupils; night banquet with rows of candles and indistinct diners behind; rows of candle flames as key with a bright highlight zone, luminous facial midtones; static close-up, defocused candelabrum in foreground, banquet figures in background',
  'no dark crushed face'),
# ── S11 城楼集结·群像高点（77-83）────────────────────────────────────
S('S11','xiaolongnv','近景','clash','竹林·双臂相交',
  '小龙女与蓝衣对手第三次双臂相交、错步旋身，这次镜头拉到能看见两双脚下竹叶',
  '近景短促横移；前景竹叶与脚下落叶，中景双人，背景竹林纵深',
  '暖斜光作主光，叶隙碎高光，背景冷绿压暗',
  'The white-robed swordswoman and a blue-robed opponent cross forearms a third time and pivot past each other, pulled back enough to see both pairs of feet in fallen leaves; bamboo grove with deep layered stalks; warm slanted light through stalks as key with scattered leaf-gap highlights, cool green shadow behind; close shot with a short lateral move, foreground bamboo leaves and fallen leaves, background grove depth',
  'no single figure'),
S('S11','none','中景','cold','雪夜·并肩侧影',
  '杨过与小龙女第三次并肩侧影，这次二人同时微微侧头，雪落肩头；情绪不再下沉而是稳住',
  '中景静止；前景雪丝，中景二人侧影，背景雪松与冷月',
  '冷月与雪反光，仅一道窄轮廓高光，低照度但暗部有层次',
  'Yang Guo and Xiao Long Nu stand side by side in profile a third time, both turning their heads slightly, snow settling on their shoulders; snowy pine grove at night under a cold moon; moonlight and snow bounce with one narrow rim highlight, low exposure but full shadow detail; static medium shot, foreground snow streaks, background pines and a small cold moon',
  'no warm lantern, no frontal face'),
S('S11','yangguo','特写','gold','破晓·三次抬手',
  '杨过第三次抬手挡光，这次手放下、光直接落在脸上；「命运的手」最终落点',
  '特写轻推；前景光斑与尘粒，中景面部，背景林间光柱',
  '破晓金光作强逆光与高光源，面部中间调明亮，发丝金边',
  'The melancholy grey-robed swordsman raises a hand against dawn light a third time and lowers it, letting the light fall directly onto his face; forest at daybreak with visible god-rays and floating dust; strong golden dawn backlight as highlight source with luminous facial midtones and a golden hair rim; close shot with a gentle push in, foreground light specks, background forest light columns',
  'no flat even lighting'),
S('S11','qiaofeng','中景','gold','校场·三推掌',
  '乔峰第三次沉肩推掌，掌风把整片尘土推成一道横向亮墙，旗幡齐齐后仰',
  '中景低机位短促前推；前景尘土亮墙，中景人物，背景后仰旗幡与观者',
  '低角度晨光作侧逆光，尘墙成大面积高光，人物与旗缘有金边',
  'Qiao Feng in fur-trimmed dark robes drives a third palm strike, the force pushing a whole sheet of dust into a bright horizontal wall and bending every banner backward; morning drill ground with banners and onlookers; low-angle dawn light as side backlight turning the dust wall into a broad highlight with golden rims on the figure and banners; medium low-angle shot with a short push in, foreground dust wall, background bending banners and spectators',
  'no static stance'),
S('S11','linghuchong','中景','clash','夜街·醉剑挑灯',
  '令狐冲第三次醉步旋身、剑尖挑落灯笼，这次三盏灯笼同时被挑起、路人有明确避让动作',
  '中景跟随旋身一次环绕；前景三盏灯笼，中景人物，背景街巷纵深与避让路人',
  '成排灯笼作大面积暖高光，冷蓝夜色在巷尾，冷暖对撞降饱和',
  'The wandering swordsman in blue-green robes staggers into a third drunken spin, sword tip flipping three hanging lanterns up at once, passers-by visibly stepping aside; night street lined with lantern rows and alley depth; rows of lanterns as a broad warm highlight with cool blue night at the far end, muted clash; medium shot with one circling move following the spin, foreground three lanterns, background alley depth and figures',
  'no empty street'),
S('S11','none','近景','cold','塔檐·苍鹰再掠',
  '苍鹰第三次自塔檐振翅掠出，这次带落两片瓦雪，铜铃晃动幅度更大',
  '近景静止微仰；前景檐角铜铃与落雪，中景苍鹰，背景夜空与星点',
  '冷月侧光，鹰翼与铜铃有窄高光，瓦雪有细亮点',
  'A hawk launches off a pagoda eave a third time, knocking two clumps of roof snow loose, the bronze bell swinging wider; temple pagoda eave against a cold night sky with a few stars; cold moonlight from the side with one narrow highlight on the wing edge and bell, tiny bright points in the falling roof snow; static near shot tilted slightly up, foreground eave, bell and snow, background night sky',
  'no human figure'),
S('S11','none','极特写','warm','夜·双眸对视',
  '两双眼第三次在画面两侧对切，中间灯焰这次被风吹得偏了一下；「纠结」收束',
  '极特写静止；前景虚化偏斜的灯焰，中景双眼，背景暗',
  '单盏灯作侧光，两处瞳孔各一点高光，其余层次压暗但可辨',
  'An extreme close-up holding one pair of eyes at each side of the frame a third time, two gazes locked across a flame bending in the wind between them; dim night interior; one lamp as side key with a small catchlight in each pupil, the rest in detailed shadow; static extreme close-up, foreground defocused bent flame, dark background',
  'no full faces'),
# ── S12 灯火阑珊·收束留白（84-90）────────────────────────────────────
S('S12','none','群像','clash','城楼·八侠全员集结',
  '八位装束各异的侠客全员并肩立于城楼台阶，衣袂齐被风掀起，身后执旗士卒与满场人群；全片群像最高点',
  '群像全景缓慢横移；前景旗角与尘土，中景八人，背景城楼与人群',
  '破晓暖光自侧面扫过，冷青城砖作背景，八人边缘金边与成片高光',
  'Eight distinctly costumed wuxia figures stand shoulder to shoulder on a city-gate stair, all sleeves lifted by wind at once, banner-bearing guards and a full crowd of onlookers behind them; fortress gate at dawn with stone steps and banners; warm dawn light raking from the side against cool blue-grey brick, golden rims and a broad highlight across all eight; group wide shot with a slow lateral move, foreground banner corner and dust, background gate and crowd',
  'fewer than eight figures, no empty plaza'),
S('S12','zhangsanfeng','极特写','cold','道观·眉眼微抬',
  '张三丰眉眼极特写第三次微抬，一缕香烟掠过；把「张真人」采样与全片收束扣上',
  '极特写静止；前景香烟，中景眉眼，背景暗木梁',
  '冷白天光作侧光，白须与眉骨有细高光，暗部有层次',
  'An extreme close-up of the white-bearded Taoist grandmaster, eyelids lifting slightly a third time, one thread of incense smoke drifting across; Taoist hall with dark timber beams and incense; cool pale daylight from one side with fine highlights on white beard and brow bone; static extreme close-up, foreground incense smoke, background dark beams',
  'no full face portrait'),
S('S12','none','中景','warm','长街·提灯再回眸',
  '白衣女子提灯第三次立于长街尽头回眸，这次街两侧行人停下一起望向镜头',
  '中景静止；前景灯笼与石板，中景人物，背景长街纵深、屋檐与停步行人',
  '手中提灯作近处主光与高光源，街尾亮灯呼应，暗部在两侧屋檐',
  'A white-robed woman holding a lantern stands at the far end of a long stone street and glances back a third time, travellers along both sides pausing to look toward camera; long night street with tiled eaves, stone paving and receding depth; the hand lantern as near key and highlight source with one bright lamp answering at the street end, shadow under side eaves; static medium shot, foreground lantern and paving, background street depth and figures',
  'no empty street'),
S('S12','none','群像','gold','长街·满街人群回望',
  '满街古装人群在同一瞬间齐齐回望，灯笼连成一条高光带，前景商贩与执灯侍女仍在走动',
  '群像大全景缓慢推近；前景商贩与灯笼串，中景满街人群，背景三层屋檐与亮街尾',
  '成排灯笼与街尾亮光作大面积高光源，暖金中间调，暗部只在檐下',
  'A whole street of period-costumed townsfolk turn to look back in the same instant, lanterns forming one continuous band of highlights, a vendor and a lantern-bearing maid still moving in the foreground; three receding tiled rooflines and a bright street end behind; rows of lanterns and the lit street end as broad highlight source, warm golden midtones, shadow only under the eaves; crowd wide shot with a gentle push in, foreground vendor and lantern strings, background rooflines and glow',
  'fewer than twenty figures'),
S('S12','guojing','近景','warm','花火夜·终向前',
  '郭靖最后一次拨开花火与花枝，向前迈出整一步，目光越过镜头；「追寻」完成',
  '近景轻推；前景火花与花枝，中景人物，背景夜色人群与灯',
  '花火作近处高光源，火星在脸侧成细碎亮斑，暖而清晰',
  'The earnest ochre-and-blue robed young hero pushes aside a final shower of sparks and blossom branches and takes one full step forward, gaze passing beyond camera; night gathering with sparks, lanterns and indistinct crowd; nearby firework sparks as highlight source forming fine bright specks beside the face, warm but crisp; close shot with a gentle push in, foreground sparks and branches, background night crowd',
  'no blurred empty background'),
S('S12','yangguo','特写','gold','晨光·终收剑回眸',
  '杨过在破晓金光里最后一次回身收剑并回眸，空袖垂落，眼神定住不悲不喜',
  '特写缓慢拉远一点；前景剑锋虚化，中景人物，背景大面积晨光与林影',
  '大面积破晓金光作逆光与高光源，发丝金边明显，中间调明亮',
  'The grey-robed swordsman with an empty right sleeve turns back, lowers his sword and glances back one last time in dawn light, the empty sleeve falling with the motion, his gaze settled; forest edge at daybreak with broad golden sky and tree shadows; broad dawn backlight as highlight source with a clear golden hair rim and luminous midtones; close shot slowly easing back, defocused blade in foreground, bright sky and trees behind',
  'no dark crushed face'),
S('S12','none','大全景','warm','夜·灯火阑珊·落款',
  '八位侠客背影并肩走向灯笼深处并渐小，镜头不动，街道尽头成片灯笼亮成一片暖海；落款「世人皆有武侠梦」缓缓浮起，不解释不反转',
  '固定大全景、极轻推近；前景灯笼串压暗成框，中景背影，背景长街与暖光尽头',
  '街道尽头成片灯笼作全片最大面积暖高光，前景压暗成框，明暗收束',
  'Eight robed figures walk away shoulder to shoulder into a receding corridor of lanterns, growing smaller while the camera stays still, the far end of the street blazing into a warm sea of lantern light; long lantern-lit night street with tiled eaves and receding depth; a mass of lanterns at the street end as the broadest warm highlight of the film, foreground darkened into a frame, light and shadow closing together; static extreme wide shot with an almost imperceptible push in, foreground lantern strings, mid-ground receding backs, background street and warm glow',
  'no frontal face, no text overlay'),
]
assert len(SHOTS) == 90

# ── 组装镜头表 ────────────────────────────────────────────────────────
scene_map = {s[0]: s for s in SCENES}
shots = []
t = 0.0
for i, (s, dur) in enumerate(zip(SHOTS, DURS), 1):
    t_out = round(t + dur, 1)
    role = s['role']
    name, look, frame = ROLES[role]
    mode = 'FL2VA' if frame else 'T2VA'
    lyric = LYRICS[i - 1]
    card = CARDS.get(i, '')
    zh_prompt = (f"{s['action_cn']}｜{s['scene_cn']}｜{s['light_cn']}｜{s['camera_cn']}"
                 f"｜风格：90 年代港片金庸武侠实拍质感、35mm 胶片轻颗粒、真实布料与刺绣、"
                 f"自然低饱和调色、2.1:1 宽银幕｜画质：高细节皮肤与织物、自然胶片反差"
                 f"｜负面词：统一负面词 + {s['extra'] or '无额外项'}")
    prompt = (f"{s['en_core']}; {STYLE}; {QUALITY}; negative: {NEG}"
              + (f", {s['extra']}" if s['extra'] else ''))
    shots.append(dict(
        id=f'{i:02d}', t_in=round(t, 1), t_out=t_out, dur=dur,
        scene=s['scene'], scene_name=scene_map[s['scene']][1], act=scene_map[s['scene']][2],
        music_phrase=scene_map[s['scene']][3], emotion=scene_map[s['scene']][4],
        kind=s['kind'], palette=s['palette'], role=role, role_name=name,
        first_frame=frame, mode=mode, lyric=lyric, card=card,
        scene_head=s['scene_cn'], action=s['action_cn'], camera=s['camera_cn'],
        light=s['light_cn'], zh_prompt=zh_prompt, en_core=s['en_core'],
        en_extra=s['extra'], prompt=prompt,
    ))
    t = t_out
assert round(t, 1) == TOTAL

# 场次时间范围
scenes_out = []
for sid, name, act, music, emo, family, n in SCENES:
    sub = [s for s in shots if s['scene'] == sid]
    scenes_out.append(dict(id=sid, name=name, act=act, music_phrase=music, emotion=emo,
                           scene_family=family, shots=len(sub),
                           t_in=sub[0]['t_in'], t_out=sub[-1]['t_out'],
                           ids=[s['id'] for s in sub]))
ACT_NAMES = ['第一幕 开局', '第二幕 文戏', '第三幕 武戏', '第四幕 收束']

data = dict(
    title='《风云决·群侠》2 分钟版（V6）', song=SONG, aspect=ASPECT,
    total_sec=TOTAL, shot_count=90, scene_count=12,
    cut_source='tools/detect_shots.py 从原片 231 帧(0.2s)实测的 30 个切点时长，三遍循环；末镜留白 3.2s',
    style_anchor=STYLE, negative=NEG, quality=QUALITY,
    roles={k: dict(name=v[0], look=v[1], first_frame=v[2]) for k, v in ROLES.items()},
    acts=ACT_NAMES, scenes=scenes_out, cards=CARDS, shots=shots,
)
OUT_JSON.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')

# ── 生成 Markdown（AI 视频脚本创作专家规范）────────────────────────────
L = []
w = L.append
w('# 《风云决·群侠》— 2 分钟完整视频脚本（V6 / 90 镜）')
w('')
w('> 本文件是**根据整段对话的结果收敛出的 2 分钟成片脚本**：不是把 39 秒 MV 拉长，'
  '而是按原片实测节拍把曲式铺满三遍，用 12 场递进的文戏/武戏把「世人皆有武侠梦」讲完整。')
w('> 单一数据源 `tools/v6_script_120s.py`，机器可读版 `templates/fengyunjue_v6_120s_shots.json`'
  '（含 90 条**完整可提交**英文提示词，风格锚点与负面词已拼好）。')
w('')
w('**结果依据**：')
w('')
w('| 结果 | 本脚本如何继承 |')
w('|---|---|')
w('| 原片实测 30 镜 / 39s / 平均 1.30s / 最短 0.6s | 30 个实测 dur 三遍循环 = 90 镜，末镜留白 3.2s 收 120.0s；切点天然踩鼓点 |')
w('| 量化诊断：原片 105.6 亮度 / 0.26 暗部 / 0.09 高光 / 75 饱和 / 13.25 边缘密度 | 每镜独立写主光·逆光·高光源；90 镜中 80 镜写明高光源；降饱和、提中间调 |')
w('| V5 改造清单 | 删掉共用光照宪法、三层构图、景别剧烈跳幅、动作进行中、按镜分冷暖、可数群像人数 |')
w('| 用户点破的缺口 | 8 位金庸影视造型锚点（不复刻演员真脸）全员露脸、频繁切镜、群像、名句字卡、音画对位 |')
w('')
w('---')
w('')
w('## 一、视频概述')
w('')
w('| 项 | 内容 |')
w('|---|---|')
w('| 片名 | 《风云决·群侠》2 分钟版 |')
w('| 时长 | **120.0 秒**（00:00–02:00），90 镜硬切 |')
w('| 形态 | 国风武侠群像 MV + 文戏/武戏混合短片（无对白推进，靠歌词、名句字卡与演唱采样串场） |')
w('| 风格定位 | 90 年代港片金庸武侠影视实拍质感；宽银幕、繁华街市、强逆光与真实高光、极特写↔大全景剧烈跳幅、动作进行中的碎片快切 |')
w('| 目标受众 | 金庸/武侠怀旧人群、国风美学与影视混剪受众、抖音「侠气感/国风美学」标签流量池 |')
w('| 发布平台 | 抖音 / 视频号（主），B站（次）；竖屏投放时按 9:16 安全区二次构图，母版仍是 2.1:1 |')
w(f'| 画面规格 | {ASPECT}，每镜 4s 生成后硬切裁到表中时长 |')
w(f'| 配乐 | {SONG}，三遍循环 + 尾奏淡出（详见第七节） |')
w('| 生成工具 | MiniMax H3（FL2VA 首帧锁脸 / T2VA 自由生成）；提示词同时适配 CogVideoX 类文生视频；定妆图可按 Midjourney/SD 格式复用 |')
w('')
w('**一句话梗概**：一首《风云决》里，八位金庸荧幕群侠从繁华街市走到破晓城楼，'
  '在错过、凝视、交手与并肩之间走完一场「世人皆有武侠梦」。')
w('')
w('---')
w('')
w('## 二、曲式与整体架构')
w('')
w('**曲式**：《风云决》三遍循环。第 1 遍沿用原片实测的镜头语法建立世界观，'
  '第 2 遍把文戏铺开（夜宴、雪夜），末段以道观竹林蓄力，第 3 遍把武戏与群像推到最高点后收束留白。'
  '三遍里同一乐句复用同一类镜头母题（抬手挡光、推掌、醉剑挑灯、红袖擦镜、收剑回眸），'
  '但景别、机位、人数与光量逐遍升级 —— 这是 MV 的「重复中递进」，不是复制粘贴。')
w('')
w('| 幕 | 时间 | 场次 | 曲式 | 情绪曲线 | 内容 |')
w('|---|---|---|---|---|---|')
for a in ACT_NAMES:
    sub = [s for s in scenes_out if s['act'] == a]
    w(f"| {a} | {sub[0]['t_in']:.1f}–{sub[-1]['t_out']:.1f}s | {' / '.join(x['id'] for x in sub)} | "
      f"{sub[0]['music_phrase']} → {sub[-1]['music_phrase']} | {' → '.join(x['emotion'] for x in sub)} | "
      f"{sub[0]['name']} → {sub[-1]['name']} |")
w('')
w('**12 场节拍表**')
w('')
w('| 场次 | 名称 | 时间码 | 镜数 | 曲式 | 情绪 | 场景族 |')
w('|---|---|---|---|---|---|---|')
for s in scenes_out:
    w(f"| {s['id']} | {s['name']} | {s['t_in']:.1f}–{s['t_out']:.1f}s | {s['shots']} | "
      f"{s['music_phrase']} | {s['emotion']} | {s['scene_family']} |")
w('')
w('**情绪过山车**：繁华惊艳(01) → 轻快(02–05) → 苍茫(06) → 凝视(07–16) → 沉底(18) '
  '→ **亮起(19)** → 爆发(20–30) → 热闹暖(31–38) → 冷与悬(39–46) → 静与蓄力(47–53) '
  '→ 起势(54–60) → **最亮(61)** → 快切碎片(69–76) → 群像高点(84) → 留白点题(90)。')
w('')
w('**爆点节点**')
w('')
w('| 时刻 | 节点 | 设计 |')
w('|---|---|---|')
w('| 0.0s | 开场钩子 | 满屏繁华古装街市 + 红衣主角回身一眼 +「张真人」台词采样，3 秒给足世界观 |')
w('| 13.9s | 红袖擦镜 | 原片标志性遮挡式转场，硬切换段落（全片共 3 次，形成系列记忆点） |')
w('| 24.5s | 第一次亮起 | 破晓金光穿林，画面第一次真正有高光 |')
w('| 38.8s | 第一遍收束闪切 | 0.2 秒背影闪切，把第一遍切走、勾第二遍 |')
w('| 39.0s | 第二遍钩子 | 十二人金殿夜宴满堂群像，换场景不换语法 |')
w('| 78.0s | 全片最亮点 | 云海破晓万道金光，亮度/高光占比峰值 |')
w('| 108.1s | 群像最高点 | 八位侠客全员并肩 + 满场士卒人群 |')
w('| 116.8s | 落款 | 「世人皆有武侠梦」压在 3.2 秒留白长镜上 |')
w('')
w('---')
w('')
w('## 三、人物设定册')
w('')
w('| 角色 | 造型锚点（不复刻演员真脸） | 本片功能 / 弧线 | 标志性动作 | FL2VA 首帧 |')
w('|---|---|---|---|---|')
role_func = {
 'dongfang':('压场与收束：开场一眼定江湖，刀锋镜里再露傲气，夜宴掷杯起身','回身一眼 / 刀锋切入画外'),
 'huangrong':('暖与俏皮：雪林腾跃、夜宴斟酒，三遍里笑意从「收住」到「没收住」','腾跃回眸 / 执壶斟酒'),
 'xiaolongnv':('冷与疏离：窗棂侧脸、花树接花、竹林交手，承担「错过」主线','抬手接落花 / 双臂相交'),
 'zhangsanfeng':('锚住「张真人」台词采样；道观晨光与拂尘一挥是全片唯一「气势文戏」','眉眼微抬 / 拂尘一挥'),
 'yangguo':('忧郁主线：眼神 → 破晓抬手 → 晨光收剑，三遍走完「寻觅→不悔」','抬手挡光 / 回身收剑'),
 'linghuchong':('洒脱与醉意：递酒葫芦、醉剑挑灯，三次递葫芦笑意逐次展开','醉步旋身 / 剑挑灯笼'),
 'qiaofeng':('爆发力：三推掌，尘雾从一片 → 一排旗幡 → 一道亮墙','沉肩推掌 / 纵身跃起'),
 'guojing':('笃定向前：三次拨开花火，从半步到整一步','伸手拨枝 / 目光向前'),
}
for k, v in ROLES.items():
    if k == 'none':
        continue
    w(f"| {v[0]} | {v[1]} | {role_func[k][0]} | {role_func[k][1]} | `{v[2]}` |")
w('')
w('**关系图谱**：不以剧情关系推进，以歌词情绪把八人串成江湖群像 —— 杨过×小龙女承担错过与沉睡，'
  '黄蓉×东方不败承担暖与傲，乔峰×令狐冲×郭靖承担动作爆发，张三丰承担台词采样锚点。')
w('**人物一致性**：有首帧的角色镜走 `FL2VA` 锁造型；群像/空镜/器物镜走 `T2VA`，'
  '靠服装关键词与全片固定风格锚点维持同片感，不强行锁脸。')
w('')
w('---')
w('')
w('## 四、分镜表（90 镜，时间码精确到 0.1 秒）')
w('')
w('> 景别缩写：大全景 / 群像 / 中景 / 近景 / 特写 / 极特写 / 转场 / 空镜。'
  '冷暖：gold 暖金 · warm 暖 · cold 冷 · clash 冷暖对撞。'
  '字幕列中「歌词」为书法体歌词字幕，「字卡」为覆盖该镜的名句大字。')
w('')
for sc in scenes_out:
    sub = [s for s in shots if s['scene'] == sc['id']]
    w(f"### {sc['id']}　{sc['name']}　{sc['t_in']:.1f}–{sc['t_out']:.1f}s")
    w('')
    w(f"曲式：{sc['music_phrase']}｜情绪：{sc['emotion']}｜场景族：{sc['scene_family']}｜{len(sub)} 镜")
    w('')
    w('| 镜 | 时间码 | 时长 | 景别 | 冷暖 | 角色 | 画面（动作进行中的一个瞬间） | 镜头运动 | 字幕 | 生成 |')
    w('|---|---|---|---|---|---|---|---|---|---|')
    for s in sub:
        sub_txt = s['card'] if s['card'] else f"歌词「{s['lyric']}」"
        w(f"| {s['id']} | {s['t_in']:.1f}–{s['t_out']:.1f}s | {s['dur']:.1f}s | {s['kind']} | "
          f"{s['palette']} | {s['role_name']} | {s['action']} | {s['camera']} | {sub_txt} | {s['mode']} |")
    w('')
w('---')
w('')
w('## 五、画面提示词（中英对照，90 镜全量）')
w('')
w(f'**适配工具**：MiniMax H3 `FL2VA` / `T2VA`（也可投 CogVideoX 类文生视频）；'
  f'**画幅**：{ASPECT}。')
w('')
w('**全片固定风格锚点（不逐镜更换）**：')
w('')
w('```text')
w(STYLE)
w('```')
w('')
w('**统一负面词**：')
w('')
w('```text')
w(NEG)
w('```')
w('')
w('**统一画质后缀**：`' + QUALITY + '`。')
w('')
w('> 下方每镜给出「中文提示词（主体→动作→场景载体→光线→镜头→风格→画质→负面词）」与'
  '「English prompt 核心句」。**完整可提交英文串 = English 核心句 + 风格锚点 + 画质后缀 + negative: 统一负面词 + 该镜专属风险词**，'
  '已逐条拼好存于 `templates/fengyunjue_v6_120s_shots.json` 的 `prompt` 字段，可直接喂给 ComfyUI 批量脚本。')
w('')
for sc in scenes_out:
    sub = [s for s in shots if s['scene'] == sc['id']]
    w(f"### {sc['id']}　{sc['name']}（镜 {sub[0]['id']}–{sub[-1]['id']}）")
    w('')
    for s in sub:
        w(f"**镜 {s['id']}　{s['t_in']:.1f}–{s['t_out']:.1f}s　{s['kind']} / {s['palette']} / {s['role_name']} / {s['mode']}"
          + (f" / 首帧 `{s['first_frame']}`" if s['first_frame'] else '') + '**')
        w('')
        w(f"- 中文：{s['zh_prompt']}")
        w(f"- English：{s['prompt']}")
        w('')
w('---')
w('')
w('## 六、配音文案、字幕与情绪/节奏标注')
w('')
w('本片为 MV 形态，**不设连续旁白**，声音层由「演唱 + 台词采样 + 名句字卡」构成：')
w('')
w('| 时间码 | 声音/字幕层 | 文本 | 情绪 / 节奏标注 |')
w('|---|---|---|---|')
w('| 00:00.0 | 台词采样（原音轨） | 你们怎么可以对张真人这么无礼？ | 骤起、压场；与满屏街市同帧落下 |')
w('| 00:00.0–01:56.8 | 演唱/歌词字幕 | 《风云决》三遍，逐镜一句书法体歌词字幕 | 一句一镜，字幕入出随硬切，不做淡入淡出 |')
for i, txt in CARDS.items():
    if i == 1:
        continue
    s = shots[i - 1]
    tag = '片尾落款' if i == 90 else '名句字卡'
    mood = ('收束、留白，字幕缓缓浮起' if i == 90 else
            '字卡停留 1 镜，书法体大字，压在画面下三分之一' )
    w(f"| {int(s['t_in']//60):02d}:{s['t_in']%60:04.1f} | {tag} | {txt.replace('（名句字卡）','').replace('（片尾落款）','')} | {mood} |")
w('')
w('**名句/台词清单（8 条）**：`你们怎么可以对张真人这么无礼？` / `侠之大者，为国为民` / '
  '`他强由他强，清风拂山冈` / `飞雪连天射白鹿，笑书神侠倚碧鸳` / `问世间情为何物，直教人生死相许` / '
  '`虽千万人吾往矣` / `教单于折箭，五湖四海，共饮此杯` / `世人皆有武侠梦`。')
w('')
w('**逐场节奏标注**：')
w('')
w('| 场次 | 节奏 | 情绪标注 |')
w('|---|---|---|')
pace = ['慢起→快切','中速、景别跳幅加大','长镜沉底→骤亮','碎片快切（0.6–1.5s）',
        '中速、暖、人多','慢、悬、极特写密集','最静、蓄力','逐渐加速','开阔、最亮','最快、纯动作碎片',
        '加速到高点','骤停、留白']
for sc, p in zip(scenes_out, pace):
    w(f"| {sc['id']} {sc['name']} | {p} | {sc['emotion']} |")
w('')
w('---')
w('')
w('## 七、音画对位与后期')
w('')
w('1. **配乐铺法**：《风云决》原声 46.48s（用户提供的参考音轨，尾部为录屏循环需裁掉）。'
  '本片按「原片实测 30 镜 / 39.0s」为一个乐句循环单位，循环 3 遍 = 117.0s，'
  '末镜 3.2s 走尾奏器乐 + 末尾 2s 淡出，合计 120.0s。切点时刻直接取 `dur` 累加值，天然对齐鼓点，不另做鼓点检测。')
w('2. **卡点**：90 个切点全部落在实测节拍上；每遍的第 1 镜（01/31/61）是 3.7s 长钩，'
  '其后 0.6–2.2s 快切；三次「红袖擦镜」（镜 11 / 60 / 71，13.9s / 77.8s / 91.9s）承担段落转场。')
w('3. **字幕层**：歌词字幕按 `lyric` 字段上书法体，一句一镜；名句字卡按 `cards` 覆盖该镜歌词字幕；'
  '片尾落款压在镜 90。**字幕是后期层，不写进生成提示词**（负面词已含 `text, watermark, logo`）。')
w('4. **拼接**：每镜 4s 生成 → `concat.sh` 硬切裁到表中 `dur`，无叠化；收集时取编号最大版本（避开探针 `_00001_`）。')
w('5. **调色**：后期提亮中间调、压回过饱和、加轻颗粒，向原片 105.6 亮度 / 0.26 暗部 / 0.09 高光 / 75 饱和靠拢；'
  '调色只能救回一部分，**构图密度与高光源必须在生成阶段由提示词解决**。')
w('6. **验收基线**：出片后按 `tools/compare_reference.py` + `quant_reference.py` 复测 6 项指标，'
  '与原片均值并排；先出 3 个「原片语法」探针镜（01 繁华街市 / 61 万道金光 / 84 八侠集结）'
  '并排验过再批量 90 镜。')
w('')
w('---')
w('')
w('## 八、自检交付')
w('')
w('- 视频概述含标题 / 时长 / 风格 / 受众 / 平台 ✅')
w('- 分镜表 90 镜，时间码精确到 0.1s，含画面目的、景别、镜头运动、时长、冷暖、字幕、生成方式 ✅')
w(f'- 画面提示词中英对照 90 条，标注工具（MiniMax H3 FL2VA/T2VA）与画幅 {ASPECT} ✅')
w('- 配音/字幕层完整：演唱、台词采样、6 条名句字卡、片尾落款、逐场情绪与节奏标注 ✅')
w('- 提示词全部原创撰写，按「主体→动作→场景载体→光线→镜头→风格→画质→负面词」编译 ✅')
w('- 90 镜时长合计 **120.0s**，切点沿用原片实测节拍 ✅')
w('- 时长匹配平台规范：抖音/视频号 30s–3min、B站 长短视频均可 ✅')
w('')
w('**发布前请复核**：金庸名句与影视造型锚点的引用来源、台词采样的版权归属、'
  '书法体字幕字体授权；本片只做造型致敬，不复刻演员真脸，不使用影视原片画面。')
w('')
w('**状态**：本轮只交付脚本与提示词，未提交媒体生成、未改服务器账本、未动 V4 批量。')
w('')
OUT_DOC.write_text('\n'.join(L), encoding='utf-8')
print(f'OK shots={len(shots)} total={t:.1f}s scenes={len(scenes_out)}')
print(f'  {OUT_JSON} ({OUT_JSON.stat().st_size} bytes)')
print(f'  {OUT_DOC} ({OUT_DOC.stat().st_size} bytes)')
