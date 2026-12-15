#!/usr/bin/env python3
"""《风云决·群侠》V5 完整剧本：30 镜结构化单一数据源。

对齐两份专家方法论：
- AI短剧剧本专家：选题策划 / 人物设定 / 三幕架构 / 逐镜剧本（场景头·行动·台词·镜头建议）
- AI 视频提示词工程：主体 → 动作 → 场景载体 → 光线与色彩 → 镜头与运镜 → 风格 → 画质 → 负面词

画幅 2.1:1（1536x720），continuity profile，每镜 4s 生成后硬切裁到目标时长。
关键修正（相对 V4）：删掉 30 镜共用的「暖灯笼×青蓝夜+柔焦+雾」前缀，
每镜独立主光/逆光/高光源；三层构图；景别跳幅；动作进行中；降饱和分冷暖。
"""
from __future__ import annotations
import json

SONG = '任贤齐《风云决》(2009)'
CUT_SOURCE = 'tools/detect_shots.py 从原片 231 帧(0.2s)实测的 29 个切点 / 30 镜'

# 系列固定风格锚点（全片一致，不逐镜换）
STYLE = ('A cinematic live-action frame from a 1990s Hong Kong Jin Yong wuxia '
         'television/film adaptation; shot on 35mm film with subtle grain and gentle '
         'halation on highlights; photorealistic period costume with real fabric weight '
         'and visible embroidery; muted naturalistic film color grading; '
         'widescreen 2.1:1 framing')
NEG = ('deformed hands, extra limbs, flicker, morphing face, plastic AI skin, game CG, '
       'anime, ink-wash painting, text, watermark, logo, oversaturated teal-orange '
       'grading, flat even lighting, empty blurred background, static posed portrait')

ROLES = {
    'dongfang':   ('东方不败', '红衣金绣、雌雄莫辨、傲气', 'dongfang_v4.jpg'),
    'huangrong':  ('黄蓉', '双丫髻、浅绿白衫、俏皮', 'huangrong_v4.jpg'),
    'xiaolongnv': ('小龙女', '白衣玉簪、清冷疏离', 'xiaolongnv_v4.jpg'),
    'zhangsanfeng':('张三丰', '道髻木簪、白须灰蓝道袍', 'zhangsanfeng_v4.jpg'),
    'yangguo':    ('杨过', '长发半束、灰袍空袖、忧郁', 'yangguo_v4.jpg'),
    'linghuchong':('令狐冲', '青衫酒葫芦、洒脱不羁', 'linghuchong_v4.jpg'),
    'qiaofeng':   ('乔峰', '毛领深袍、粗犷豪迈', 'qiaofeng_v4.jpg'),
    'guojing':    ('郭靖', '褐蓝粗袍、敦厚木讷', 'guojing_v4.jpg'),
    'none':       ('群像/空镜', '不锁脸，T2VA 自由生成', None),
}

# 每镜：id, t_in, dur, role, kind(景别), palette, lyric, subtitle,
#       scene(场景头), action(人物行动/心理), camera(镜头建议), light(光线与色彩), prompt
S = [
dict(id='01', t=0.0, dur=3.7, role='dongfang', kind='大全景', palette='gold',
 lyric='风往哪里吹', subtitle='（开场台词采样）你们怎么可以对张真人这么无礼？',
 scene='夜·江南繁华街市·人声鼎沸、灯笼如昼',
 action='东方不败红衣金绣立于牌楼台阶，背对满街人潮缓缓回身，一眼扫过镜头；'
        '身后挑担商贩、执扇看客、执灯侍女、茶楼栏杆上的围观者尽数入画。'
        '「前3秒钩子」：以最繁华的江湖世界压住主角登场。',
 camera='大全景起，缓慢推近至中近景；前景挑担商贩与灯笼串遮挡，中景主角，'
        '背景纵深三层屋檐与人群；低机位略仰。',
 light='成排灯笼与金殿烛火作主光，暖金高光占比高，逆光勾出红衣金边，'
       '暗部仅压在屋檐下，保留亮起来的瞬间。',
 prompt='The crimson-and-gold robed androgynous master stands on the steps of a carved paifang gate '
        'and turns back to look straight into camera, gold embroidery and loose hair lifting in the wind; '
        'a bustling night market street packed with lantern stalls, tea-house balconies, vendors with '
        'carrying poles, fan-holding onlookers and lantern-bearing maids, deep recession of three '
        'tiled rooflines; rows of amber lanterns and candlelight as the key light, strong golden rim '
        'light on the robe, dark only under the eaves, a genuinely bright highlight; '
        'wide establishing shot slowly pushing to medium close, foreground lantern strings and a '
        'passing vendor partially occluding frame, low slightly upward angle, 2.1:1 widescreen; ' + STYLE +
        '; high detail skin and fabric, natural film contrast; negative: ' + NEG + ', no crowd-free void'),

dict(id='02', t=3.7, dur=1.2, role='huangrong', kind='中景', palette='clash',
 lyric='吹到海角天涯之巅', subtitle='',
 scene='雪后松林·清晨·寒气与一束低斜日',
 action='黄蓉双丫髻浅绿白衫披猩红斗篷，在雪枝间腾跃转身，回眸一笑，'
        '斗篷与发辫甩出弧线；动作定格在腾跃顶点。',
 camera='中景低机位，横向跟移一小段；前景雪枝划过，中景人物，背景松林纵深。',
 light='冷蓝雪光为底，一道低斜暖阳作逆光穿透雪雾，冷暖相撞但不过饱和。',
 prompt='The twin-bun young heroine in pale green-white robes and a crimson travelling cape '
        'leaps and twists between snow-laden pine branches, caught at the apex of the rise, '
        'turning to smile back over one shoulder, cape and braid sweeping an arc; '
        'a snowy pine grove at dawn with drifting snow mist and visible branch depth; '
        'cold blue snow-light as ambient, one low warm sunbeam as backlight cutting through the mist; '
        'medium low-angle shot with a short lateral tracking move, foreground snow branch crossing frame; ' + STYLE +
        '; crisp fabric and skin detail, restrained contrast; negative: ' + NEG + ', no static standing pose'),

dict(id='03', t=4.9, dur=1.0, role='none', kind='中景', palette='cold',
 lyric='云往哪里飞', subtitle='',
 scene='雪山隘口·风雪·天地苍茫',
 action='杨过灰袍空袖与小龙女白衣在飘雪中擦身交错，衣袖相拂，二人皆不停步；'
        '「错过」是本片第一段情绪低谷。',
 camera='中景近乎静止，仅一次极轻的横移；前景飞雪，背景远山与一线天光。',
 light='冷白天光，雪地反光提亮中间调，无暖色，暗部只留在人物衣褶。',
 prompt='Yang Guo in charcoal grey with an empty right sleeve and Xiao Long Nu in pure white '
        'cross past each other in falling snow, sleeves brushing, neither stopping, both faces '
        'averted; a windswept mountain pass under heavy snow with distant ridgelines and a thin '
        'band of sky; cold neutral daylight with snow-ground bounce lifting the midtones, no warm '
        'fill, shadows only inside robe folds; static medium shot with one almost imperceptible '
        'lateral drift, foreground snowflakes, deep background; ' + STYLE +
        '; natural film contrast; negative: ' + NEG + ', no embrace, no eye contact'),

dict(id='04', t=5.9, dur=0.8, role='none', kind='中景', palette='cold',
 lyric='飞过千山万水之边', subtitle='',
 scene='雪林深处·枝影交错',
 action='乔峰毛领深袍自雪枝间纵身跃起，斗篷炸开，抓在上升顶点；'
        '动作碎片，0.8 秒硬切。',
 camera='中景低角度仰拍，静止；前景断枝，背景雪雾与树冠。',
 light='冷调顶光穿过枝隙，雪粉被光打亮形成细小高光点。',
 prompt='Qiao Feng in fur-trimmed dark warrior robes leaps upward through snow-laden branches, '
        'cloak snapping open, captured at the apex of the rise, one fist drawn back; '
        'deep snowy forest with interlacing bare branches and hanging snow spray; '
        'cool overhead daylight filtering through the canopy, snow particles catching light as '
        'small bright specks; static medium low-angle shot, foreground broken branch, background '
        'snow mist and treetops; ' + STYLE + '; sharp motion detail; negative: ' + NEG + ', no landing'),

dict(id='05', t=6.7, dur=1.4, role='none', kind='中景', palette='gold',
 lyric='茫茫人海中', subtitle='',
 scene='金殿长廊·烛火通明·人影幢幢',
 action='两名侠客在半空交错，一袖横扫过画，背景长廊两侧站满执灯侍从与观礼人群；'
        '「人海」落在画面里，不靠台词。',
 camera='中景，一次缓慢横移；前景烛台与帷幔，中景交错二人，背景纵深长廊与人群。',
 light='金色烛火为主光，长廊尽头一片亮起的暖光作高光源，中段保留明暗过渡。',
 prompt='Two robed figures cross in mid-air above a palace corridor, one sleeve sweeping across '
        'frame, robes flaring; a gilded lantern corridor lined with candle stands, draperies, '
        'lantern-bearing attendants and a crowd of onlookers receding into depth; '
        'golden candlelight as key, a bright glowing far end of the corridor as the highlight '
        'source, graded midtone transition; medium shot with one slow lateral drift, foreground '
        'candelabrum and drapery; ' + STYLE + '; natural film contrast; negative: ' + NEG + ', no empty corridor'),

dict(id='06', t=8.1, dur=2.0, role='none', kind='大全景', palette='cold',
 lyric='何处是停歇', subtitle='',
 scene='云海之巅·破晓·万籁俱寂',
 action='云海翻涌，屋檐一角与独立人影压在画面下三分之一，'
        '一叶扁舟/一只苍鹰掠过；全片「呼吸镜」，情绪降到最低。',
 camera='大全景静止，缓慢极轻的下降；前景云絮，中景屋檐，背景远山与天光。',
 light='冷白破晓天光，云顶被照亮形成大面积柔和高光，无暖色。',
 prompt='A sea of clouds rolls beneath a tiled roof corner with one small solitary figure standing '
        'at its edge, a single hawk gliding across the far sky; vast mountain cloudscape at dawn '
        'with layered ridgelines; cold white dawn light illuminating the cloud tops into a broad '
        'soft highlight, no warm fill, deep but not crushed shadow under the eaves; '
        'static extreme wide shot with an almost imperceptible downward drift, foreground cloud '
        'wisps, roof in the lower third, distant sky; ' + STYLE + '; airy film contrast; '
        'negative: ' + NEG + ', no crowd, no close-up'),

dict(id='07', t=10.1, dur=0.8, role='yangguo', kind='极特写', palette='warm',
 lyric='究竟为了谁', subtitle='',
 scene='夜·烛火旁·静',
 action='杨过一只眼与半张脸的极特写，眼神从远处收回直视镜头，'
        '一缕发丝被烛火映亮；「为谁」落在眼神上。',
 camera='极特写，静止；前景一缕发丝虚化遮挡，背景完全暗下去只余一点烛晕。',
 light='单侧烛火作唯一主光，眼下与颧骨有明确高光，另一半脸沉入暗部但保留层次。',
 prompt='An extreme close-up of one eye and half the face of the melancholy long-haired swordsman '
        'in charcoal grey, his gaze returning from far away to look straight into camera, one loose '
        'hair strand lit by candle flame; a dim candlelit interior at night; single candle as the '
        'only key light from one side, a crisp highlight on cheekbone and lower eyelid, the other '
        'half of the face falling into detailed shadow; static extreme close-up, foreground '
        'defocused hair strand partially occluding, background falling to near-black with one '
        'soft candle halo; ' + STYLE + '; visible pores and fine skin texture; negative: ' + NEG +
        ', no full face portrait'),

dict(id='08', t=10.9, dur=1.0, role='linghuchong', kind='中景', palette='warm',
 lyric='为谁在留恋', subtitle='',
 scene='夜街酒肆·灯笼与幌子',
 action='令狐冲青衫斜倚酒肆栏边，抬手把酒葫芦递向镜头，笑意将起未起；'
        '背景有掌柜、食客与挑灯路人。',
 camera='中景，轻推；前景酒幌与灯笼，中景人物，背景酒肆内景与人群。',
 light='暖灯笼为主光，酒肆内一盏亮灯作高光源，暗部在檐下。',
 prompt='The carefree wandering swordsman in faded blue-green robes leans against a tavern '
        'railing and lifts a wine gourd toward camera, a roguish smile just beginning; '
        'a night street tavern with lanterns, cloth signboards, an innkeeper, seated diners and '
        'lantern-carrying passers-by; warm lantern key light with one bright interior lamp as the '
        'highlight source, shadow under the eaves; medium shot with a gentle push in, foreground '
        'tavern banner and lantern, background tavern interior and crowd; ' + STYLE +
        '; natural film contrast; negative: ' + NEG + ', no isolated portrait'),

dict(id='09', t=11.9, dur=1.0, role='xiaolongnv', kind='特写', palette='warm',
 lyric='为谁在留恋', subtitle='',
 scene='夜·窗棂旁·薄纱',
 action='小龙女白衣玉簪，侧脸贴近窗棂，睫毛微动，眼神疏离；'
        '与前镜的「笑」形成冷暖情绪对切。',
 camera='特写，静止；前景薄纱虚化，中景侧脸，背景窗外一点灯笼光斑。',
 light='窗外灯笼作侧逆光，勾出鬓发与耳廓高光，面部中间调柔和。',
 prompt='The ethereal white-robed swordswoman with a jade hairpin holds her profile close to a '
        'latticed window, lashes moving faintly, gaze detached; a night chamber with gauze curtain '
        'and one distant lantern bokeh beyond the window; lantern light from outside as side '
        'backlight rimming temple hair and ear, soft midtone on the face; static close-up, '
        'foreground defocused gauze, background single lantern bokeh; ' + STYLE +
        '; fine skin and hair detail; negative: ' + NEG + ', no frontal smile'),

dict(id='10', t=12.9, dur=1.0, role='none', kind='极特写', palette='warm',
 lyric='寻寻觅觅', subtitle='',
 scene='案头·烛下·静物',
 action='一只手拨开剑穗、抚过剑鞘上的旧刻痕，指尖停住；'
        '器物极特写，承接「寻觅」。',
 camera='极特写微距，静止；前景剑穗，中景手与鞘，背景虚化烛火。',
 light='低位烛火擦过金属与织物，剑鞘边缘一道细亮高光。',
 prompt='A hand pushes aside a sword tassel and traces an old carved mark on a scabbard, '
        'fingertips coming to rest; a candlelit desk with sword, tassel, worn leather and '
        'scattered papers; low candlelight raking across metal and fabric, one thin bright '
        'highlight along the scabbard edge; static macro extreme close-up, foreground tassel, '
        'background defocused candle flame; ' + STYLE + '; crisp material texture; '
        'negative: ' + NEG + ', no face, no extra fingers'),

dict(id='11', t=13.9, dur=1.4, role='none', kind='转场', palette='warm',
 lyric='人间', subtitle='',
 scene='转场·红袖擦镜',
 action='一大幅猩红衣袖自右向左横扫过整个画面，露出下一镜的雪白；'
        '原片标志性「红袖擦镜」转场，用来换段落。',
 camera='满画幅遮挡式转场，横向快速掠过；无景别，纯运动。',
 light='红袖被侧光照出织纹与金线高光，遮挡瞬间画面整体偏暖亮。',
 prompt='A vast crimson embroidered sleeve sweeps from right to left across the entire frame, '
        'wiping the image and revealing cold white snow beneath; a transitional wipe with no '
        'setting, only fabric in motion; side light catching gold thread and weave into a '
        'bright fabric highlight, warm and luminous during the wipe; full-frame occlusion wipe '
        'with fast lateral motion, 2.1:1 widescreen; ' + STYLE + '; crisp weave detail; '
        'negative: ' + NEG + ', no face, no static cloth'),

dict(id='12', t=15.3, dur=0.8, role='dongfang', kind='极特写', palette='cold',
 lyric='刀光', subtitle='',
 scene='雪夜·刃光一瞬',
 action='东方不败眼部与刀锋同框的极特写，刀锋自画外切入，'
        '寒光在瞳孔里一闪；0.8 秒硬切。',
 camera='极特写，静止；前景刀锋斜切画面，中景眼部，背景暗雪。',
 light='冷蓝刀光作唯一高光源，瞳仁一点反光，其余压暗。',
 prompt='An extreme close-up pairing one proud eye with a sword blade entering from off-frame, '
        'a cold glint reflecting in the pupil; a dark snowy night; cold blue blade-glint as the '
        'only highlight source with a tiny catchlight in the iris, everything else in detailed '
        'shadow; static extreme close-up, blade slicing diagonally across foreground, dark snow '
        'in background; ' + STYLE + '; sharp metal and skin detail; negative: ' + NEG +
        ', no full face, no warm lantern'),

dict(id='13', t=16.1, dur=1.4, role='none', kind='大全景', palette='cold',
 lyric='剑影', subtitle='',
 scene='雪原·远处交锋',
 action='雪原远处两道人影交错腾挪，剑气扫起雪雾；'
        '大全景把「剑影」交给空间而非特写。',
 camera='大全景高机位静止；前景雪丘，中景交锋二人，背景雪山与低云。',
 light='冷白天光，雪雾被逆光照亮成一片亮区，人物成剪影。',
 prompt='Two distant figures weave and clash on a vast snowfield, a sword sweep throwing up a '
        'cloud of snow mist; an open snow plain with drifts, distant mountains and low cloud; '
        'cold white daylight with backlit snow mist forming a bright zone, figures near-silhouette; '
        'static high-angle extreme wide shot, foreground snow ridge, background mountains; ' + STYLE +
        '; airy film contrast; negative: ' + NEG + ', no close-up'),

dict(id='14', t=17.5, dur=1.2, role='none', kind='空镜', palette='cold',
 lyric='人心', subtitle='',
 scene='雪后枝头·空镜',
 action='一枝积雪压弯、雪块坠落；全片第二个「呼吸镜」，静到极致。',
 camera='空镜中景静止；前景枝影，背景素白天空。',
 light='均匀冷白天光，雪面有细碎高光，低对比。',
 prompt='A snow-laden branch bends under its weight and a clump of snow falls away; '
        'a bare winter tree against a pale white sky; even cold daylight with tiny sparkling '
        'highlights on the snow surface, low contrast; static empty mid-shot, foreground branch '
        'shadow, plain sky background; ' + STYLE + '; quiet film contrast; '
        'negative: ' + NEG + ', no figure, no lantern'),

dict(id='15', t=18.7, dur=0.8, role='huangrong', kind='极特写', palette='warm',
 lyric='看似终点', subtitle='',
 scene='夜宴·斟酒',
 action='黄蓉执壶斟酒的双手与半张笑眼极特写，酒线落入杯中；'
        '「看似终点」的暖与俏皮。',
 camera='极特写，轻推；前景壶嘴与酒线，中景手与杯，背景暖光斑。',
 light='近处烛火作主光，酒面与杯沿有明确细小高光，暖但不过饱和。',
 prompt='A close extreme detail of the twin-bun heroine pouring wine, both hands, the wine '
        'stream falling into a cup, and half a smiling eye above; a night banquet table with '
        'bronze ewer, cups and warm bokeh beyond; nearby candlelight as key, crisp small '
        'highlights on the wine surface and cup rim, warm but not oversaturated; extreme close-up '
        'with a slight push in, foreground ewer spout and wine stream, background warm bokeh; ' + STYLE +
        '; crisp material and skin detail; negative: ' + NEG + ', no full face'),

dict(id='16', t=19.5, dur=0.8, role='huangrong', kind='特写', palette='gold',
 lyric='又回到起点', subtitle='',
 scene='夜宴·烛火回照',
 action='黄蓉抬眼，笑意收住，烛火在眸中一晃；与上镜成对切，情绪由暖转凝。',
 camera='特写静止；前景烛台虚化，中景面部，背景宴席人影。',
 light='成排烛火作主光并留出成片高光区，面部中间调明亮。',
 prompt='The twin-bun young heroine raises her eyes and the smile fades, candlelight flickering '
        'once in her pupils; a night banquet with rows of candles and indistinct diners behind; '
        'rows of candle flames as key with a bright highlight zone, luminous facial midtones; '
        'static close-up, defocused candelabrum in foreground, banquet figures in background; ' + STYLE +
        '; fine skin detail; negative: ' + NEG + ', no dark crushed face'),

dict(id='17', t=20.3, dur=2.0, role='xiaolongnv', kind='近景', palette='clash',
 lyric='在你怀里', subtitle='',
 scene='花树下·暮色',
 action='小龙女白衣立在花树下，抬手接住一片落花，身后有两位侍女与石阶纵深；'
        '冷暖交接处，情绪开始回暖。',
 camera='近景缓慢推近；前景花枝，中景人物，背景侍女、石阶与暮色天空。',
 light='暮色冷蓝天光为底，一侧暖灯作侧光，花瓣边缘被逆光点亮。',
 prompt='The white-robed swordswoman stands beneath a flowering tree and raises a hand to catch '
        'a falling petal, two maids and a receding stone stair behind her; a courtyard at dusk '
        'with blossom branches and open sky; cool blue twilight as ambient with one warm lantern '
        'as side key, backlight rimming petal edges; close shot slowly pushing in, foreground '
        'blossom branch, background maids, steps and dusk sky; ' + STYLE +
        '; natural film contrast; negative: ' + NEG + ', no isolated portrait'),

dict(id='18', t=22.3, dur=2.2, role='none', kind='中景', palette='cold',
 lyric='我沉睡到永远', subtitle='',
 scene='雪夜·发丝与呼吸',
 action='杨过与小龙女并肩侧影，发丝被风扬起，雪落在肩头；'
        '冷调长镜，情绪沉到最低点，为副歌蓄力。',
 camera='中景静止；前景雪丝，中景二人侧影，背景雪松与一点冷月。',
 light='冷月与雪反光，仅有极窄一道轮廓高光，整体低照度但保留层次。',
 prompt='Yang Guo and Xiao Long Nu stand side by side in profile, hair lifted by wind, snow '
        'settling on their shoulders; a snowy pine grove at night under a cold moon; '
        'moonlight and snow bounce with only one narrow rim highlight, low exposure but full '
        'shadow detail; static medium shot, foreground snow streaks, background pines and a '
        'small cold moon; ' + STYLE + '; restrained film contrast; negative: ' + NEG +
        ', no warm lantern, no frontal face'),

dict(id='19', t=24.5, dur=1.4, role='yangguo', kind='特写', palette='gold',
 lyric='命运的手', subtitle='',
 scene='破晓·金光穿林',
 action='杨过抬手挡住一道突然穿林的晨光，指缝间光斑散开；'
        '副歌起点，画面第一次真正「亮起来」。',
 camera='特写，轻推；前景手指与光斑，中景面部，背景林间光柱。',
 light='破晓金光作强逆光与高光源，光柱与尘粒可见，面部半明半暗。',
 prompt='The melancholy grey-robed swordsman raises a hand against a sudden shaft of dawn light '
        'breaking through trees, light scattering between his fingers; a forest at daybreak with '
        'visible god-rays and floating dust; strong golden dawn backlight as the highlight source, '
        'face half-lit half-shadowed; close shot with a gentle push in, foreground fingers and '
        'light specks, background forest light columns; ' + STYLE + '; bright natural film contrast; '
        'negative: ' + NEG + ', no flat even lighting'),

dict(id='20', t=25.9, dur=1.2, role='qiaofeng', kind='中景', palette='gold',
 lyric='推我向前', subtitle='',
 scene='晨光校场·尘土飞扬',
 action='乔峰沉肩推出一掌，掌风掀起地上尘土，衣袍与发髻前冲；'
        '动作进行中的爆发瞬间。',
 camera='中景低机位，短促前推；前景尘土，中景人物，背景校场旗幡与观者。',
 light='低角度晨光作侧逆光，尘粒被照成一片亮雾，人物有金边。',
 prompt='Qiao Feng in fur-trimmed dark robes drives a palm strike forward, the force lifting dust '
        'from the ground, robe and topknot surging with the motion; a morning drill ground with '
        'banners and onlookers; low-angle dawn light as side backlight turning dust into a bright '
        'glowing haze with a golden rim on the figure; medium low-angle shot with a short push in, '
        'foreground dust, background banners and spectators; ' + STYLE +
        '; sharp motion detail; negative: ' + NEG + ', no static stance'),

dict(id='21', t=27.1, dur=1.4, role='linghuchong', kind='中景', palette='clash',
 lyric='我随你而摇', subtitle='',
 scene='夜街·灯笼阵',
 action='令狐冲醉步旋身、剑尖挑落一盏灯笼，酒葫芦甩出弧线；'
        '背景是成排灯笼与四五个避让的路人。',
 camera='中景，跟随旋身的一次环绕；前景灯笼串，中景人物，背景街巷纵深与路人。',
 light='成排灯笼作大面积暖高光，冷蓝夜色压在巷道尽头，冷暖对撞但降饱和。',
 prompt='The wandering swordsman in blue-green robes staggers into a drunken spin, sword tip '
        'flipping down a hanging lantern, wine gourd swinging in an arc; a night street lined '
        'with lantern rows and four or five passers-by stepping aside; rows of lanterns as a broad '
        'warm highlight with cool blue night at the far end of the alley, muted clash; medium shot '
        'with one circling move following the spin, foreground lantern strings, background alley '
        'depth and figures; ' + STYLE + '; natural film contrast; negative: ' + NEG +
        ', no empty street'),

dict(id='22', t=28.6, dur=0.8, role='none', kind='近景', palette='cold',
 lyric='随你而飞', subtitle='',
 scene='塔檐·夜空',
 action='一只苍鹰自塔檐振翅掠出画面，檐角铜铃晃动；0.8 秒动作碎片。',
 camera='近景静止微仰；前景檐角与铜铃，中景苍鹰，背景夜空与星点。',
 light='冷月侧光，鹰翼边缘与铜铃有一道窄高光。',
 prompt='A hawk beats its wings and launches off a pagoda eave, a bronze bell on the corner '
        'swinging; a temple pagoda eave against a cold night sky with a few stars; cold moonlight '
        'from the side with one narrow highlight on the wing edge and the bell; static near shot '
        'tilted slightly up, foreground eave and bell, background night sky; ' + STYLE +
        '; crisp feather and metal detail; negative: ' + NEG + ', no human figure'),

dict(id='23', t=29.4, dur=0.8, role='none', kind='极特写', palette='warm',
 lyric='爱恨纠结', subtitle='',
 scene='夜·两相对视',
 action='一双眼与另一双眼在画面两侧对切的极特写，中间隔着虚化的灯火；'
        '「纠结」落在视线上。',
 camera='极特写静止；前景虚化灯焰，中景双眼，背景暗。',
 light='单盏灯作侧光，两处瞳孔各一点高光，其余层次压暗但可辨。',
 prompt='An extreme close-up holding one pair of eyes at each side of the frame, the two gazes '
        'locked across a defocused flame between them; a dim night interior; one lamp as side key '
        'with a small catchlight in each pupil, the rest in detailed shadow; static extreme '
        'close-up, foreground defocused flame, dark background; ' + STYLE +
        '; fine skin detail; negative: ' + NEG + ', no full faces'),

dict(id='24', t=30.1, dur=1.4, role='xiaolongnv', kind='近景', palette='warm',
 lyric='难分难解', subtitle='',
 scene='竹林·双人交手',
 action='小龙女白衣与蓝衣对手双臂相交、错步旋身，衣袖与竹叶同时翻卷；'
        '原片「双人推掌」的动作碎片。',
 camera='近景，短促横移；前景竹叶，中景双人，背景竹林纵深。',
 light='竹林间漏下的暖斜光作主光，叶隙有碎高光，背景冷绿压暗。',
 prompt='The white-robed swordswoman and a blue-robed opponent cross forearms and pivot past each '
        'other, sleeves and bamboo leaves curling together; a bamboo grove with deep layered stalks; '
        'warm slanted light filtering between stalks as key with scattered leaf-gap highlights, '
        'cool green shadow behind; close shot with a short lateral move, foreground bamboo leaves, '
        'background grove depth; ' + STYLE + '; sharp motion and fabric detail; '
        'negative: ' + NEG + ', no single figure'),

dict(id='25', t=31.6, dur=0.8, role='zhangsanfeng', kind='极特写', palette='cold',
 lyric='又何苦再缠绵', subtitle='（字幕可作）「你们怎么可以对张真人这么无礼？」',
 scene='道观·香烟缭绕',
 action='张三丰白须道髻的眉眼极特写，眼皮微抬，一缕香烟掠过；'
        '锚住原音轨「张真人」台词采样。',
 camera='极特写静止；前景香烟，中景眉眼，背景暗木梁。',
 light='一柱香前的冷白天光作侧光，白须与眉骨有细高光。',
 prompt='An extreme close-up of the white-bearded Taoist grandmaster, eyelids lifting slightly, '
        'one thread of incense smoke drifting across; a Taoist hall with dark timber beams and '
        'incense; cool pale daylight from one side with fine highlights on white beard and brow '
        'bone; static extreme close-up, foreground incense smoke, background dark beams; ' + STYLE +
        '; visible pores and hair texture; negative: ' + NEG + ', no full face portrait'),

dict(id='26', t=32.2, dur=1.0, role='none', kind='中景', palette='warm',
 lyric='等待了你', subtitle='',
 scene='长街·提灯等候',
 action='一位白衣女子提灯立于长街尽头回眸，街两侧有三三两两行人；'
        '「等待」落在空间纵深里。',
 camera='中景静止；前景灯笼与石板，中景人物，背景长街纵深、屋檐与行人。',
 light='手中提灯作近处主光与高光源，街尾一盏亮灯呼应，暗部在两侧屋檐。',
 prompt='A white-robed woman holding a lantern stands at the far end of a long stone street and '
        'glances back, a few travellers scattered along both sides; a long night street with '
        'tiled eaves, stone paving and receding depth; the hand lantern as near key and highlight '
        'source with one bright lamp answering at the street end, shadow under side eaves; '
        'static medium shot, foreground lantern and paving, background street depth and figures; ' + STYLE +
        '; natural film contrast; negative: ' + NEG + ', no empty street'),

dict(id='27', t=33.2, dur=1.8, role='none', kind='群像', palette='clash',
 lyric='誓言了我', subtitle='',
 scene='城楼前·群侠集结',
 action='五位装束各异的侠客并肩立于城楼台阶，衣袂被风掀起，'
        '身后是执旗士卒与围观人群；全片群像高点。',
 camera='群像全景，缓慢横移；前景旗角与尘土，中景五人，背景城楼与人群。',
 light='破晓暖光自侧面扫过，冷青城砖作背景，人物边缘有金边与成片高光。',
 prompt='Five distinctly costumed wuxia figures stand shoulder to shoulder on a city-gate stair, '
        'sleeves lifted by wind, banner-bearing guards and a crowd of onlookers behind them; '
        'a fortress gate at dawn with stone steps and banners; warm dawn light raking from the '
        'side against cool blue-grey brick, golden rims and a broad highlight across the group; '
        'group wide shot with a slow lateral move, foreground banner corner and dust, background '
        'gate and crowd; ' + STYLE + '; natural film contrast; negative: ' + NEG +
        ', fewer than five figures, no empty plaza'),

dict(id='28', t=35.0, dur=1.8, role='guojing', kind='近景', palette='warm',
 lyric='既然要追寻', subtitle='',
 scene='花火夜·伸手',
 action='郭靖褐蓝粗袍伸手拨开眼前纷落的花火/花枝，目光向前；'
        '前景大量火花形成明亮层次。',
 camera='近景，轻推；前景火花与花枝，中景人物，背景夜色人群。',
 light='花火作近处高光源，火星在脸侧形成细碎亮斑，暖但不糊。',
 prompt='The earnest ochre-and-blue robed young hero reaches out to push aside a shower of '
        'falling sparks and blossom branches, gaze fixed forward; a night gathering with sparks, '
        'blossom and indistinct crowd; nearby firework sparks as the highlight source forming '
        'fine bright specks beside the face, warm but crisp; close shot with a gentle push in, '
        'foreground sparks and branches, background night crowd; ' + STYLE +
        '; sharp detail; negative: ' + NEG + ', no blurred empty background'),

dict(id='29', t=36.8, dur=2.0, role='yangguo', kind='特写', palette='gold',
 lyric='又何必后悔', subtitle='',
 scene='晨光·回眸收束',
 action='杨过在破晓金光里回身收剑，空袖随势垂落，眼神终于定住；'
        '情绪收束，不悲不喜。',
 camera='特写，缓慢拉远一点；前景剑锋虚化，中景人物，背景大面积晨光与林影。',
 light='大面积破晓金光作逆光与高光源，发丝金边明显，中间调明亮。',
 prompt='The grey-robed swordsman with an empty right sleeve turns back and lowers his sword in '
        'dawn light, the empty sleeve falling with the motion, his gaze finally settling; '
        'a forest edge at daybreak with broad golden sky and tree shadows; broad dawn backlight '
        'as the highlight source with a clear golden hair rim and luminous midtones; close shot '
        'slowly easing back, defocused blade in foreground, bright sky and trees behind; ' + STYLE +
        '; bright natural film contrast; negative: ' + NEG + ', no dark crushed face'),

dict(id='30', t=38.8, dur=1.2, role='none', kind='近景', palette='warm',
 lyric='天上一天 地下万年', subtitle='（片尾落款）世人皆有武侠梦',
 scene='夜·灯火阑珊·收尾',
 action='两三位侠客背影并肩走向灯笼深处，镜头不动，人影渐小；'
        '留白收尾，落款字幕起。',
 camera='近景转固定中景；前景灯笼串，中景背影，背景长街与暖光尽头。',
 light='街道尽头成片灯笼作大面积暖高光，前景压暗成框，明暗收束。',
 prompt='Two or three robed figures walk away shoulder to shoulder into a receding corridor of '
        'lanterns, growing smaller while the camera stays still; a long lantern-lit night street '
        'with warm glowing far end; a mass of lanterns at the street end as a broad warm highlight, '
        'foreground darkened into a frame; static near-to-medium shot, foreground lantern strings, '
        'background street and warm glow; ' + STYLE + '; natural film contrast; '
        'negative: ' + NEG + ', no frontal face'),
]

# 三幕结构 / 爆点节点
ACTS = [
 ('第一幕·开局爆点', '0.0–3.7s', '镜 01',
  '前 3 秒黄金钩子：满屏繁华街市群像 + 红衣主角回身 + 「张真人」台词采样，把「江湖」一次给足。'),
 ('第二幕·群侠亮相与情绪下坠', '3.7–24.5s', '镜 02–18',
  '雪林腾跃 → 擦身错过 → 云海呼吸镜 → 极特写眼神/器物 → 红袖转场 → 冷调长镜；'
  '冷暖交替、景别剧烈跳幅，情绪一路沉到「我沉睡到永远」。'),
 ('第三幕·副歌高潮', '24.5–36.8s', '镜 19–29',
  '破晓金光第一次真正亮起 → 掌风、醉剑、鹰掠、双人交手 → 五人群像集结 → 回眸收束；'
  '动作碎片密集快切，每切踩《风云决》鼓点。'),
 ('收尾·留白', '36.8–40.1s', '镜 30',
  '背影走向灯笼深处，落款「世人皆有武侠梦」，不解释、不反转，留余味。'),
]

HOOKS = [
 ('0.0s', '开场钩子', '最繁华的江湖街市 + 主角回身一眼，3 秒内给出世界观与主角'),
 ('6.7s', '「茫茫人海中」', '金殿长廊人群满画，歌词落在画面而不是字幕'),
 ('13.9s', '红袖擦镜', '原片标志性转场，硬切换段落，制造一次视觉刷新'),
 ('24.5s', '副歌爆点', '破晓金光穿林，全片第一次真正「亮起来」，情绪反转'),
 ('33.2s', '群像高点', '五位侠客并肩 + 城楼人群，兑现用户要的「群像」'),
 ('38.8s', '落款', '「世人皆有武侠梦」点题，对应原视频文案'),
]


def build():
    # 原片 29 个实测切点（tools/detect_shots.py），严格作为节拍表；
    # 不沿用 V4 lyric_map 的累计时长（那边因把短镜拉长产生了 0.1s 漂移）。
    cuts = [3.7, 4.9, 5.9, 6.7, 8.1, 10.1, 10.9, 11.9, 12.9, 13.9,
            15.3, 16.1, 17.5, 18.7, 19.5, 20.3, 22.3, 24.5, 25.9, 27.1,
            28.6, 29.4, 30.1, 31.6, 32.2, 33.2, 35.0, 36.8, 38.8]
    bounds = [0.0] + cuts + [39.0]
    assert len(bounds) == 31
    shots = []
    for i, s in enumerate(S):
        d = dict(s)
        d['t'] = bounds[i]
        d['dur'] = round(bounds[i+1] - bounds[i], 2)
        d['t_out'] = bounds[i+1]
        role_key = s['role']
        d['role_name'], d['role_look'], d['first_image'] = ROLES[role_key]
        d['mode'] = 'FL2VA' if d['first_image'] else 'T2VA'
        d['song'] = SONG
        d['negative'] = NEG
        shots.append(d)
    assert len(shots) == 30
    assert abs(sum(x['dur'] for x in shots) - 39.0) < 0.01
    assert all(abs(shots[i]['t_out'] - shots[i+1]['t']) < 0.001 for i in range(29))
    return dict(
        title='《风云决·群侠》', song=SONG, cut_source=CUT_SOURCE,
        aspect='2.1:1', resolution='1536x720', total_sec=39.0, shots=shots,
        style_anchor=STYLE, negative=NEG, acts=ACTS, hooks=HOOKS,
        roles={k: {'name': v[0], 'look': v[1], 'first_image': v[2]} for k, v in ROLES.items()},
    )


if __name__ == '__main__':
    import sys
    d = build()
    out = sys.argv[1] if len(sys.argv) > 1 else 'templates/fengyunjue_v5_shots.json'
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(d, f, ensure_ascii=False, indent=2)
    print(f'wrote {out}: {len(d["shots"])} shots, {d["total_sec"]}s, '
          f'{sum(1 for s in d["shots"] if s["mode"]=="FL2VA")} FL2VA')
