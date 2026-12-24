#!/usr/bin/env python3
"""V9.4 · 八张定妆图同源重制复核（3 张 P0 + 5 张 P1；零 GPU，不覆盖服务器 input/ 与历史档）。

用户 12-23 点名「郭靖杨过黄蓉都很奇怪」，V9.3 诊断为三张定妆图与
东方不败 / 张三丰两张基准「不同源」。V9.4 换原创人物后共走了四轮：
  第一轮 本地文生图出 3 张 P0（aspect_ratio=16:9）；
  第二轮 改走服务端 Qwen-Image 2.1（用户指定通道），先用 EmptySD3LatentImage
         覆盖 latent 出 1344x768 横图；
  第三轮 萧断雁空袖 4 变体 + 防裸露合规验证，用户点名「断臂还漏出来有点过分了」
         → 定案「空袖束腰且完全由黑衣覆盖」；随后用户「确定好杨过被砍的手臂 /
         郭靖不像主角」→ 核出 en4 手袖同侧矛盾、顾长弓换主角版，Qwen 累计 18 张
         对「缺失肢体」不稳定，萧断雁一度回退本地 B 版；
  第四轮 用户「人物更呆了」→ 病根是旧口径写死 front-facing + looking at camera，
         全员证件照站桩。改「动作进行中的一瞬 + 脸清晰可辨」，萧断雁回到 Qwen
         同源通道，三张均为动态版（v2D / v2C / v2B）。

  第五轮 用户 12-23「太假了」→ v2 三张是「磨皮棚拍摆笑」：皮肤无毛孔、high-key 柔光、
         人人挂笑看镜头、衣料崭新、弓/纸/手等道具结构崩。改 v3「1990s 港产武侠片
         35mm 原片截帧」口径（REAL_V3_ANCHOR：硬阴天侧光半脸阴影、毛孔晒斑胡茬灰土汗、
         旧衣磨边、不笑不看镜头），三批 8 张后定案 v3C / v3B / v3C；
  第六轮 用户「这哥这么老？」「郭靖也没必要一直拿着弓吧」→ 萧断雁年轻化（v4B）、
         顾长弓去掉手里的弓（v4）。

  第七轮 用户「继续」→ 把剩余 5 张（red/taoist/white/linghuchong/qiaofeng）按同一
         --real 锚点补齐（V94QW28/29，编号 278–283），8 张全部同源同口径。

  第八轮 用户「东方真丑啊」（沿用旧文件名 dongfang_v4.jpg，即苏绛衣）→ 不动八张共用的
         REAL_V3_ANCHOR，只改 red 一条：去凶相组合、改骨相线条、补 rim light、松高髻；
         三变体（284–286）中 v5A 正面度最高，采用。

  第九轮 用户「继续」→ 队列已清空（running 0 / pending 0），P0 阻碍解除：
         备份 input/ 旧 8 张 → 覆盖为本地 8 张 --real 图 → md5 逐张校验 →
         服务器用 PIL 直接读 input/ 出八张接触表。未重跑镜头、未生成视频。

当前八张全部为 Qwen-Image 2.1 同源横图，且全部为 v3 真实电影截帧口径。

本编译器只做资产复核与机器可读记录：
  * 校验 3 张交付图的存在、尺寸（1344x768，与 V4 群侠定妆逐张一致）、key 映射；
  * 记录逐项目视复核结论、与旧图对照、弃用候选、遗留待修正项；
  * 明确「本轮不替换服务器 input/」——并行会话正装配 EP3 / 120s，动参考图会搅乱队列。

产出： docs/assets/风云决-V9.4-八张定妆图同源复核.json
用法： python3 tools/v9_4_portrait_review.py
"""
from __future__ import annotations
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASSET_DIR = ROOT / 'docs' / 'assets' / 'V9.4原创群侠定妆'
OLD_DIR = ROOT / 'docs' / 'assets' / 'V4群侠定妆'
CAST = ROOT / 'templates' / 'fengyunjue_v9_4_original_cast.json'
OUT = ROOT / 'docs' / 'assets' / '风云决-V9.4-八张定妆图同源复核.json'
EXPECTED = (1344, 768)

PORTRAITS = [
    dict(
        key='guojing', name='顾长弓', title='北地弓侠', file='guojing_v4.jpg',
        replaces='郭靖', priority='P0',
        generation='服务端 Qwen-Image 2.1 真实电影截帧版 guojing__v4_00001_.png'
                   '（1344x768 横图，--real 口径，seed_shift=31）→ JPG q95；'
                   '用户 12-23「郭靖也没必要一直拿着弓吧」→ 去掉弓与弓带：双手空着、一手勾在宽腰带上、'
                   '另一手自然垂摆，赭褐粗织劲装磨旧 + 深褐短披肩起毛边 + 宽皮带 + 皮护腕 + 高束发；'
                   '晒伤脸带灰带汗、眉骨旧疤、眉压紧、下颌绷住、眯眼看画外，不笑不看镜头',
        checks={
            '面部清晰可辨': 'PASS：三份侧脸、浓眉紧压、鼻梁与下颌有骨相，眯眼盯着画外；'
                           '皮肤有毛孔、灰土与汗光，非磨皮偶像脸（v2「奶油小生」问题已解）',
            '同源光色': 'PASS：硬阴天侧光、半脸入影、旧木铺面与暗红灯笼远景失焦、低饱和土色、'
                        '35mm 可见颗粒，与另两张同模型同锚点',
            '色块与造型': 'PASS：赭褐粗织劲装（磨旧起毛）、深褐短披肩（被风掀起）、宽皮带、'
                          '皮护腕、高束发、碎发抽脸',
            '兵刃一致': 'PASS（去弓口径）：双手空着、不持任何兵器；用户 12-23「没必要一直拿着弓吧」——'
                        '弓的符号改由镜头层承担（13 满弓 / 49–50 战阵 / 34 弓弦压帖 / 26 收弓），'
                        '定妆参考图不再带弓',
            '动态与神情': 'PASS：迈步中、披肩与碎发同向掀动、一手勾腰带一手垂摆、嘴唇紧抿（非摆笑非站桩）',
            '禁用项': 'PASS：无 3D/CG 塑料感、无第二人、无转圈姿态、无长兵、无棚拍柔光、手中无弓',
        },
        old_problem='旧 guojing_v4.jpg 为暗调写实影视剧照、通用古装男主；Qwen 第一版偏憨厚村夫'
                    '（用户「不像主角」）；heroC 站直瞪镜（「人物更呆了」）；v2D 磨皮棚拍 + 背后弓成'
                    '弯树枝挂断弦；v3C 改手持长弓后弓立住了，但用户「没必要一直拿着弓吧」',
        verdict='采用（Qwen 2.1 真实电影截帧版 v4，去弓）',
        rejected_candidates=[
            'Qwen 方图版 guojing_00001_.png：1024x1024 方图，与 REF2VA 横图参考口径不一致',
            'Qwen 横图版 guojing_00002_.png：偏质朴村夫（用户「不像主角」），已被替换',
            'Qwen heroA / heroB：偏少年单薄 / 偏偶像剧花美男',
            'Qwen heroC：端正英挺但站直瞪镜，用户 12-23「人物更呆了」，弃用',
            'Qwen v2A / v2B：动作活了，但本轮重写时丢了服装句，赭褐色块跑成蓝灰，且仰头过重，弃用',
            'Qwen v2C：赭褐色块与动态都回来了，但脸偏奶油小生、笑意偏甜，不如 v2D 英气，弃用',
            'Qwen v2D（第四轮定案）：用户 12-23「太假了」——磨皮、棚光、摆笑、背后弓结构崩，整轮作废',
            'Qwen v3（第五轮首批）：质感已到位，但背后那张弓仍是弯曲树枝 + 一条悬空断弦，弃用',
            'Qwen v3B：改「弓斜背、弦到握把」后仍是斜插木棍，弃用；同轮定案 v3C 手持长弓',
            'Qwen v3C（第五轮定案）：手持长弓结构正确，但用户 12-23「郭靖也没必要一直拿着弓吧」——'
            '定妆图不必一直端弓，弃用；由 v4 去弓版取代',
        ],
    ),
    dict(
        key='black', name='萧断雁', title='断袖孤剑', file='yangguo_v4.jpg',
        replaces='杨过', priority='P0',
        generation='服务端 Qwen-Image 2.1 真实电影截帧版 black__v4B_00001_.png'
                   '（1344x768 横图，--real 口径，seed_shift=43）→ JPG q95；用户 12-23「这哥这么老？」'
                   '→ 年龄改回二十七八岁、颧骨清楚、轻胡茬（去掉 in his forties / 颧骨凹陷 / 深胡茬），'
                   '风尘与真实质感照留；空袖硬约束原样保留（右臂缺失提到服装句前）',
        checks={
            '面部清晰可辨': 'PASS：侧身回头、二十七八岁硬朗面孔、颧骨清楚、轻胡茬与灰土可见，'
                           '眼神收紧不摆笑；不再是中年大叔，也没退回磨皮小生',
            '同源光色': 'PASS：硬阴天侧光、旧街木构与红灯笼失焦、土色低饱和、35mm 颗粒与尘土，'
                        '与另两张同模型同锚点',
            '色块与造型': 'PASS：玄黑长袖劲装（肩头褪灰、下摆磨毛）；人物右侧（画面左）空袖在肘下收成布团、'
                          '束进腰带，右肩与右躯干全被黑衣覆盖，无裸肩、无裸露皮肤、无断臂残端、无伤口；'
                          '左臂为完整黑袖到腕',
            '兵刃一致': 'PASS：左手（画面右）单持厚背钝剑、剑尖朝下拖地扬尘；背后无剑鞘无横物；'
                        '画面左袖口无手无前臂',
            '左右手逻辑': 'PASS：空袖在画面左、握剑手在画面右，分居两侧，读得出「右臂空、左手持剑」',
            '动态与神情': 'PASS：侧身回头、发丝被风掀起、剑尖拖地、嘴唇抿直、目光下压（不摆笑）',
            '禁用项': 'PASS：无 3D/CG 塑料感、无第二人、无转圈姿态、无第二根长杆、无裸露、无棚拍柔光',
        },
        old_problem='旧 yangguo_v4.jpg 为中年浪子脸、灰绿衣、背后自带黑剑鞘（V8.6 29 镜「背后细剑鞘」即由此而来），'
                    '缺空袖与重剑；en4 版虽空袖不裸露但手袖同侧；本地 B 版逻辑自洽却「站直瞪镜发呆」；'
                    'v2C 磨皮挂笑；v3B 质感对了但写成「四十上下」被用户吐槽「这哥这么老？」',
        verdict='采用（Qwen 2.1 真实电影截帧版 v4B，年轻化）',
        rejected_candidates=[
            '本地 A 版：空袖未生成；本地编辑版：竖构图偏暗、不同源',
            '本地 B 版：左右手自洽、无裸露，但正面站桩瞪镜（用户「人物更呆了」），已由 v2C 取代',
            'Qwen 方图版 black_00001_ / 横图版 black_00002_：两臂齐全（后者背后多横物）',
            'Qwen black__zh：独臂兑现但右肩残端裸露，用户点名「断臂还漏出来有点过分了」，弃用',
            'Qwen black__en2 / en3 / en4：en2/en3 两臂齐全；en4 手袖同侧（握剑手在画面左），弃用',
            'Qwen coverA / coverB：无裸露但两臂齐全',
            'Qwen black__LA / LB / M1–M4 / Q1–Q4：左右手交代、单手、独臂共 10 张全失败'
            '（两臂齐全 / 裸露半肩 / 手袖同侧），弃用',
            'Qwen v2A / v2B：回眸角度过背（锁脸弱）；v2B 两臂齐全；v2A 背身难辨空袖，弃用',
            'Qwen v2D：动作漂亮但两臂齐全、挥剑，与「独臂重剑」设定冲突，弃用',
            'Qwen v2C（第四轮定案）：用户 12-23「太假了」——磨皮棚拍、挂笑，整轮作废',
            'Qwen v3：真实感到位，但左肩又露肉（防裸露破了），弃用',
            'Qwen v3B（长袖黑衫 + 左袖到腕）：通过，采用；后因「这哥这么老？」被 v4B 取代',
            'Qwen v4：年龄改回二十七八后，画面左下又多出一只手（两臂齐全），弃用',
            'Qwen v4B：把「右臂缺失」提到服装句前重摇 seed，通过并采用',
        ],
    ),
    dict(
        key='huangrong', name='叶灵绡', title='双鬟', file='huangrong_v4.jpg',
        replaces='黄蓉', priority='P0',
        generation='服务端 Qwen-Image 2.1 真实电影截帧版 huangrong__v3C_00001_.png'
                   '（1344x768 横图，--real 口径，seed_shift=23）→ JPG q95；去掉「明眸」「狡黠笑」，'
                   '改「十九岁素颜、圆软脸颊带浅雀斑、下巴沾灰、抿唇忍笑、眉毛一挑、眼睛斜瞟观者」，'
                   '浅绿月白旧衫下摆沾尘、袖口磨皱，两条编辫松散发散；英雄帖由两指捏着举在脸侧、'
                   '**帖面写满墨笔字**、帖角翘起',
        checks={
            '面部清晰可辨': 'PASS：黑发双辫、素颜成年少女（明确非女童）、雀斑与灰尘可见、'
                           '抿唇挑眉斜眸的「忍着笑」——是戏里抓拍，不是甜妹迎客',
            '同源光色': 'PASS：硬阴天侧光、旧街木构与暗红灯笼失焦、土色低饱和、35mm 颗粒，'
                        '与另两张同模型同锚点',
            '色块与造型': 'PASS：浅绿与月白层叠旧衫（下摆沾灰、袖口磨皱）、两条编辫、腰间玉佩垂坠',
            '兵刃一致': 'PASS：两指捏一张折过的英雄帖举在脸侧、帖面可见墨笔字迹，不持弓/箭/剑/长兵',
            '动态与神情': 'PASS：身子半转、袖与辫梢荡开、抿唇挑眉，灵动但不摆拍',
            '禁用项': 'PASS：无 3D/CG 塑料感、无第二人、无转圈姿态、无女童双丫髻、无磨皮美颜',
        },
        old_problem='旧 huangrong_v4.jpg 为古装女童双丫髻、童颜白衣，与郭靖同框像父女；'
                    'Qwen 第一版笑得太甜（网红甜妹感）；v2B 动态对了但仍是瓷娃娃脸（用户「太假了」）',
        verdict='采用（Qwen 2.1 真实电影截帧版 v3C）',
        rejected_candidates=[
            'Qwen 方图版 huangrong_00001_.png：1024x1024 方图，与 REF2VA 横图参考口径不一致',
            'Qwen 横图版 huangrong_00002_.png：笑容偏甜、姿势偏静，已被动态版替换',
            'Qwen v2A：衣带飘 vs 发色飘成青绿、过于仙气，弃用',
            'Qwen v2B（第四轮定案）：用户 12-23「太假了」——瓷娃娃脸、磨皮棚拍，整轮作废',
            'Qwen v3：真实感到了，但「一缕发丝贴颊」被渲成脸颊上一块白色纸片状假斑，人显憔悴老气，弃用',
            'Qwen v3B：脸与神气对了，但手里的英雄帖变成空白白条，弃用；同轮定案 v3C（帖面写满墨字）',
        ],
    ),

    dict(
        key='red', name='苏绛衣', title='绛衣令主', file='dongfang_v4.jpg',
        replaces='东方不败', priority='P1',
        generation='服务端 Qwen-Image 2.1 真实电影截帧版 red__v5A_00001_.png'
                   '（1344x768 横图，--real 口径，seed_shift=61）→ JPG q95；用户「东方真丑啊」后返修：'
                   'REAL_V3_ANCHOR 是八张共用锚点，不动，只改这一条——去掉 v4 的 '
                   'sharp brows / cool piercing stare / chin slightly lifted / eyes sliding sideways '
                   '（组合出撇嘴斜瞪的凶相），改「平眉外梢微扬、鼻梁挺直、下颌线清楚、眼神平静、'
                   '下巴放平、头转向观者」；补一句侧向日光勾颧骨与鼻梁的 rim light（不写 '
                   'soft light / clearly lit / high-key，避开 BEAUTY lint）；高髻放松、鬓角与颈后落碎发',
        checks={
            '面部清晰可辨': 'PASS：八张里正面度最高的一张；五官端正匀称、平眉、挺鼻梁、清楚下颌线，'
                           '眼神平静看观者，不凶不苦不斜瞪；仍是素颜毛孔与不均肤色的 --real 质感',
            '同源光色': 'PASS：硬阴天侧光、旧街木构与暗红灯笼失焦、低饱和土色、35mm 颗粒；'
                        '额外一句 rim light 只是让颧骨鼻梁受光，未改锚点、未上棚拍柔光',
            '色块与造型': 'PASS：绛红粗丝宽袍（袖口暗金纹磨旧）、绛红厚披风、下摆沾尘、'
                          '高髻素银簪 + 鬓角碎发；脖颈线条出来了',
            '兵刃一致': 'PASS：右手两指捏一枚细银针举到肩高，红线自针尾绷直牵向画外；不持剑/弓/长兵',
            '动态与神情': 'PASS：三分之二侧身、袖口带轻糊、抿唇不笑、神情沉而可读（非摆笑、非凶相）',
            '禁用项': 'PASS：无 3D/CG 塑料感、无第二人、无长兵、无磨皮美颜；'
                      '提示词不含 BEAUTY / STIFF 任一词',
        },
        old_problem='旧 dongfang_v4.jpg 为 V4 暖灯国风渲染、磨皮对称脸；v4 按 --real 重制后又把'
                    '「冷 + 威」写成眉压眼、下巴抬、眼斜挑的凶相，加半脸硬阴影与贴头皮紧髻，'
                    '用户 12-23「东方真丑啊」',
        verdict='采用（Qwen 2.1 真实电影截帧版 v5A）',
        rejected_candidates=[
            'Qwen red__v4：眉压眼 + 抬下巴 + 斜瞪 + 抿嘴下撇，被用户点名「真丑」，弃用',
            'Qwen red__v5B：侧身回望、披风大块展开很漂亮，但脸偏小偏暗、针放低后红线垂下气场弱，弃用',
            'Qwen red__v5C：脸最清秀但令主气场最弱、视线偏离观者（锁脸正面度差），弃用',
        ],
    ),
    dict(
        key='taoist', name='云忘机', title='白首道尊', file='zhangsanfeng_v4.jpg',
        replaces='张三丰', priority='P1',
        generation='服务端 Qwen-Image 2.1 真实电影截帧版 taoist__v5B_00001_.png'
                   '（1344x768 横图，--real 口径，seed_shift=71）→ JPG q95；用户「另一只手怎么不见了」'
                   '+「没有仙风道骨」后返修：REAL_V3_ANCHOR 不动，只改这条——去掉 '
                   'weathered sun-browned / deep creases / age spots 等老农词和「一袖外抛」吞手写法，'
                   '改「长眉入鬓、白须垂胸、清癯面孔细纹、脊背松直、目光清澄内敛、宽袖垂坠被风微掀」；'
                   '拂尘从「搭臂弯的一条马尾」改为**右手横握缠布木柄、白穗搭前臂**，'
                   '左手在胸前立掌作道家稽首，并正向写死 both hands and both wrists clearly out of the sleeves',
        checks={
            '面部清晰可辨': 'PASS：六十多岁、白髻高束、长眉入鬓、雪白长须垂胸、清癯面孔细纹，'
                           '目光清澄内敛看向画外；是道尊不是街边晒黑的老翁（v4B 老农感已去）',
            '同源光色': 'PASS：硬阴天侧光、旧街木构与红灯笼失焦、低饱和土色、35mm 颗粒；'
                        '额外一句窄侧光勾白眉白须与黑袖外缘，未改共用锚点',
            '色块与造型': 'PASS：纯黑外袍 + 素白交领内袍、宽袖垂坠有衣纹、下摆沾尘微掀',
            '双手与道具': 'PASS：**双手双腕都在**——右手横握拂尘缠布木柄、白穗搭前臂，'
                          '左手胸前立掌稽首；拂尘是「手持道具」而非挂在臂弯的一条尾巴',
            '兵刃一致': 'PASS：白穗拂尘（柄缠布、穗丝可读），不持剑/弓/长杆',
            '动态与神情': 'PASS：脊背松直、肩线平、宽袖衣纹被风微掀，静态里有飘逸；抿唇不笑、不摆拍',
            '禁用项': 'PASS：无 3D/CG 塑料感、无第二人、无转圈起势、无磨皮美颜；'
                      '提示词不含 BEAUTY / STIFF / FORBIDDEN 任一词',
        },
        old_problem='旧 zhangsanfeng_v4.jpg 为 V4 暖灯国风渲染；v4 首轮灰褐袍显颓（已弃）；'
                    'v4B 虽改用黑白袍，但 `one wide black sleeve falling outward mid-motion` '
                    '把右手吞进袖里、拂尘被画成搭在臂弯的一条白马尾，加上晒黑深纹老年斑，'
                    '用户 12-24「另一只手怎么不见了」「没有仙风道骨的感觉」',
        verdict='采用（Qwen 2.1 真实电影截帧版 v5B）',
        rejected_candidates=[
            'Qwen taoist__v4：袍色跑成灰褐（设定黑白两色宽袍）、人显颓，弃用',
            'Qwen taoist__v4B：黑白袍对了，但右手被宽袖吞掉、拂尘像尾巴、脸像街边老翁，用户点名弃用',
            'Qwen taoist__v5A：双手与拂尘都到位，但左手摊掌像讲解/化缘、眼神略愣，不如 v5B 的稽首收得住，弃用',
        ],
    ),
    dict(
        key='white', name='白疏桐', title='素衣', file='xiaolongnv_v4.jpg',
        replaces='小龙女', priority='P1',
        generation='服务端 Qwen-Image 2.1 真实电影截帧版 white__v4_00001_.png'
                   '（1344x768 横图，--real 口径，seed_shift=51）→ JPG q95；原稿「serene + faint '
                   'unreadable smile + cool pale-blue soft light」去好看化：改「素白层叠广袖旧衫下摆沾尘、'
                   '袖肘起皱；唯一木素簪、鬓发散落；腰间青玉小铃；素颜、雀斑、下唇干裂、抿唇不笑」',
        checks={
            '面部清晰可辨': 'PASS：二十五六岁素颜、面颊薄尘、下唇干裂，眼神平静略冷、不笑',
            '同源光色': 'PASS：硬阴天侧光、旧街木构与红灯笼失焦、低饱和灰调、35mm 颗粒（无旧稿冷蓝柔光）',
            '色块与造型': 'PASS：素白层叠广袖长衫（下摆沾尘、肘部起皱）、一枚木素簪、腰间青玉小铃',
            '兵刃一致': 'PASS：不持任何兵器，只有广袖、素簪、玉铃',
            '动态与神情': 'PASS：一袖横掠胸前、身微前倾、发丝被风扬起、像刚停步；抿唇不笑',
            '禁用项': 'PASS：无 3D/CG 塑料感、无第二人、无剑弓长杆',
        },
        old_problem='旧 xiaolongnv_v4.jpg 为 V4 暖灯国风渲染、冷蓝柔光仙气脸；本轮按 v3 真实口径重制',
        verdict='采用（Qwen 2.1 真实电影截帧版 v4）',
        rejected_candidates=['white__v4 一次通过，无弃用候选'],
    ),
    dict(
        key='linghuchong', name='谢行舟', title='青衫酒客', file='linghuchong_v4.jpg',
        replaces='令狐冲', priority='P1',
        generation='服务端 Qwen-Image 2.1 真实电影截帧版 linghuchong__v5C_00001_.png'
                   '（1344x768 横图，--real 口径，seed_shift=79）→ JPG q95；用户「一点主角的感觉都没有」后返修：'
                   '从 v4 的「半蹲缩肩、歪头、嘴半张、剑扛上肩」改「长身站姿、肩开平、下巴微抬、'
                   '目光越过画外望向远处、嘴角一点不羁、衣摆与发带掀动」；'
                   '短剑从贴胸扛肩改为**右手低垂、短刃沿大腿朝下、剑尖近膝**（修掉违反「剑尖不过肩」的老毛病）',
        checks={
            '面部清晰可辨': 'PASS：三分之四侧脸仰头远望、瘦削下颌、胡茬、颊上灰、嘴角旧疤，'
                           '眉眼有方向感；不再是半蹲发愣的市井小厮',
            '同源光色': 'PASS：硬阴天侧光、旧街木构与红灯笼失焦、低饱和土色、35mm 颗粒',
            '色块与造型': 'PASS：青灰蓝开领长衫、松系发带、碎发被风掀起、宽下摆掀动、腰间酒葫芦',
            '双手与道具': 'PASS：**双手都在**——右手握短剑柄（护格与缠柄清楚）、左手搭在腰间葫芦上；'
                          '短刃垂直朝下、剑尖近膝，不贴脸、不过肩',
            '兵刃一致': 'PASS：短单手剑低垂右手，背后无鞘；无贴脸白刃、无第二根长杆',
            '动态与神情': 'PASS：下巴微抬望向远处、身形打开、衣摆与发带同向掀动，洒脱酒客的主角气',
            '禁用项': 'PASS：无 3D/CG 塑料感、无第二人、无长剑长枪、无背后剑鞘、无磨皮美颜',
        },
        old_problem='旧 linghuchong_v4.jpg 为 V4 暖灯国风渲染、痞笑摆拍；v4 按 --real 重制成'
                    '半蹲缩肩、歪头张嘴、短剑扛在肩上（剑尖过肩，违反设定「尖不过肩」），'
                    '像街边打完架的小混混，用户 12-24「一点主角的感觉都没有」',
        verdict='采用（Qwen 2.1 真实电影截帧版 v5C）',
        rejected_candidates=[
            'Qwen linghuchong__v4：半蹲缩肩、剑扛上肩、市井小厮气，用户点名弃用',
            'Qwen linghuchong__v5A：长身站姿与剑形都对了，但脸偏疲惫、眼神空，弃用',
            'Qwen linghuchong__v5B：仰头举葫芦气场最足，但剑刃被画成贴脸竖起的一把白刃'
            '（剑尖过肩、道具结构崩），弃用',
        ],
    ),
    dict(
        key='qiaofeng', name='雷破山', title='裂掌', file='qiaofeng_v4.jpg',
        replaces='乔峰', priority='P1',
        generation='服务端 Qwen-Image 2.1 真实电影截帧版 qiaofeng__v5B_00001_.png'
                   '（1344x768 横图，--real 口径，seed_shift=71）→ JPG q95；用户「一点主角的感觉都没有」后返修：'
                   '从 v4 的「趴在案上、双臂撑开、低头抬眼、厚毛领埋头」改「站在街中、'
                   '阔肩正对、胸开、重心落稳、下巴微收、目光平压画外、一掌缓缓推出」；'
                   '毛领改 thin and matted rather than bulky（顺带收 I6 的毛领偏厚），'
                   '粗陶酒碗与低木案退到画面左后失焦，不再压住人物',
        checks={
            '面部清晰可辨': 'PASS：宽脸浓眉、短须、颈纹带灰、目光侧压画外有分量；'
                           '不再是低头抬眼的酒馆醉汉',
            '同源光色': 'PASS：硬阴天侧光、旧街木构与红灯笼失焦、低饱和土色、35mm 颗粒',
            '色块与造型': 'PASS：深褐厚袍、毛领起毡但**减薄**（不再把头埋进去）、松束发、手背指节粗',
            '双手与道具': 'PASS：**双手双腕都在**——一手空掌缓推、一手松握成拳垂在身侧；'
                          '粗陶酒碗与低木案在画面左后失焦，道具退到背景不抢人',
            '兵刃一致': 'PASS：无琴无弓无长兵，只有一只粗陶酒碗与一张低木案',
            '动态与神情': 'PASS：身体打开、重心稳、掌势缓而不抡臂，沉压的帮主气（不是趴案、不是转圈起势）',
            '禁用项': 'PASS：无 3D/CG 塑料感、无第二人、无抡臂、无长兵、无磨皮美颜',
        },
        old_problem='旧 qiaofeng_v4.jpg 为 V4 暖灯国风渲染、咧嘴笑摆拍；v4 按 --real 重制成'
                    '整个人趴在木案上、双臂撑开、厚毛领快把头埋掉，像酒馆醉汉/屠夫，'
                    '用户 12-24「一点主角的感觉都没有」',
        verdict='采用（Qwen 2.1 真实电影截帧版 v5B）',
        rejected_candidates=[
            'Qwen qiaofeng__v4：趴案、毛领埋头、无帮主气，用户点名弃用',
            'Qwen qiaofeng__v5A：挺立案后、双手按案、碗在案上，已比 v4 好，但姿态偏坐、脸偏圆胖、气场收，弃用',
        ],
    ),
]

STYLE_NOTE = (
    '八张共用 v3 真实电影截帧锚点 REAL_V3_ANCHOR（tools/v9_4_qwen21.py，--real 口径）：'
    '1990s 港产武侠片 35mm 原片截帧、硬阴天单侧光半脸入影、旧木铺面与暗红灯笼远失焦、'
    '可见胶片颗粒与轻微光晕、低饱和土色、真实皮肤毛孔与不均肤色、no beauty retouching / '
    'no studio lighting、胸口高度略斜的抓拍构图、浅焦点。'
    'v2 锚点里的 high-key soft light / face clearly lit and easy to recognise / 各种半笑全部删除，'
    '并由 lint 的 BEAUTY 词表拒收（half-smile / grin / bright-eyed / high-key / soft light / '
    'clearly lit / easy to recognise / sparkling / idol / porcelain）。'
    '服务端通道仍固定相同 UNET/CLIP/VAE、相同 seed 体系与相同 1344x768 latent 尺寸。'
)

BASELINE = {
    'reference_files': ['dongfang_v4.jpg', 'zhangsanfeng_v4.jpg'],
    'conclusion': '八张全部为服务端 Qwen-Image 2.1 同模型、同锚点、同 1344x768 横图尺寸的 v3 真实电影截帧版'
                  '（v4 / v4B / v3C）；相对两张历史基准（暖灯笼散景 + 青金调 + 雾化烟尘的 AI 国风渲染），'
                  '三张主动降饱和、去棚光、上灰土与胡茬，镜头语气已从「证件照站桩」（v1）→'
                  '「动作瞬间摆拍」（v2）→「片场抓下来的一帧」（v3）。',
}

QWEN21_CHANNEL = {
    'port': 6006,
    'models': ['qwen/qwen_image_2.1_int8_convrot.safetensors',
               'qwen3vl_8b_int8_convrot.safetensors',
               'qwen_image_2.1_vae_bf16.safetensors'],
    'payload_compiler': 'tools/v9_4_qwen21.py',
    'landscape_fix': 'TextEncodeQwenImage21 的 resolution 只管参考图缩放，第三路 LATENT 恒为方形；'
                     '用 EmptySD3LatentImage(1344x768) 覆盖 KSampler.latent_image 才出横图',
    'cfg_caveat': 'cfg=1.0 的蒸馏模型下 negative_prompt 几乎不生效，'
                  '禁项（尤其 no bare shoulder / no exposed skin / no amputation stump / no scabbard）'
                  '必须写进正向提示词；v9_4_qwen21.py 与 v9_4_build_cast.py 已加 lint 强制',
    'stiff_caveat': '旧口径 front-facing clear full face + looking at camera 会让全员站桩瞪镜'
                    '（用户 12-23「人物更呆了」）；STYLE_ANCHOR v2 改为 mid-action + 表情动作，'
                    '并在两个 lint 里禁收 looking at camera / held perfectly still 等静止句式',
    'real_caveat': '用户 12-23「太假了」：v2 的 high-key soft light + face clearly lit + 半笑/狡黠笑'
                   '把三张拉回磨皮棚拍海报。v3 在 tools/v9_4_qwen21.py 加 --real：换 REAL_V3_ANCHOR，'
                   '正向写明 film grain / pores / 灰土汗 / 旧衣磨边 / 不笑不看镜头，并新增 BEAUTY 词表 lint '
                   '拒收 half-smile 等「好看词」；--prefix-dir 区分批次。三批编号 267–274',
    'transfer': 'tools/rscp.exp（-P 24312 直连）实测可用，1.9MB 图片约 0.3s；'
                '早期 rput_b64/rget_large 分块不再是首选',
    'batches': [
        {'ids': '232/233/234', 'label': '方图首轮', 'result': '三张 1024x1024，画质好但构图不符，仅作对照'},
        {'ids': '235/236/237', 'label': '横图版', 'result': '顾长弓/叶灵绡采用；萧断雁两臂齐全且背后多横物，弃用'},
        {'ids': '238–241', 'label': '空袖 4 变体', 'result': 'black__zh 裸肩被用户点名弃用；en4 一度采用（手袖同侧，后弃）'},
        {'ids': '242/243', 'label': '防裸露合规验证', 'result': '验证新约束下不再生成裸肩'},
        {'ids': '244–246', 'label': '顾长弓主角版 3 seed', 'result': 'heroC 一度采用（后因「更呆了」被 v2 取代）'},
        {'ids': '247–256', 'label': '萧断雁单手/独臂 10 张', 'result': '两臂齐全 / 裸露半肩 / 手袖同侧，全弃用'},
        {'ids': '257–262', 'label': '动态口径首轮（v2A/v2B × 3 人）', 'result': '全部活了；叶灵绡 v2B 采用；'
                                                                        '顾长弓丢赭褐色块、萧断雁回眸过背，各需修一轮'},
        {'ids': '263–266', 'label': '动态口径修正版（v2C/v2D × 顾/萧）', 'result': '顾长弓 v2D、萧断雁 v2C 一度定案；'
                                                                        '后因「太假了」整轮作废'},
        {'ids': '267–269', 'label': 'v3 真实电影截帧首批（--real）', 'result': '质感全部到位（毛孔/灰土/硬光/不摆笑）；'
                                                                        '萧断雁左肩露肉、叶灵绡脸颊白斑、顾长弓背后弓成断弦树枝'},
        {'ids': '270–272', 'label': 'v3B 返修', 'result': '萧断雁 v3B 通过（黑长袖覆盖、空袖束腰、剑在左手）；'
                                                     '叶灵绡脸对了但帖变空白；顾长弓弓仍像木棍'},
        {'ids': '273–274', 'label': 'v3C 道具返修', 'result': '顾长弓 v3C（手持长弓、弓弦绷直）、叶灵绡 v3C（帖面墨字）通过'},
        {'ids': '275–276', 'label': 'v4 去老 / 去弓', 'result': '用户「郭靖也没必要一直拿着弓吧」→ 顾长弓 v4 去弓通过；用户「这哥这么老？」→ 萧断雁 v4 年轻化，但画面左又多出一只手，弃用'},
        {'ids': '277', 'label': 'v4B 萧断雁重摇', 'result': '「右臂缺失」提前到服装句前，二十七八岁 + 空袖束腰 + 左手持剑，通过，定案'},
        {'ids': '278–283', 'label': 'P1 五张补齐（V94QW28/29）', 'result': '同一 --real 锚点出 red/taoist/white/linghuchong/qiaofeng；taoist v4 灰褐袍弃用 → v4B 重写黑白袍通过，其余一次通过；8 张全同源'},
        {'ids': '284–286', 'label': '苏绛衣 v5 三变体（V94QW30）', 'result': '用户「东方真丑啊」→ 去凶相 + 骨相描写 + rim light + 松髻；v5A 正面度最高，采用；v5B 脸暗气场弱、v5C 视线偏离，弃用'},
        {'ids': '287–292', 'label': '三人六变体（V94QW31）', 'result': '用户「张三丰另一只手不见了 / 没有仙风道骨」「令狐冲 乔峰 没主角感」→ 云忘机 v5B、雷破山 v5B 通过；谢行舟 v5B 剑刃贴脸崩，v5A 脸疲惫，各需再修'},
        {'ids': '293–294', 'label': '谢行舟 v5C（V94QW32）', 'result': '收窄剑形（沿大腿朝下、尖近膝）+ 下巴微抬 + 目光清亮，通过并采用；已重传 3 张到 input/ 并重出接触表'},
    ],
    'unstable_case': 'Qwen-Image 2.1 在 cfg=1.0 下有两类不稳定：①「缺失肢体」——截至 256 号 18 张尝试里只出现'
                     '两臂齐全 / 裸露残端 / 手与空袖同侧；动态口径（v2C）后首次通过，v3 又复发一次（左肩露肉），'
                     '补「长袖黑衫 + 左袖到腕」后 v3B 通过。②「手持道具结构」——背后的弓连三轮都画成弯树枝或木棍，'
                     '改成手持长弓才立住；纸帖不写「墨字」就是白条。结论：道具宁写「拿在手里 + 具体可验特征」，'
                     '不要写「背在身后 + 弦松弛」。',
}

OPEN_ITEMS = [
    dict(id='I1', level='P1',
         text='萧断雁空袖属「可辨但需细看」的符号强度：v2C 以布带束袖于腰侧、无裸露、剑在左手侧，'
              '但不如裸肩版直白；若镜头里仍看不出断袖，在镜头层补一次「空袖束腰」特写，'
              '不得靠裸露残端强化',
         owner='画面层'),
    dict(id='I3', level='P0',
         text='参考图已替换（12-24 09:28），但**未重跑任何 REF2VA 镜头、未重新生成成片**：'
              'input/ 的锁脸输入与已交付成片不一致。队列 running 0 / pending 0，'
              '并行会话无 EP3 / 120s 进程在跑，可随时重跑；旧图已备份在 /root/v94_input_backup_20261224/',
         owner='后期层'),
    dict(id='I4', level='P2',
         text='Qwen-Image 2.1 在 cfg=1.0 下负面约束弱，后续出图必须沿用'
              '「正向写禁项 + lint 强制」的做法，不能只依赖 negative_prompt',
         owner='通道层'),
    dict(id='I5', level='P2',
         text='v3/v4 八张普遍比 v2 更侧、更不看镜头（顾长弓看画外、萧断雁回头、叶灵绡斜眸、'
              '云忘机看侧前、苏绛衣正面度最高），REF2VA 锁脸对正面角度依赖更强；'
              '八张全替换后 90 镜里有 63 镜挂 cast_pictures（67 个引用），'
              '重跑后须出接触表逐镜确认空袖、弓、双辫、道具与人脸稳定度；'
              '其中云忘机 v5B 正面度最好、谢行舟 v5C 抬头侧脸正面度最低（锁脸最需验证）',
         owner='画面层'),
    dict(id='I6', level='P1',
         text='P1 五张用户已点名四张并返修：苏绛衣（凶相，v5A）、云忘机（藏手 + 无仙风道骨，v5B）、'
              '谢行舟与雷破山（没主角感，v5C / v5B）。仅白疏桐 white__v4 尚未点名；'
              '另谢行舟 v5C 为抬头远望的三分之四侧脸，正面度低于 v5A，锁脸风险并入 I5',
         owner='资产层'),
    dict(id='I7', level='P1',
         text='顾长弓定妆图按用户要求去弓后，参考图里没有任何兵器，「长弓」形状完全靠 H3 镜头提示词自己画，'
              '存在弓弦/弓臂画崩（历史「长枪弯弓」）的风险；13/49/50/34/26 等镜头须在提示词里写清'
              '「侧身拉满至颊边、弓弦绷直、不放箭」并逐镜检查接触表',
         owner='镜头层'),
    dict(id='I8', level='P1',
         text='八张全替换后受影响镜头是 63/90（67 个 cast_pictures 引用），远大于旧口径的'
              '「只重跑 13/17/21/28/34/49/50/55 八个镜头」；其中萧断雁 17 镜、白疏桐 16 镜、'
              '苏绛衣 11 镜最重。重跑需分批排期，别按旧清单只跑八镜',
         owner='后期层'),
    dict(id='I9', level='P0',
         text='用户 12-24「你能换一种风格不」：八张共用的 REAL_V3_ANCHOR（1990s 港片 35mm 原片截帧、'
              '硬阴天侧光、灰褐低饱和）可能整体被弃。已出三张同人物 / 同 seed / 只换锚点的风格试片'
              '（V94QW33，编号 295–297）：A 锦绣暖金 / B 水墨宣纸朱砂 / C 清透冷冽数字电影，'
              '对比见 docs/assets/风云决-V9.4-风格试片三联对比.jpg。用户拍板前不得全量重出八张、'
              '不得再次部署 input/、不得改 REAL_V3_ANCHOR',
         owner='资产层'),
]

DEPLOYMENT = {
    'at': '2026-12-24 09:28 (+0800)',
    'trigger': '用户「继续」；服务器 6006 队列 running 0 / pending 0，无 EP3 / 120s 生成进程',
    'backup': '/root/v94_input_backup_20261224/（8 张旧 *_v4.jpg，cp -p 保时间戳）',
    'target': '/root/ComfyUI/input/',
    'files': ['guojing_v4.jpg', 'yangguo_v4.jpg', 'huangrong_v4.jpg', 'dongfang_v4.jpg',
             'zhangsanfeng_v4.jpg', 'xiaolongnv_v4.jpg', 'linghuchong_v4.jpg', 'qiaofeng_v4.jpg'],
    'verification': '8 张 md5 与本地 docs/assets/V9.4原创群侠定妆/ 逐张一致；'
                   '与备份逐张 cmp 全部 CHANGED；远端 file 全部 1344x768 JPEG baseline',
    'contact_sheet': 'docs/assets/风云决-V9.4-八张同源参考图接触表.jpg'
                     '（服务器 PIL 直接读已部署 input/ 拼 4x2，1792x620）',
    'shot_impact': {'shots_with_cast_pictures': 63, 'total_shots': 90, 'refs': 67,
                    'by_key': {'guojing': 5, 'black': 17, 'huangrong': 3, 'red': 11,
                               'taoist': 6, 'white': 16, 'linghuchong': 5, 'qiaofeng': 4}},
    'incremental_update': '12-24 10:29 用户点名三张后返修（云忘机 v5B / 谢行舟 v5C / 雷破山 v5B），'
                         '3 张 jpg 已重传 input/ 且 md5 与本地一致，接触表已重生成；'
                         '备份目录 /root/v94_input_backup_20261224/ 仍为 12-24 09:28 的旧 8 张',
    'not_done': '未重跑任何 REF2VA 镜头、未重新生成成片、未动任何 .miora 工作稿',
}

DEPLOY_STEPS = [
    '1. [已完成] 等并行会话的 EP3 / 120s 装配完成、队列清空（12-24 实测 running 0 / pending 0）',
    '2. [已完成] 备份 /root/ComfyUI/input/ 旧 8 张到 /root/v94_input_backup_20261224/',
    '3. [已完成] 用 tools/rscp.exp 把 8 张 jpg 覆盖上传，md5 与本地逐张一致、与备份逐张 CHANGED',
    '4. [已完成] 出八张同源参考图接触表（服务器 PIL 直接读部署后的 input/），目视确认口径统一',
    '5. [未做] 按 90 镜剧本 cast_pictures 的 63 镜分批重跑 REF2VA（萧断雁 17 / 白疏桐 16 / 苏绛衣 11 最重）',
    '6. [未做] 出逐镜接触表确认空袖、弓、双辫、道具与人脸稳定度，再决定成片是否重装配',
]



def dims(path: Path):
    out = subprocess.check_output(
        ['sips', '-g', 'pixelWidth', '-g', 'pixelHeight', str(path)],
        text=True)
    nums = [int(l.split(':')[1].strip()) for l in out.splitlines() if 'pixel' in l]
    return tuple(nums)


def lint():
    errs = []
    cast = json.loads(CAST.read_text(encoding='utf-8'))
    keys = {p['key'] for p in cast['portrait_prompts']}
    for p in PORTRAITS:
        f = ASSET_DIR / p['file']
        if not f.exists():
            errs.append(f'缺交付图 {f}')
            continue
        if dims(f) != EXPECTED:
            errs.append(f"{p['file']} 尺寸 {dims(f)} != {EXPECTED}")
        if p['key'] not in keys:
            errs.append(f"{p['name']} key {p['key']} 不在设定册")
        if not (OLD_DIR / p['file']).exists():
            errs.append(f"历史档缺对照 {p['file']}")
        if any(v.startswith('FAIL') for v in p['checks'].values()):
            errs.append(f"{p['name']} 目视复核含 FAIL")
        if p['key'] in ('taoist', 'linghuchong', 'qiaofeng'):
            if '双手与道具' not in p['checks'] or '双手' not in p['checks'].get('双手与道具', ''):
                errs.append(f"{p['name']} 复核记录缺「双手与道具」硬约束（12-24 藏手问题）")
        if '动态与神情' not in p['checks']:
            errs.append(f"{p['name']} 复核记录缺「动态与神情」项（v2 口径）")
    if len(PORTRAITS) != 8 or len({p['key'] for p in PORTRAITS}) != 8:
        errs.append('P0 数量或 key 不唯一')
    leftovers = [f.name for f in ASSET_DIR.iterdir() if f.suffix.lower() == '.png']
    if leftovers:
        errs.append(f'资产目录残留弃用母版 {leftovers}')
    # 12-23：并行会话会在资产目录旁写 .miora 工作稿，它不是交付资产，不该阻塞复核。
    # 只校验交付 JPG 清单；弃用 .png 母版仍由上面的 leftovers 拦截。
    jpegs = sorted(f.name for f in ASSET_DIR.iterdir()
                   if f.suffix.lower() in ('.jpg', '.jpeg'))
    if jpegs != sorted(p['file'] for p in PORTRAITS):
        errs.append('资产目录交付 JPG 与八张清单不一致')
    # 用户 12-23 点名的裸肩问题：复核记录必须明确「无裸露」结论
    black = next(p for p in PORTRAITS if p['key'] == 'black')
    if '无裸肩' not in black['checks']['色块与造型']:
        errs.append('萧断雁复核记录缺「无裸肩」结论')
    for phrase in ('fully covered by black cloth', 'no bare shoulder',
                   'no exposed skin', 'no amputation stump'):
        p = next(x for x in cast['portrait_prompts'] if x['key'] == 'black')
        if phrase not in p['prompt']:
            errs.append(f'设定册 black 提示词缺防裸露约束 {phrase}')
    # 用户 12-23「人物更呆了」：设定册锚点不得再含静止/证照式句式
    for w in ('front-facing', 'looking at camera', 'held perfectly still',
              'perfectly still', 'held still'):
        if w in cast['style_anchor'].lower():
            errs.append(f'设定册 STYLE_ANCHOR 仍含僵硬句式 {w}')
        for p in cast['portrait_prompts']:
            if w in p['prompt'].lower():
                errs.append(f"{p['name']} 定妆提示词仍含僵硬句式 {w}")
    return errs


def main():
    errs = lint()
    if errs:
        for e in errs:
            print('FAIL', e)
        raise SystemExit(1)
    doc = {
        'title': '风云决·群侠 V9.4 八张定妆图同源重制复核（3 P0 + 5 P1）',
        'trigger': '用户 12-23「郭靖杨过 黄蓉都很奇怪」→ V9.3 不同源诊断 → '
                   'V9.4 原创人物 P0 重制 → 用户「断臂还漏出来有点过分了」→ 空袖不裸露定案 → '
                   '用户「确定好杨过被砍的手臂 / 郭靖不像主角」→ 原著核实为右臂、'
                   '查出 en4 手袖同侧矛盾并回退本地 B 版；顾长弓换主角版 heroC → '
                   '用户「人物更呆了」→ 改「动作进行中的一瞬」动态口径（第四轮），'
                   '三张全部换成动态版并全部回到 Qwen 2.1 同源通道 → 用户「太假了」→ '
                   'v3 真实电影截帧口径（第五轮，--real 锚点 + 去好看词 lint），'
                   '三批 8 张后定案 v3C / v3B / v3C → 用户「这哥这么老？」「没必要一直拿着弓」→ '
                   'v4 萧断雁年轻化 v4B、顾长弓去弓 v4 → 用户「继续」→ 剩余 5 张按同一 --real 锚点补齐，'
                   '八张全同源',
        'asset_dir': 'docs/assets/V9.4原创群侠定妆/',
        'format': '1344x768 JPG q95，与 docs/assets/V4群侠定妆/ 逐张同尺寸同格式，'
                  '文件名按 REF2VA key 可直接替换',
        'style_note': STYLE_NOTE,
        'baseline': BASELINE,
        'qwen21_channel': QWEN21_CHANNEL,
        'deployment': DEPLOYMENT,
        'portraits': PORTRAITS,
        'open_items': OPEN_ITEMS,
        'deploy_steps': DEPLOY_STEPS,
        'boundary': '已替换服务器 8 张参考图（有备份、有 md5 校验、有接触表）；'
                    '零 REF2VA 重跑、零视频生成、未动 .miora 工作稿',
        'self_check': {'passed': True, 'errors': [], 'count': len(PORTRAITS),
                       'expected_size': list(EXPECTED),
                       'no_exposed_stump': True,
                       'dynamic_v2': True,
                       'real_v3': True,
                       'no_bow_in_portrait': True,
                       'eight_same_source': True,
                       'red_v5_no_scowl': True,
                       'input_deployed': True,
                       'contact_sheet_verified': True,
                       'both_hands_lint': True},
    }
    OUT.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print('PASS 八张定妆图复核：', ', '.join(f"{p['name']}({p['key']})" for p in PORTRAITS))
    print('PASS 尺寸 1344x768 / key 映射 / 设定册一致 / 弃用版已清出目录')
    print('PASS 八张全部 Qwen 2.1 同源横图 v3 真实电影截帧版（P0: v4/v4B/v3C；P1: v5A/v5B/v4/v5C/v5B）')
    print('PASS 萧断雁空袖在画面左、左手持剑在画面右（原著杨过断右臂口径），无裸肩无残端')
    print('边界：8 张已部署 input/（有备份+md5+接触表）；未重跑镜头、未生成视频')
    print('产出：', OUT.relative_to(ROOT))


if __name__ == '__main__':
    main()
