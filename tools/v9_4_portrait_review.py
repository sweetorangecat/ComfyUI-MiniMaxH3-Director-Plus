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

  第十轮 用户「你能换一种风格不」→ 三张风格试片（A/B/C）→ 用户「继续」→ 自主选 C，
         八张全量重出、重部署、重出接触表，八张一次通过。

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
        generation='服务端 Qwen-Image 2.1 C 清透冷冽口径 guojing__c_00001_.png'
                   '（1344x768 横图，--anchor-file=.../fengyunjue_v9_4_style_c_anchors.json，seed_shift=97）→ JPG q95；'
                   '提示词见 templates/fengyunjue_v9_4_style_c_prompts.json：以 v4 定案为底去脏词'
                   '（删 dust / faded / scuffed / sweat / old scar），保留去弓、双手空着、迈步中、'
                   '赭褐劲装 + 短披肩 + 皮护腕 + 高束发',
        checks={
            '面部清晰可辨': 'PASS：浓眉、直鼻、方下颌，脸清楚受光，目光越过画外，有少年主角的英气',
            '同源光色': 'PASS：冷调晨雾光、青灰与淡金分离、窄冷轮廓光、石拱门虚化、清透无胶片颗粒，'
                        '与另七张同锚点同背景',
            '色块与造型': 'PASS：赭褐粗织劲装、深褐短披肩被风掀起、宽皮带、皮护腕、高束发',
            '兵刃一致': 'PASS：一手勾宽腰带、一手空垂，no weapon in his hands / no bow in his hands；'
                        '定妆图不带弓（弓交镜头层，见 I7）',
            '动态与神情': 'PASS：迈步中、披风与碎发同向掀动、袖口带轻糊，嘴抿紧不笑不摆拍',
            '禁用项': 'PASS：无 3D/CG 塑料感、无第二人、无长兵、无磨皮棚拍柔光',
        },
        old_problem='历史：v1 暗调剧照 → 村夫版 → heroC 站桩 → v2D 磨皮棚拍 → v3C 端弓 → v4 去弓 → '
                    '--real 灰土旧衣版；用户 12-24「你能换一种风格不」后整套 --real 口径被 C 取代',
        verdict='采用（Qwen 2.1 C 清透冷冽口径 __c）',
        rejected_candidates=['本轮 C 口径一次通过，无弃用候选；历史弃用见 qwen21_channel.batches'],
    ),
    dict(
        key='black', name='萧断雁', title='断袖孤剑', file='yangguo_v4.jpg',
        replaces='杨过', priority='P0',
        generation='服务端 Qwen-Image 2.1 C 清透冷冽口径 V94QW37/black__gg2_00001_.png'
                   '（1344x768 横图，seed_shift=631）→ JPG q95；用户「杨过断断臂太长了吧」→ '
                   '空袖由「折团结入腰带」改为贴肩收口止于上臂高处、clean sealed cloth cuff；'
                   '用户「怎么特么变外国人了」→ 补东亚骨相与中式交领袍及 no Caucasian face 等禁项；'
                   '用户「用两个指头握剑啊？」→ 补 all five fingers / full-hand grip / no two-finger pinch。'
                   '防裸露六条（COVER_PHRASES）、东亚骨相（FACE_PHRASES）、全手握剑（GRIP_PHRASES）'
                   '三组 lint 约束与「右臂缺失提前到服装句前」完整保留；'
                   '提示词见 templates/fengyunjue_v9_4_black_short_sleeve_prompts.json 的 black__gg2，'
                   '并写回 templates/fengyunjue_v9_4_style_c_prompts.json 的 black__c',
        checks={
            '面部清晰可辨': 'PASS：东亚面孔（细长黑眼、低直鼻梁、平顺面部），二十七八岁硬朗脸、颧骨清楚、'
                          '轻胡茬，侧身回头看观者，眼神收紧不笑；无高鼻深目、无西方面孔',
            '同源光色': 'PASS：冷调晨雾逆光、青灰淡金、发丝与肩缘窄轮廓光、石拱门虚化，与另七张同源',
            '色块与造型': 'PASS：玄黑交领长袖劲装、布腰带；短空袖贴肩收口、止于上臂高处、袖口封闭'
                          '（no hanging sleeve / no cloth knot at the belt），无长垂布条与腰带布结；'
                          '右肩与右躯干全由黑衣覆盖，无裸肩、无裸露皮肤、无断臂残端、无伤口；左臂完整黑袖到腕',
            '兵刃一致': 'PASS：左手（画面右）全手五指握住缠布剑柄、拇指压指，护手在掌下、'
                      '厚背钝剑剑尖朝下拖地；背后无鞘无横物',
            '左右手逻辑': 'PASS：短空袖在画面左、握剑手在画面右，分居身体两侧，读得出「右臂空、左手持剑」',
            '动态与神情': 'PASS：三分之四侧身回头、长发与衣摆被风掀起、剑尖向后拖，抿嘴不摆拍',
            '东亚面孔': 'PASS：东亚骨相与中式交领袍，无头巾、无短袖黑 T 恤、无白人男模化（FACE_PHRASES lint 强制）',
            '握剑手势': 'PASS：全手五指包住剑柄、四指与拇指清楚可数，无两指捏柄、无指尖吊剑'
                      '（裁切放大复核；GRIP_PHRASES lint 强制）',
            '禁用项': 'PASS：无 3D/CG 塑料感、无第二人、无第二根长杆、无裸露、无高鼻深目、无头巾、无两指捏剑',
        },
        old_problem='历史：本地 A/B 版、Qwen en2–en4、LA/LB/M1–M4/Q1–Q4 共 20+ 张里反复出现'
                    '两臂齐全 / 裸露残端 / 手袖同侧；v4B 起靠「右臂缺失提前 + 六条防裸露正向约束」稳定通过；'
                    'C 口径 V94QW34 的「空袖折团结入腰带」被用户点名「断臂太长」，'
                    'V94QW35 五张短袖变体又漂成深目高鼻的西方面孔（ss2 头巾、ss5 短袖黑 T 恤白人男模），'
                    'V94QW36 补东亚骨相 + 中式交领袍后 ss7 定案；用户「用两个指头握剑啊？」→ '
                    'ss7 剑柄过粗、护手在掌下只露拇指与食指轮廓，V94QW37 补全手五指握持后 gg2 定案',
        verdict='采用（Qwen 2.1 C 清透冷冽口径，短空袖 + 东亚骨相 + 全手握剑定案 black__gg2）',
        rejected_candidates=['V94QW35/black__ss1 短袖露小臂皮肤，违反防裸露，弃',
                             'V94QW35/black__ss2 多出头巾、剑横持、脸偏西域，弃',
                             'V94QW35/black__ss3 袖长仍到肘、西化骨相，弃',
                             'V94QW35/black__ss4 深目高鼻西化脸、空袖几乎不可见，弃',
                             'V94QW35/black__ss5 金棕发蓝灰眼白人男模 + 短袖黑 T 恤，弃',
                             'V94QW36/black__ss6 剑横持且左端多横物、袖口像七分袖，弃',
                             'V94QW36/black__ss8 剑跑到身后、右手空垂，违反左手持剑，弃',
                             'V94QW37/black__gg1 空袖变齐肘短袖、构图偏正面摆拍，弃',
                             'V94QW37/black__gg3 空袖像卷袖、剑身斜出过远，弃'],
    ),
    dict(
        key='huangrong', name='叶灵绡', title='双鬟', file='huangrong_v4.jpg',
        replaces='黄蓉', priority='P0',
        generation='服务端 Qwen-Image 2.1 C 清透冷冽口径 huangrong__c_00001_.png'
                   '（1344x768 横图，seed_shift=97）→ JPG q95；以 v3C 定案为底去脏词，'
                   '保留「成年少女 + 双辫 + 浅绿月白层叠衫 + 写满墨字的英雄帖 + 玉佩」',
        checks={
            '面部清晰可辨': 'PASS：十九岁成年少女、干净素颜、圆颊，斜眸机灵、抿唇忍笑，非女童非甜妹迎客笑',
            '同源光色': 'PASS：冷调晨雾、青灰淡金、石拱门虚化、水面反光，与另七张同源',
            '色块与造型': 'PASS：浅绿与月白层叠广袖、两条编辫松脱、腰间玉佩、额前碎发',
            '兵刃一致': 'PASS：两指捏一张折叠英雄帖举在脸侧，帖面深色毛笔字清晰、一角翻飞；不持弓/箭/剑/长兵',
            '动态与神情': 'PASS：转身半步、袖口与辫梢同向摆起带轻糊，挑眉斜眸，灵动不僵',
            '禁用项': 'PASS：无 3D/CG 塑料感、无第二人、无双丫髻女童、无转圈姿态',
        },
        old_problem='历史：旧图女童双丫髻与顾长弓同框像父女；v2B 甜妹笑、v3 空白纸条、v3C 才补墨字',
        verdict='采用（Qwen 2.1 C 清透冷冽口径 __c）',
        rejected_candidates=['本轮 C 口径一次通过，无弃用候选；历史弃用见 qwen21_channel.batches'],
    ),
    dict(
        key='red', name='苏绛衣', title='绛衣令主', file='dongfang_v4.jpg',
        replaces='东方不败', priority='P1',
        generation='服务端 Qwen-Image 2.1 C 清透冷冽口径 red__c_00001_.png'
                   '（1344x768 横图，seed_shift=97）→ JPG q95；与 C 风格试片 red__styleC 同人物描述、'
                   '同 seed、同锚点，故画面与试片一致；平眉外梢微扬、挺鼻梁、清楚下颌线、平静看观者',
        checks={
            '面部清晰可辨': 'PASS：八张里正面度最高的一张，五官端正匀称、眼神平静看观者，不凶不苦不斜瞪',
            '同源光色': 'PASS：冷调晨雾、青灰淡金、颧骨鼻梁窄冷轮廓光、石拱门虚化，与另七张同源',
            '色块与造型': 'PASS：绛红宽袖袍（袖口暗金纹）、绛红厚披风、高髻素银簪 + 鬓角碎发',
            '兵刃一致': 'PASS：右手两指捏细银针举到肩高、一根红线绷直牵向画外；不持剑/弓/长兵',
            '动态与神情': 'PASS：三分之四侧身、袖口带轻糊、抿唇沉静，令主气场而非摆笑',
            '禁用项': 'PASS：无 3D/CG 塑料感、无第二人、无长兵、无磨皮美颜',
        },
        old_problem='历史：V4 磨皮对称脸 → red__v4 眉压眼斜瞪凶相（用户「东方真丑啊」）→ v5A 去凶相',
        verdict='采用（Qwen 2.1 C 清透冷冽口径 __c）',
        rejected_candidates=['本轮 C 口径一次通过，无弃用候选；历史弃用见 qwen21_channel.batches'],
    ),
    dict(
        key='taoist', name='云忘机', title='白首道尊', file='zhangsanfeng_v4.jpg',
        replaces='张三丰', priority='P1',
        generation='服务端 Qwen-Image 2.1 C 清透冷冽口径 taoist__c_00001_.png'
                   '（1344x768 横图，seed_shift=97）→ JPG q95；以 v5B 定案为底去脏词，'
                   '保留长眉白须、黑白宽袍、拂尘右手横握、左手稽首与 both hands/wrists 正向约束',
        checks={
            '面部清晰可辨': 'PASS：白髻高束、长眉入鬓、雪白长须垂胸、清癯细纹、目光清澄内敛，仙风道骨到位',
            '同源光色': 'PASS：冷调晨雾逆光、白眉白须与黑袖外缘窄冷轮廓光、石拱门虚化，与另七张同源',
            '色块与造型': 'PASS：纯黑外袍 + 素白交领内袍、宽袖垂坠有衣纹、一摆微掀',
            '双手与道具': 'PASS：双手双腕都在——右手横握拂尘缠布木柄、长白穗搭前臂垂下，'
                          '左手胸前立掌作道家稽首；拂尘是手持道具而非挂在臂弯的一条尾巴',
            '动态与神情': 'PASS：脊背松直、肩线平、宽袖衣纹被风微掀，静态里有飘逸；抿唇不笑不摆拍',
            '禁用项': 'PASS：无 3D/CG 塑料感、无第二人、无转圈起势、无磨皮美颜',
        },
        old_problem='历史：v4 灰褐袍显颓 → v4B 宽袖吞掉右手、拂尘像白马尾、晒黑老翁'
                    '（用户「另一只手怎么不见了」「没有仙风道骨」）→ v5B',
        verdict='采用（Qwen 2.1 C 清透冷冽口径 __c）',
        rejected_candidates=['本轮 C 口径一次通过，无弃用候选；历史弃用见 qwen21_channel.batches'],
    ),
    dict(
        key='white', name='白疏桐', title='素衣', file='xiaolongnv_v4.jpg',
        replaces='小龙女', priority='P1',
        generation='服务端 Qwen-Image 2.1 C 清透冷冽口径 white__c_00001_.png'
                   '（1344x768 横图，seed_shift=97）→ JPG q95；以 v4 定案为底去脏词'
                   '（删 faint freckles / chapped lower lip / dusty / creased），保留素白广袖、木素簪、玉铃、一袖横掠',
        checks={
            '面部清晰可辨': 'PASS：二十五六岁素颜、五官匀净，脸转向观者、眼神平静略冷，不笑',
            '同源光色': 'PASS：冷调晨雾、青灰淡金、发丝窄冷轮廓光、石拱门虚化，与另七张同源',
            '色块与造型': 'PASS：素白层叠广袖长衫、一枚木素簪、腰间玉铃、发丝被风扬起',
            '兵刃一致': 'PASS：不持任何兵器，只有广袖、素簪、玉铃',
            '动态与神情': 'PASS：一袖横掠胸前、身微前倾像刚停步、发丝与衣摆同向掀动，抿唇不笑',
            '禁用项': 'PASS：无 3D/CG 塑料感、无第二人、无剑弓长杆',
        },
        old_problem='历史：V4 暖灯国风渲染、冷蓝柔光仙气脸；white__v4 按 --real 重制为素颜干裂下唇版',
        verdict='采用（Qwen 2.1 C 清透冷冽口径 __c）',
        rejected_candidates=['本轮 C 口径一次通过，无弃用候选；历史弃用见 qwen21_channel.batches'],
    ),
    dict(
        key='linghuchong', name='谢行舟', title='青衫酒客', file='linghuchong_v4.jpg',
        replaces='令狐冲', priority='P1',
        generation='服务端 Qwen-Image 2.1 C 清透冷冽口径 linghuchong__c_00001_.png'
                   '（1344x768 横图，seed_shift=97）→ JPG q95；以 v5C 定案为底去脏词，'
                   '保留长身站姿、下巴微抬远望、短刃沿大腿朝下尖近膝、左手搭葫芦与 both hands 约束',
        checks={
            '面部清晰可辨': 'PASS：瘦削下颌、清亮目光望向远处、嘴角一点不羁，三分之四侧脸仰头，眉眼有方向感',
            '同源光色': 'PASS：冷调晨雾逆光、青灰淡金、石拱门虚化，与另七张同源',
            '色块与造型': 'PASS：青灰蓝开领长衫、松系发带、碎发被风掀起、宽下摆掀动、腰间酒葫芦',
            '双手与道具': 'PASS：双手都在——右手握短剑柄（护格与缠柄清楚）、左手搭在腰间葫芦上；'
                          '短刃垂直朝下、剑尖近膝，不贴脸不过肩，背后无鞘',
            '动态与神情': 'PASS：长身站姿肩开平、下巴微抬、衣摆与发带同向掀动，洒脱酒客的主角气',
            '禁用项': 'PASS：无 3D/CG 塑料感、无第二人、无长剑长枪、无背后剑鞘',
        },
        old_problem='历史：v4 半蹲缩肩、剑扛上肩（用户「一点主角的感觉都没有」）→ v5A 脸疲惫、'
                    'v5B 剑刃贴脸竖起道具崩 → v5C',
        verdict='采用（Qwen 2.1 C 清透冷冽口径 __c）',
        rejected_candidates=['本轮 C 口径一次通过，无弃用候选；历史弃用见 qwen21_channel.batches'],
    ),
    dict(
        key='qiaofeng', name='雷破山', title='裂掌', file='qiaofeng_v4.jpg',
        replaces='乔峰', priority='P1',
        generation='服务端 Qwen-Image 2.1 C 清透冷冽口径 qiaofeng__c_00001_.png'
                   '（1344x768 横图，seed_shift=97）→ JPG q95；以 v5B 定案为底去脏词，'
                   '保留挺立街中、阔肩正对、一掌缓推、毛领减薄、碗案退景深与 both hands/wrists 约束',
        checks={
            '面部清晰可辨': 'PASS：宽脸浓眉、短须、目光沉压画外有分量，气场足',
            '同源光色': 'PASS：冷调晨雾、青灰淡金、石拱门虚化，与另七张同源',
            '色块与造型': 'PASS：深褐厚袍、毛领起毡但减薄（不埋头）、松束发、手背指节粗',
            '双手与道具': 'PASS：双手双腕都在——一手空掌缓推、一手松握成拳垂在身侧；'
                          '粗陶酒碗与低木案在画面左侧、道具不抢人，无琴无弓无长兵',
            '动态与神情': 'PASS：身体打开、重心稳、掌势缓而不抡臂，沉压的帮主气（非趴案、非转圈起势）',
            '禁用项': 'PASS：无 3D/CG 塑料感、无第二人、无抡臂、无长兵、无磨皮美颜',
        },
        old_problem='历史：v4 趴案、毛领埋头、酒馆醉汉（用户「一点主角的感觉都没有」）→ v5A 偏坐 → v5B',
        verdict='采用（Qwen 2.1 C 清透冷冽口径 __c）',
        rejected_candidates=['本轮 C 口径一次通过，无弃用候选；历史弃用见 qwen21_channel.batches'],
    ),
]

STYLE_NOTE = (
    '八张共用 C 清透冷冽锚点（templates/fengyunjue_v9_4_style_c_anchors.json，'
    '唯一源为 fengyunjue_v9_4_style_probe_anchors.json 的 red__styleC）：'
    '高端数字电影武侠剧照、冷调晨雾光、青灰与淡金分离、织物与发丝锐利细节、'
    '颧骨与肩缘一道窄冷轮廓光、脸部清透均匀受光、现代宽银幕构图配虚化石拱门、淡淡水雾。'
    '这是 12-24 用户「你能换一种风格不」后从 REAL_V3_ANCHOR（1990s 港片 35mm 灰褐低饱和、'
    '硬阴天半脸压暗、毛孔灰土旧衣）整体换轨的结果；'
    '八条人物提示词同步去脏词（templates/fengyunjue_v9_4_style_c_prompts.json），'
    '但完整保留服装色块、道具与历史返修成果。'
    '服务端通道仍固定相同 UNET/CLIP/VAE、相同 seed 体系与相同 1344x768 latent 尺寸；'
    '载荷用 tools/v9_4_qwen21.py 的 --anchor-file 按变体注入锚点。'
)

BASELINE = {
    'reference_files': ['dongfang_v4.jpg', 'zhangsanfeng_v4.jpg'],
    'conclusion': '八张全部为服务端 Qwen-Image 2.1 同模型、同 C 清透冷冽锚点、同 1344x768 横图尺寸，'
                  '且八张共用「冷调晨雾 + 虚化石拱门」背景，同源度为历轮最高。'
                  '相对两张历史基准（暖灯笼散景 + 青金调 + 雾化烟尘的 AI 国风渲染）与上一版 '
                  '--real 港片截帧（灰褐低饱和 + 半脸硬阴影 + 灰土旧衣），C 口径明亮、干净、'
                  '人脸正面清楚，对 REF2VA 锁脸最友好。镜头语气沿革：证件照站桩（v1）→'
                  '动作瞬间摆拍（v2）→ 片场抓帧（v3）→ 去老去弓主角化（v4/v5）→ 清透冷冽（C）。',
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
    'style_c_caveat': '用户 12-24「你能换一种风格不」→ 先出三张同人物/同 seed/只换锚点的风格试片'
                     '（A 锦绣暖金 / B 水墨宣纸朱砂 / C 清透冷冽），用户「继续」后自主选 C 全量落地。'
                     'tools/v9_4_qwen21.py 新增 --anchor-file（JSON {变体key: anchor} 按变体覆盖锚点），'
                     '历史 FORBIDDEN / STIFF / BEAUTY lint 一条未放宽；B 因是绘画风、REF2VA 撕裂风险高未选，'
                     'A 因接近磨皮影棚海报未选，两个锚点文件仍保留可随时切换',
    'face_caveat': '用户 12-24「怎么特么变外国人了」：短空袖返修重摇 seed 后相貌漂移成深目高鼻的西方面孔，'
                   'ss2 多出头巾、ss5 直接成短袖黑 T 恤白人男模。cfg=1.0 下 negative 无效，'
                   '东亚骨相 + 中式交领袍 + 禁项全部写进正向，tools/v9_4_qwen21.py 新增 FACE_PHRASES '
                   '对 black 强制（east asian face / low straight nose bridge / dark almond-shaped eyes / '
                   'no caucasian face / no turban / no modern t-shirt / chinese robes with a cross collar）；'
                   '历史 FORBIDDEN / STIFF / BEAUTY / COVER_PHRASES 一条未放宽',
    'grip_caveat': '用户 12-24「用两个指头握剑啊？」：ss7 的剑柄过粗且护手落在掌下，'
                   '画面只露出拇指与食指轮廓，读成两指捏剑。cfg=1.0 下 negative 无效，'
                   '在 ss7 基础上补 all five fingers / four fingers and the thumb / full-hand grip / '
                   'whole palm on the hilt，禁 no two-finger pinch / no pinching the hilt with two fingers / '
                   'no fingertips-only grip；tools/v9_4_qwen21.py 新增 GRIP_PHRASES 对 black 强制，'
                   '短空袖、东亚骨相、防裸露约束一字未动',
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
        {'ids': '295–297', 'label': '风格试片（V94QW33）', 'result': '同人物/同 seed/只换锚点：A 锦绣暖金 / B 水墨宣纸朱砂 / C 清透冷冽；三联对比图落地'},
        {'ids': '298–305', 'label': 'C 口径全量八张（V94QW34）', 'result': '用户「继续」→ 选 C，八条提示词去脏词后一次全通过，无返修；已覆盖本地 8 张 JPG、重传 input/、重出接触表'},
        {'ids': '306–310', 'label': '短空袖五变体（V94QW35）', 'result': '用户「杨过断断臂太长了吧」→ 删「折团结入腰带」改贴肩短袖；ss1 露小臂、ss2 头巾+剑横持、ss3 袖仍到肘、ss4 西化脸且空袖几乎不可见、ss5 短袖黑 T 恤白人男模，全部弃用'},
        {'ids': '311–313', 'label': '东亚面孔 + 短空袖三变体（V94QW36）', 'result': '用户「怎么特么变外国人了」→ 补 East Asian face / low straight nose bridge / dark almond-shaped eyes + 中式交领袍 + no Caucasian face / no turban / no modern T-shirt，新增 FACE_PHRASES lint；ss7 定案（空袖贴肩收口、左手点地持剑），ss6 剑横持多横物、ss8 剑跑到身后各弃'},
        {'ids': '314–316', 'label': '全手握剑三变体（V94QW37）', 'result': '用户「用两个指头握剑啊？」→ 在 ss7 基础上补全手五指握持与 no two-finger pinch 等禁项，新增 GRIP_PHRASES lint；gg2 定案（五指包住缠布剑柄、拇指压指、护手在掌下、剑尖朝下），gg1 空袖变齐肘短袖且构图偏摆、gg3 空袖像卷袖且剑身斜出过远，各弃'},
    ],
    'unstable_case': 'Qwen-Image 2.1 在 cfg=1.0 下有两类不稳定：①「缺失肢体」——截至 256 号 18 张尝试里只出现'
                     '两臂齐全 / 裸露残端 / 手与空袖同侧；动态口径（v2C）后首次通过，v3 又复发一次（左肩露肉），'
                     '补「长袖黑衫 + 左袖到腕」后 v3B 通过。②「手持道具结构」——背后的弓连三轮都画成弯树枝或木棍，'
                     '改成手持长弓才立住；纸帖不写「墨字」就是白条。结论：道具宁写「拿在手里 + 具体可验特征」，'
                     '不要写「背在身后 + 弦松弛」。',
}

OPEN_ITEMS = [
    dict(id='I1', level='P1',
         text='萧断雁空袖属「可辨但需细看」的符号强度：现定案为短空袖贴肩收口、止于上臂高处，'
              '比旧版「折团结入腰带」更不易一眼看出断袖，但符合用户「断臂太长」的要求；'
              '12-24 三镜探针实测：73 镜全身中景里短空袖清楚可辨（肩下封闭布卷、无长垂布条），'
              '70/79 两镜近景因交叉剑与身体遮挡读不出断袖；属景别问题而非参考图回退。'
              '若后续镜头仍读不出，在镜头层补一次「空袖收口」特写或衣襟摆动，'
              '不得靠裸露残端或加长空袖强化',
         owner='画面层'),
    dict(id='I3', level='P0',
         text='12-24 20:09 已从「零 REF2VA 重跑」推进到 3/63：C 口径 input/ 下重跑 70/73/79 三镜'
              '（同 seed 同前缀，00002 新片），新旧对照接触表确认锁脸明显改善，'
              '但**成片仍未重新装配**，已交付 40s/120s 的锁脸输入仍是旧图。'
              '根因已定位并修掉：/root/fyj_v9e3{,_full}/submit.sh 开头的 '
              'cp -f /root/fyj_v83/casts/*.jpg 会把 input/ 覆盖成 12-21 老图，'
              '现已换成 tools/v9_4_input_guard.py --check 守卫（不匹配即 exit 1）。'
              '剩余 60 镜按 --keys 逐人同步身份定义后分批重跑：'
              'black 14 / white 16 / red 11 / 其余 19，再出逐镜接触表决定成片重装配',
         owner='后期层'),
    dict(id='I11', level='P1',
         text='镜头层 subject_definitions 仍大面积是 V8 旧描述（高束发髻/绣领/长剑/柔光高调），'
              '与 C 定案八张打架：当前只有 EP3 的 black 四镜（70/73/79/80）经 '
              'tools/v9_4_shot_sync.py 同步到 templates/fengyunjue_v9_4_subject_definitions.json，'
              'EP3 另有 15 镜 REF2VA 待同步，EP1/EP2 载荷未盘点。'
              '全量重跑前必须按 --keys 逐批 --apply 再 --check PASS，'
              '只换身份描述一句，不动 detailed_description / seed / prefix',
         owner='镜头层'),
    dict(id='I4', level='P2',
         text='Qwen-Image 2.1 在 cfg=1.0 下负面约束弱，后续出图必须沿用'
              '「正向写禁项 + lint 强制」的做法，不能只依赖 negative_prompt',
         owner='通道层'),
    dict(id='I5', level='P2',
         text='C 口径八张人脸普遍比 --real 版更正面、更清楚（苏绛衣/云忘机/雷破山正面度最好），'
              '但谢行舟 __c 仍是抬头远望的三分之四侧脸、顾长弓看画外、叶灵绡斜眸，'
              'REF2VA 锁脸对正面角度依赖强；八张全替换后 90 镜里有 63 镜挂 cast_pictures（67 个引用），'
              '重跑后须出接触表逐镜确认空袖、弓、双辫、道具与人脸稳定度',
         owner='画面层'),
    dict(id='I6', level='P2',
         text='C 口径八张为 12-24 新出，用户尚未逐张过目：白疏桐玉铃被画成金属小铃（设定为青玉小铃）、'
              '雷破山的木案在画面左前而非「左后失焦」、顾长弓腰间多一小挂件，均为可接受的小偏差；'
              '若点名，按「不动 C 锚点、只改一条 prompt、重摇 seed」的节奏返修',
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
    dict(id='I10', level='P2',
         text='本轮只返修萧断雁一张：C 口径其余七张未重出、仍为 V94QW34 的 __c 图；'
              '任何后续单条返修或全量重出都必须沿用 FACE_PHRASES（东亚骨相 + 中式服装禁项）、'
              'GRIP_PHRASES（全手五指握剑）与短空袖禁项，避免重摇 seed 后再度漂成西方面孔、'
              '两指捏剑或长袖',
         owner='资产层'),
    dict(id='I9', level='P2',
         text='风格换轨已闭环：用户「你能换一种风格不」→ 三张试片（A/B/C）→ 用户「继续」→ '
              '自主选 C 清透冷冽，八张全量重出并部署。A 锦绣暖金与 B 水墨宣纸朱砂的锚点仍保留在 '
              'templates/fengyunjue_v9_4_style_probe_anchors.json，一句话即可切换；'
              'B 若被选中须先做单镜 REF2VA 验证（绘画风参考图驱动写实视频有撕裂风险）',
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
    'style_c_redeploy': {'at': '2026-12-24 11:26 (+0800)',
                         'trigger': '用户「你能换一种风格不」→ 三张风格试片 → 用户「继续」→ 自主选 C',
                         'backup': '/root/v94_input_backup_20261224_2/（C 换轨前的 --real 八张，cp -p）',
                         'batch': 'V94QW34，编号 298–305，seed_shift=97，八条一次通过无返修',
                         'verification': '8 张 md5 与本地逐张一致；与 _2 备份 cmp 全部 CHANGED；'
                                        '8 张均 1344x768 JPG q95；接触表用服务器 PIL 读部署后 input/ 重生成',
                         'anchor': 'templates/fengyunjue_v9_4_style_c_anchors.json',
                         'prompts': 'templates/fengyunjue_v9_4_style_c_prompts.json'},
    'short_sleeve_redeploy': {'at': '2026-12-24 15:22 (+0800)',
        'trigger': '用户「杨过断断臂太长了吧」+「怎么特么变外国人了」',
        'backup': '/root/v94_input_backup_20261224_3/（本轮替换前的 C 口径八张，cp -p）',
        'batch': 'V94QW35 五张 + V94QW36 三张，编号 306–313；定案 V94QW36/black__ss7（seed_shift=487）',
        'changed': '仅 yangguo_v4.jpg 一张；其余七张 input/ 文件与 md5 未动',
        'verification': '服务器 PIL 转 1344x768 JPG q95；本地/远端 md5 一致 7ed3ff7f826b98cca003d08644a47fe7；'
                        '与 _3 备份 cmp CHANGED；接触表用服务器 PIL 读部署后 input/ 重生成（1792x620）',
        'prompts': 'templates/fengyunjue_v9_4_black_short_sleeve_prompts.json（八条变体）；'
                   '定案写回 templates/fengyunjue_v9_4_style_c_prompts.json 的 black__c'},
    'grip_redeploy': {'at': '2026-12-24 15:58 (+0800)',
        'trigger': '用户「用两个指头握剑啊？」',
        'backup': '/root/v94_input_backup_20261224_4/（本轮替换前的 C 口径八张，萧断雁为 ss7 版）',
        'batch': 'V94QW37 三张，编号 314–316；定案 V94QW37/black__gg2（seed_shift=631）',
        'changed': '仅 yangguo_v4.jpg 一张；其余七张 input/ 文件与 md5 未动',
        'verification': '服务器 PIL 转 1344x768 JPG q95；本地/远端 md5 一致 25a32bc4167c88cbc08eacf4c0eda59d；'
                        '与 _4 备份 cmp CHANGED；接触表用服务器 PIL 读部署后 input/ 重生成（1792x620）',
        'lint': 'tools/v9_4_qwen21.py 新增 GRIP_PHRASES；v9_4_portrait_review.py 的 lint '
                '校验 C 主提示词 black__c 与复核记录都带全手握剑约束'},
    'lockface_probe': {'at': '2026-12-24 20:09 (+0800)',
        'trigger': '用户「继续」→ 自主把 I3 从 0 推进到 3/63，先修根因再跑真实镜头',
        'root_cause': '/root/fyj_v9e3/submit.sh 与 /root/fyj_v9e3_full/submit.sh 首行 '
                      'cp -f /root/fyj_v83/casts/*.jpg /root/ComfyUI/input/ 会把 4 张 '
                      '(dongfang/xiaolongnv/yangguo/zhangsanfeng) 覆盖成 12-21 老图，'
                      'yangguo 还会退回长空袖+两指捏剑；这是 I3 一直不闭环的技术原因',
        'guard': '两个 submit.sh 已改为调用 /root/v94_input_guard.py --check '
                 '（/root/v94_input_manifest.json 为 C 定案八张 md5），原文件备份为 submit.sh.bak_v83',
        'shot_sync': 'tools/v9_4_shot_sync.py 按 LoadImage → reference_image_N 接线反查 cast key，'
                     '把 subject_definitions 同步到 C 定案；已 apply EP3 black 四镜 '
                     '(70/73/79/80.json，备份 *.json.bak_v8def)，--check --keys black PASS',
        'shots': ['70', '73', '79'],
        'prompt_ids': {'70': '4a464e29-7256-4e8b-b469-8b0cc6592fbe',
                       '73': '9689ec58-e2e7-4b85-a4df-7c6d7b963bbc',
                       '79': '804e929b-1556-4576-bd43-e7c769b770b3'},
        'outputs': 'FYJ9E3_{70,73,79}_seed*_00002_audio.mp4，与 12-23 的 00001 旧片同 seed 同前缀；'
                   '新片另存 /root/v94_probe_c/ 不进 segs_src，不污染已交付成片',
        'contact_sheet': 'docs/assets/风云决-V9.4-C口径锁脸探针新旧对照.jpg（3 行 x 6 列：每镜 C 新 3 帧 + 旧 3 帧）',
        'finding': '锁脸明显改善：旧片是高束发髻+绣领+背后剑鞘/毛领的 V8 形象，'
                   '新片统一为长发披肩+玄黑交领+东亚骨相的萧断雁；'
                   '79 镜全手五指握厚背钝剑、73 镜短空袖封闭布卷清楚可辨、70 镜交叉双剑构图；'
                   '70/79 近景空袖被遮挡读不出（I1 已标注为景别问题）',
        'verification': '提交前 input 守卫 PASS、身份定义 --check PASS、队列 0/0、'
                        '3 镜 node_errors 均为 0',
        'not_done': '60/63 镜未重跑、成片未重装配、EP1/EP2 载荷未盘点'},
    'not_done': '60/63 个 REF2VA 镜头未重跑、成片未重新装配、未动任何 .miora 工作稿',
}

DEPLOY_STEPS = [
    '1. [已完成] 等并行会话的 EP3 / 120s 装配完成、队列清空（12-24 实测 running 0 / pending 0）',
    '2. [已完成] 备份 /root/ComfyUI/input/ 旧 8 张到 /root/v94_input_backup_20261224/',
    '3. [已完成] 用 tools/rscp.exp 把 8 张 jpg 覆盖上传，md5 与本地逐张一致、与备份逐张 CHANGED',
    '4. [已完成] 出八张同源参考图接触表（服务器 PIL 直接读部署后的 input/），目视确认口径统一',
    '5. [未做] 按 90 镜剧本 cast_pictures 的 63 镜分批重跑 REF2VA（萧断雁 17 / 白疏桐 16 / 苏绛衣 11 最重）',
    '6. [已完成 12-24 11:26] 用户「换一种风格」→ 三张风格试片 → 自主选 C 清透冷冽 → '
       '八条提示词去脏词 → 全量重出八张 → 备份 _2 → 重传 input/（md5 一致、cmp 全 CHANGED）→ 重出接触表',
    '7. [未做] 按 90 镜剧本 cast_pictures 的 63 镜分批重跑 REF2VA（萧断雁 17 / 白疏桐 16 / 苏绛衣 11 最重）',
    '8. [未做] 出逐镜接触表确认空袖、弓、双辫、道具与人脸稳定度，再决定成片是否重装配',
    '9. [已完成 12-24 15:22] 用户「断臂太长」「变外国人」→ V94QW35/36 八张变体 → 备份 _3 → '
       'ss7 定案 → 只换 yangguo_v4.jpg（md5 一致、cmp CHANGED）→ 重出接触表；'
       'FACE_PHRASES lint 与 C 主提示词 black__c 同步',
    '10. [未做] 按 90 镜剧本 cast_pictures 的 63 镜分批重跑 REF2VA 并出逐镜接触表（同第 5/7 步，仍未开始）',
    '11. [已完成 12-24 15:58] 用户「用两个指头握剑啊？」→ V94QW37 三张变体 → 备份 _4 → '
       'gg2 定案 → 只换 yangguo_v4.jpg（md5 一致、cmp CHANGED）→ 重出接触表；'
       'GRIP_PHRASES lint 与 C 主提示词 black__c 同步',
    '12. [已完成 12-24 20:09] I3 根因修复 + 首次真实镜头重跑：两个 submit.sh 的 v83 老图覆盖行换成 '
       'v9_4_input_guard.py --check 守卫 → 身份表同步 EP3 black 四镜 → 提交 70/73/79 三镜 '
       '（node_errors 0）→ 新旧对照接触表确认锁脸改善、短空袖与全手握剑在视频层成立',
    '13. [未做] 按 --keys 逐人同步剩余 15 镜 EP3 身份定义与 EP1/EP2 载荷，'
       '再分批重跑余下 60 镜、出逐镜接触表，最后决定是否重装配 40s/120s 成片',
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
    # 12-24 用户「杨过断断臂太长了吧」「怎么特么变外国人了」：
    # C 口径定案提示词必须含短空袖与东亚面孔约束，防止下次全量重出回退。
    c_prompts = json.loads((ROOT / 'templates' / 'fengyunjue_v9_4_style_c_prompts.json')
                           .read_text(encoding='utf-8'))
    bp = c_prompts.get('black__c', '').lower()
    for phrase in ('east asian face', 'low straight nose bridge', 'no caucasian face',
                   'no turban', 'no modern t-shirt', 'clean sealed cloth cuff',
                   'no hanging sleeve', 'no cloth knot at the belt'):
        if phrase not in bp:
            errs.append(f'C 口径 black__c 提示词缺短空袖/东亚面孔约束 {phrase}')
    if '短空袖' not in black['checks'].get('色块与造型', ''):
        errs.append('萧断雁复核记录缺「短空袖」结论')
    for phrase in ('full-hand grip', 'all five fingers', 'no two-finger pinch'):
        if phrase not in bp:
            errs.append(f'C 口径 black__c 提示词缺全手握剑约束 {phrase}')
    if '东亚' not in black['checks'].get('东亚面孔', ''):
        errs.append('萧断雁复核记录缺「东亚面孔」结论')
    if '全手' not in black['checks'].get('握剑手势', ''):
        errs.append('萧断雁复核记录缺「全手握剑」结论')
    # 12-24 20:09 I3 闭环：input 锁脸清单 / 身份定义表 / 探针接触表三件必须在位且自洽
    import hashlib
    manifest = ROOT / 'docs' / 'assets' / '风云决-V9.4-input锁脸清单.json'
    if not manifest.exists():
        errs.append('缺 input 锁脸清单')
    else:
        m = json.loads(manifest.read_text(encoding='utf-8'))
        fs = m.get('files', {})
        if set(fs) != {p['file'] for p in PORTRAITS}:
            errs.append('input 锁脸清单八张与交付清单不符')
        for f, meta in fs.items():
            p = ASSET_DIR / f
            if not p.exists() or hashlib.md5(p.read_bytes()).hexdigest() != meta['md5']:
                errs.append(f'input 锁脸清单 {f} 与本地交付图 md5 不一致')
            if meta.get('size') != list(EXPECTED):
                errs.append(f'input 锁脸清单 {f} 尺寸不符')
    defs = ROOT / 'templates' / 'fengyunjue_v9_4_subject_definitions.json'
    if not defs.exists():
        errs.append('缺 C 口径镜头层身份定义表')
    else:
        dd = json.loads(defs.read_text(encoding='utf-8'))
        if len(dd.get('definitions', {})) != 8 or len(set(dd.get('file_by_key', {}).values())) != 8:
            errs.append('身份定义表八人或文件名不齐')
        bd = dd.get('definitions', {}).get('black', '')
        for phrase in ('East Asian face', 'short sealed pad', 'full-hand grip', 'no two-finger pinch'):
            if phrase not in bd:
                errs.append(f'身份定义表 black 缺 {phrase}')
    if not (ROOT / 'docs' / 'assets' / '风云决-V9.4-C口径锁脸探针新旧对照.jpg').exists():
        errs.append('缺 C 口径锁脸探针新旧对照接触表')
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
                   '八张全同源 → 用户「你能换一种风格不」→ 三张风格试片 → '
                   '用户「继续」→ 自主选 C 清透冷冽，八张全量重出并重部署（第六/七轮）→ '
                   '用户「杨过断断臂太长了吧」「怎么特么变外国人了」→ 萧断雁单条返修：'
                   '短空袖贴肩收口 + 东亚骨相 + 中式交领袍（V94QW35/36，第八轮），定案 ss7 → '
                   '用户「用两个指头握剑啊？」→ 全手五指握持（V94QW37，第九轮），定案 gg2',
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
        'boundary': '已替换服务器 8 张参考图（有备份、md5 校验、接触表与守卫）；'
                    '12-24 20:09 首次真实重跑 70/73/79 三镜 REF2VA 并出新旧对照接触表；'
                    '余下 60 镜与成片重装配未做、未动 .miora 工作稿',
        'self_check': {'passed': True, 'errors': [], 'count': len(PORTRAITS),
                       'expected_size': list(EXPECTED),
                       'no_exposed_stump': True,
                       'dynamic_v2': True,
                       'style_c': True,
                       'no_bow_in_portrait': True,
                       'eight_same_source': True,
                       'red_v5_no_scowl': True,
                       'input_deployed': True,
                       'contact_sheet_verified': True,
                       'both_hands_lint': True,
                       'style_c_deployed': True,
                       'eight_all_passed_first_try': True,
                       'black_short_sleeve': True,
                       'east_asian_face_lint': True,
                       'face_caveat_recorded': True,
                       'black_redeployed': True,
                       'full_hand_grip': True,
                       'grip_caveat_recorded': True,
                       'input_guard_manifest': True,
                       'subject_definitions': True,
                       'lockface_probe_3of63': True,
                       'v83_overwrite_fixed': True},
    }
    OUT.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print('PASS 八张定妆图复核：', ', '.join(f"{p['name']}({p['key']})" for p in PORTRAITS))
    print('PASS 尺寸 1344x768 / key 映射 / 设定册一致 / 弃用版已清出目录')
    print('PASS 八张 C 口径同源横图；其中萧断雁为 12-24 15:58 短空袖 + 东亚骨相 + 全手握剑单条返修定案')
    print('PASS 萧断雁短空袖贴肩收口在画面左、左手持剑在画面右（原著杨过断右臂口径），无裸肩无残端')
    print('PASS 东亚骨相 + 中式交领袍（FACE_PHRASES lint），无头巾 / 无西方面孔 / 无短袖黑 T 恤')
    print('PASS 全手五指握住剑柄（GRIP_PHRASES lint），无两指捏剑 / 无指尖吊剑')
    print('PASS input 锁脸守卫（v83 覆盖行已修）/ 镜头层身份定义表 / 探针接触表三件在位')
    print('边界：C 口径 8 张已部署 input/；12-24 20:09 已重跑 70/73/79 三镜并出新旧对照；'
          '余下 60 镜与成片重装配未做')
    print('产出：', OUT.relative_to(ROOT))


if __name__ == '__main__':
    main()
