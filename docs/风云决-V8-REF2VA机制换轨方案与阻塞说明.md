# 《风云决·群侠》V8：REF2VA 机制换轨方案与当前阻塞

> 2026-12-21。用户在看完 V7.8 120s 全片后给出「感觉视频很垃圾」，随后在方向选择中
> 明确选了**换定妆首帧机制**。本文档记录诊断证据、机制选择、已完成的本地工程、
> 以及唯一阻塞项。

## 1. 为什么 V7.8 仍然不行：机制错配

按 0.25s 间隔重抽 V7.8 全片五段连续帧（`docs/assets/风云决-V7.9-诊断-*段0.25s连续帧.jpg`），
不靠 1s 接触表缩略图下结论：

| 时间 | 实际画面 | 问题 |
|---|---|---|
| 0–3.75s | 同一红衣女子站在灯笼街，4 秒几乎不动，只缓慢推镜 | 单镜内部静止 |
| 15.0–15.25s | 纯红空镜 | 无信息帧 |
| 15.5–17.5s | 戴帽男子持横杆 → 红衣男子拉弓 → 17.75s 过曝亮斑 | 身份不稳、原片此处为女子侧脸 |
| 44–48s | 左右两条巨大虚化黑影，人物缩在中间很小 | 前景虚化成主菜 |
| 70–74s | 巨大马头虚化前景 → 弓弦特写 → 一人蹲着挥袖 → 五人整齐一排 | 人偶群感复发 |
| 117.75–120s | 一排背影站定 2.25 秒 | 「错落走进」没演出来 |

**根因**：原片是**剪辑作品**——把画质稳定的既有素材按平均 1.3s 切开，靠
「同一张脸反复出现 + 相邻镜有接续」产生武侠片感；我们 120s 是 **90 个独立零首帧
T2VA 片段**，每镜从零抽脸、重新布光、重新构图。本质是「90 张互不相干的明信片」，
调提示词和色彩无法改变这一点。派生问题：切点抄了原片 dur 但单镜内部几乎不动；
原片 8/30 镜的前景虚化是配菜，我们 60/60 镜强制（V7.8 只给 12 镜松绑）；
角色锚只覆盖 12/90 镜；动作词仍是抽象姿态。

此前把「对齐原片」做成对齐亮度饱和度（105.37 vs 105.57），是给明信片调色。

## 2. 为什么选 REF2VA 而不是重走 I2VA

- V7 曾用 **24 个静态定妆首帧 I2VA**：定妆图是正面半身微笑像，模型从静态构图出发，
  动作被压掉。
- V7.1 削到 **9 个 I2VA 与 21 个 T2VA 混拼**：定妆首帧的实拍浓调与 T2VA 高调柔光
  硬拼，画风不一致。
- V7.2 起全砍成零首帧 T2VA，一路到 V7.8。

**V8 选 REF2VA**：`templates/u11_api.json` 节点 2 已装
`minimax_h3_hybrid_fl2va_ref2va_b25-49-int8.safetensors`（U22 混合底模），
导演节点 `mode` 枚举原生含 REF2VA，参考图槽 `reference_image_1..9` 对应
LoadImage 节点 31–39 已就位。`nodes/director.py:752` 的 REF2VA 分支把参考图作为
**身份/服装/空间连续性约束**而非硬端点；`nodes/prompting.py` 的
`build_reference_prompt` 明确写 `do not auto-assign first or last frame`、
`preserve identity, clothing, and spatial continuity`。

即：**脸被锁住，但构图与动作自由生成**——同时避开「每镜换脸」和「静态首帧压动作」。

## 3. 四个固定造型

沿用 `docs/assets/V4群侠定妆/` 已有定妆图（V7.1 的 9 个 I2VA 用过并成功出片，
短名已在 ComfyUI `input/` 下）：

| Picture | 定妆图 | 造型 |
|---|---|---|
| 1 | `dongfang_v4.jpg` | 红黑：绯红绣袍、黑披风、高髻花钿珠钗、细剑 |
| 2 | `xiaolongnv_v4.jpg` | 素白银簪：素白宽袖、单银簪、细剑 |
| 3 | `yangguo_v4.jpg` | 黑衣散发：深色劲装、高束发、长剑 |
| 4 | `zhangsanfeng_v4.jpg` | 白发道袍：黑白宽袍、拂尘 |

对应原片勘验的四个色块身份证。`ROLE2PIC` 把 30 镜的 `role` 归并到这 4 个造型，
`DUAL` 给 20/23/26/28 四个群像镜并置两个造型，空镜用 `NO_ROLE_FALLBACK`
带主调造型做色彩与空间连续性参照。逐镜造型分布：red 10 / white 9 / black 12 / taoist 2。

## 4. 已完成的本地工程

| 文件 | 作用 |
|---|---|
| `tools/v7_9_motion_probe.py` | 五段 0.25s 连续帧诊断 |
| `tools/v8_build_ref2va.py` | 30 镜 REF2VA 六段式提示词编译器 |
| `tools/v8_build_ledger.py` | ComfyUI /prompt 账本构建器（REF2VA 参考槽分支） |
| `templates/fengyunjue_v8_39s_ref2va_shots.json` | 30 镜机器可读镜头表 |

提示词层继承 V7.8 已验证的三条修法：风格宪法瘦身（虚化前景降级为按景别的具体
可见元素）、负面句按正文裁剪、`spin/sweep/arc/turn/sleeve-swinging` 改
「主体＋部位＋方向＋接触点＋环境回应」的一次性动作（`CLEAN` 正则 +
`CORE_OVERRIDE` 对 8 个关键镜精确枚举画面内容）。接续锚沿用 `link` 三型。

**自检**：`h3_prompt.py check --mode ref2va --duration 4` → **30/30 通过，
0 error / 0 warning**。六段式含 `subject_definitions:` 与 `detailed_description:`，
会被 `is_structured_reference_prompt` 命中，走 `_augment_structured_prompt` 增强
而非被 `build_reference_prompt` 重建。

**账本**：`output/v8_probe/`（8 镜，前缀 `FYJ8P`）、`output/v8_full/`（30 镜，
前缀 `FYJ8`）。`validate_refs` 零悬空引用；11/12 首尾帧节点删除，
`first_image`/`last_image` 键移除，只保留 1–3 个 `reference_image_N` 槽
（探针 8 镜各 1 张；全量 27 镜 1 张、3 镜 2 张）。

**探针 8 镜**：01、02、07、08、09、12、21、29 —— 覆盖 3 个造型、同造型重复镜
（验证同一张脸能否复现）、特写/疾行/剑起势（验证动作不被压掉、不转圈）。

## 5. 唯一阻塞：GPU 实例未运行

三次 `rssh.exp` 重试均为 `Connection closed by 198.18.8.221 port 24312`，
AutoDL 实例（`connect.bjb1.seetacloud.com:24312`）已关机/释放，
ComfyUI 6006 端口自然也不可达。**本地已备好，等实例恢复即可执行**：

- `/tmp/wf_report/v8_pack.tgz`：8 镜探针账本 + `casts/` 四张定妆图（1.5M）
- `/tmp/wf_report/v8_submit.sh`：远端提交脚本，先把定妆图复制进
  `/root/ComfyUI/input/`，再逐镜 POST `/prompt`（6006），打印队列与 ERR_COUNT
- `/tmp/wf_report/monitor_v8.sh`：按 `FYJ8P_*.mp4` 文件数判终态（不用 prompt_id，
  避免 history 清空误报），8 镜出齐退出

恢复后执行顺序：

```bash
cd /tmp/wf_report
expect rssh.exp "mkdir -p /root/fyj_v8"
expect rput_b64.exp <v8_pack.tgz 的 b64> /root/fyj_v8/pack.tgz
expect rput_b64.exp <v8_submit.sh 的 b64> /root/fyj_v8/submit.sh
expect rssh.exp "bash /root/fyj_v8/submit.sh"
bash monitor_v8.sh            # 后台
```

探针出齐后必须先做**原片 / V7.8 / V8 三行逐帧并排**，重点验两件事：
同一造型跨镜是否真是同一张脸、`21` 的长剑起势是否还是转圈。过了再提交
`output/v8_full/` 的 30 镜并拼 39s 验证片；没过就只调参考图绑定与六段式
`retention_analysis` 强度，不再回头调色彩 LUT。

## 6. 备选（本次未采用）

若 REF2VA 的 U22 quality route 在实例上不稳，可退回统一 I2VA 但**必须先把定妆图
改造成带动作起势的 16:9 图**（而非静态半身像），并全片统一 I2VA 不混拼。
REF2VA 的 `reference_image_1..9` 也支持一次挂 4 张定妆图、群像镜用
`<Picture 1>`~`<Picture 4>` 分别绑定四个造型，可作为探针通过后的增强。
