#!/usr/bin/env python3
"""build_fengyunjue_v3.py — 《风云决·侠影》V3 30 镜可执行账本生成器。

依据 docs/风云决-原片逐帧勘验与V3复刻设计.md：原片实测 39s / 30 镜 /
16:9 横屏 / 平均 1.3s 一镜 / 22 镜正脸大特写 / 任贤齐《风云决》卡点。

与 V2 山河意境蒙太奇的根本反转
--------------------------------
V2：9:16 竖屏、不露正脸、不拍打斗、只拍山河空镜、用雾藏 AI 短板。
V3：16:9 横屏、正脸大特写为主、1 秒级武姿碎片、暖金×青蓝港片光、
    用 FL2VA 首帧定妆图锁脸（每镜只写微动），动作靠硬切拼出。

用法
----
  python tools/build_fengyunjue_v3.py --out /tmp/wf_report/fyj_v3
  # 先提交 01/20/23 三个探针镜，验脸不崩再批量 30 镜
  # 服务器需先把 generated-images/*_16x9.png 上传到 ComfyUI/input/
  #   并命名为 heroine_v3.jpg / blade_v3.jpg
  # 若 FL2VA 报缺尾帧，加 --last-image-same（首尾同图，天然「微动」）
  # 若服务器不支持 FL2VA，退回 --mode t2va（锁脸能力下降）

产出：30 个 /prompt 账本 JSON、concat.sh 硬切脚本、manifest.json、README.txt。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE_API = ROOT / "templates" / "u11_api.json"

# ---------------------------------------------------------------------------
# V3 视觉宪法：全片共用，每镜只换 [主体+场景+动作] / [运镜] / [色调]
# ---------------------------------------------------------------------------
STYLE_HEAD = """A cinematic live-action wuxia film frame, photorealistic, real skin
texture with visible pores and fine peach fuzz, naturalistic period costume
with visible embroidery and real fabric weight, shot on 35mm film with subtle
grain, shallow depth of field, soft bokeh, gentle halation on highlights.
NOT game CG, NOT anime, NOT ink-wash painting, NOT plastic AI skin.

Warm amber lantern light and low golden backlight rim against cool blue night
and cold mist; soft-focus foreground, floating dust motes, thin gauze, light
bloom; dark areas retain detail rather than crushed black.

FRONTAL or three-quarter CLOSE-UP with the face fully visible and evenly lit,
eyes sharp and expressive, detailed period hair ornament. When a first-frame
portrait is supplied, the SAME face, SAME costume and SAME hair ornament must
be preserved for the whole clip."""

PALETTES = {
    "warm": """Warm palette: amber lantern glow, golden backlight, faded ochre,
warm dust haze, nostalgic and tender. Lanterns and crowd blur into soft amber
bokeh behind the face.""",
    "cold": """Cool palette: cool blue night, teal-grey mist, desaturated blue
stone, a single thin warm rim of dawn. Quiet and lonely without being a
painting.""",
    "clash": """Cold-warm contrast: glowing amber-red lanterns and warm window
light against cold blue wet flagstones and blue mist; reflections shiver on
wet ground. This collision is the source of the expensive cinematic look.""",
    "gold": """Golden shafts of low sun cutting THROUGH tree branches or winter
mist, dust motes floating in the light, a fine golden rim on hair and
shoulders against cool shadow.""",
}

MOTION_AND_NEG = """ONE small continuous motion only — eyes lift slowly, a
stray strand of hair crosses the cheek, a sleeve hem or tassel sways, a
half-step turn, a hand rises to the sword hilt and holds. Slow, unhurried,
never frozen. The camera makes ONE slow move. No full-body acrobatics inside
one shot; action is assembled by hard cuts in post.

Negative: no face swap, no changing costume or hair ornament, no extra
limbs/fingers, no deformed hands, no magic glow, no glowing runes, no
colourful sword trails, no high-saturation neon, no text, no subtitles, no
watermark, no dialogue, no singing, no score, no flicker, no frame jump,
no pose-down, no hang still. Stable, fluid, cinematic."""

AUDIO_BASE = """Ambient only at very low level: faint wind, soft fabric rustle,
distant crowd or hooves. No dialogue, no singing, no music (the song is added
in post)."""

# ---------------------------------------------------------------------------
# 30 镜镜头表，对齐原片实测切点节奏（约 40s，逐镜对齐节奏而非逐帧复制）
# 字段: (id, 目标秒, 首帧角色, 景别, 色调, 主体+场景+唯一动作, 运镜)
#   role: heroine=女侠定妆_16x9 / blade=刀客定妆_16x9 / none=不用首帧(T2VA)
# ---------------------------------------------------------------------------
SHOTS = [
    ("01", 3.7, "heroine", "近", "warm",
     "The same young swordswoman stands before an old carved paifang gate on a lantern-lit street, facing camera with a calm steady gaze; a few strands of hair and her collar embroidery stir slightly, the crowd and amber lanterns behind her dissolve into soft bokeh.",
     "Medium close-up, one very slow push-in."),
    ("02", 1.2, "none", "中", "clash",
     "A woman in a deep crimson travelling robe turns back over her shoulder in a snowy grove, crimson cape lifting; cold blue snow against one warm shaft of low sun.",
     "Medium shot, one slow lateral drift."),
    ("03", 1.0, "none", "中", "cold",
     "Two robed figures in crimson and off-white cross past each other in falling snow, sleeves brushing, neither stops.",
     "Medium shot, near-static with one almost imperceptible drift."),
    ("04", 0.8, "none", "中", "cold",
     "A dark-clad swordsman leaps upward through snow-laden branches, captured at the apex of the rise, cloak snapping.",
     "Medium low-angle shot, static."),
    ("05", 1.4, "none", "中", "gold",
     "Two figures cross in mid-air above a snowy clearing, one sleeve sweeping across frame; golden light shaft through bare branches, snow spray hanging in the air.",
     "Medium shot, one slow lateral drift."),
    ("06", 2.0, "none", "空", "cold",
     "A sea of clouds rolls slowly past the upturned eaves of a mountain temple, nothing else in frame; a breath shot between faces.",
     "Extreme wide vista, one very slow pull-back."),
    ("07", 0.8, "none", "特", "warm",
     "A young wanderer in plain dark cloth lifts his eyes to camera, a clean frontal close-up, warm lamp light on one cheek.",
     "Tight close-up, static."),
    ("08", 1.0, "blade", "中", "warm",
     "The same black-clad swordsman with the wide conical hat turns slightly under a covered corridor, one hand resting near the hilt; amber lanterns blur behind him.",
     "Medium shot, one very slow push-in."),
    ("09", 1.0, "heroine", "特", "warm",
     "The same woman's face behind a drift of thin gauze, eyes lowering then lifting a fraction, soft window light and fine dust in the air.",
     "Tight close-up, static with one very slow focus drift."),
    ("10", 1.0, "none", "特", "warm",
     "Close-up of a woman's hands over the strings of an old guqin, one finger pressing a string, pale sleeve and silver bracelet, shallow focus.",
     "Macro close-up, static."),
    ("11", 1.4, "none", "转", "warm",
     "A crimson silk sleeve sweeps across the entire lens from left to right, briefly filling the frame with soft red fabric and warm light, used as a foreground wipe transition.",
     "Static camera, fabric motion only."),
    ("12", 0.8, "blade", "特", "cold",
     "Extreme close-up of the same man's eyes and the bridge of his nose, then his hand rises to the sword hilt and holds; cold blue rim light, a thin warm edge on the cheek.",
     "Extreme close-up, static."),
    ("13", 1.4, "none", "远", "cold",
     "A distant archer silhouette beside tall ship masts and rigging under a pale blue-grey sky, tiny in frame.",
     "Extreme wide low-angle vista, one very slow crane-up."),
    ("14", 1.2, "none", "空", "cold",
     "A hawk glides past the finial of an old pagoda against a cool dawn sky, a few clouds moving slowly.",
     "Wide static shot, bird motion only."),
    ("15", 0.8, "heroine", "特", "warm",
     "A soft out-of-focus warm foreground clears to reveal the same woman's face, eyes meeting camera; amber bokeh behind.",
     "Tight close-up, one very slow focus pull."),
    ("16", 0.8, "heroine", "特", "gold",
     "The same woman in a very tight portrait, bead tassels and hair ornaments catching golden backlight, her eyes shift a fraction and a tassel sways.",
     "Extreme close-up, static."),
    ("17", 2.0, "heroine", "近", "clash",
     "The same woman at the bow of a boat looks back with the faintest smile, cool blue river mist behind her and one warm lantern at the frame edge; hair stirs.",
     "Medium close-up, one very slow push-in."),
    ("18", 2.2, "none", "中", "cold",
     "A woman in off-white wide sleeves lifts both sleeves slowly at the misty water's edge, fabric and fog moving together.",
     "Medium shot, one slow lateral drift."),
    ("19", 1.4, "heroine", "特", "gold",
     "The same woman turns her head back toward camera, a single loose strand of hair crossing her cheek, golden rim on her hair.",
     "Tight close-up, static."),
    ("20", 1.2, "blade", "中", "gold",
     "The same black-clad swordsman holds a wuxia opening stance in a winter grove, one hand raised to brow level and held; golden light shafts cut THROUGH bare branches, cold mist at his feet.",
     "Medium shot, almost static with one very slow push-in."),
    ("21", 1.4, "blade", "中", "clash",
     "The same man on a night street angles a drawn straight jian down across his body, lantern warmth on one side and cold blue mist on the other, cloak hem swaying.",
     "Medium low-angle shot, one slow lateral drift."),
    ("22", 0.8, "none", "近", "cold",
     "A figure in off-white turns a three-quarter profile toward camera, cool blue light, hair lifting slightly.",
     "Close-up, static."),
    ("23", 0.8, "none", "中", "warm",
     "Two figures in off-white and blue robes meet palm-to-palm for one instant, sleeves billowing, lantern-lit street behind; nothing before or after, one second fragment.",
     "Medium shot, static."),
    ("24", 1.4, "none", "近", "warm",
     "A woman in off-white stands beside a great bronze temple bell among warm lanterns, eyes lowered, dust motes in the light.",
     "Medium close-up, one very slow push-in."),
    ("25", 0.8, "blade", "特", "cold",
     "The same man's face in a hard frontal close-up, jaw set and eyes sharp, cold blue key light with a thin warm edge.",
     "Tight close-up, static."),
    ("26", 1.0, "none", "中", "warm",
     "Three or four dark-robed figures sweep past each other in a lantern-lit courtyard, a brief churn of sleeves and dust, no complete exchange shown.",
     "Medium shot, one slow lateral drift."),
    ("27", 1.8, "none", "中", "clash",
     "A crimson-robed woman and a black-clad man cross at close quarters, her sleeve cutting the frame, warm lantern against cold blue mist.",
     "Medium shot, one very slow push-in."),
    ("28", 1.8, "blade", "近", "warm",
     "The same man at a writing desk lifts his eyes from a scroll toward camera, warm lamp light and drifting dust, an unhurried quiet beat.",
     "Medium close-up, static."),
    ("29", 2.0, "blade", "特", "gold",
     "The same man's face in a final frontal close-up, golden backlight tracing his hair and shoulder, a single strand of hair stirring.",
     "Tight close-up, one very slow push-in."),
    ("30", 1.2, "none", "近", "warm",
     "A man and a woman sit close together on a rooftop at dusk sharing one cup, leaning slightly toward each other, warm lamplight and soft haze; the closing frame.",
     "Medium close-up, static with one almost imperceptible drift."),
]

ROLE_IMAGE = {"heroine": "heroine_v3.jpg", "blade": "blade_v3.jpg"}

# FL2VA 只保留节点 11（首帧）；这些是媒体/音色占位节点，删掉避免悬空引用
MEDIA_NODES = {"12", "13", "25", "26", "27",
               "31", "32", "33", "34", "35", "36", "37", "38", "39"}


def validate_refs(d: dict) -> None:
    """零悬空引用校验：inputs 里 ['<node_id>', n] 必须指向存在的节点。"""
    bad = []
    for nid, node in d.items():
        for key, val in node.get("inputs", {}).items():
            if isinstance(val, list) and len(val) == 2 and isinstance(val[0], str) \
                    and val[0].isdigit() and val[0] not in d:
                bad.append(f"node {nid}.{key} -> missing {val[0]}")
    if bad:
        raise SystemExit("悬空引用: " + "; ".join(bad))


def build_one(shot, args, idx: int) -> dict:
    cid, secs, role, kind, palette, subject, camera = shot
    d = json.loads(BASE_API.read_text())
    n10 = d["10"]["inputs"]

    prompt = (f"{STYLE_HEAD}\n\n{PALETTES[palette]}\n\n"
              f"{subject}\n\n{camera}\n\n"
              f"{MOTION_AND_NEG}\n\n{AUDIO_BASE}")

    use_fl2va = (args.mode == "fl2va" and role in ROLE_IMAGE)
    n10["mode"] = "FL2VA" if use_fl2va else "T2VA"
    n10["prompt"] = prompt
    n10["duration"] = args.duration
    # V3：16:9 横屏，锁 1344x768（与服务器 sample_width/height 默认值一致）
    n10["aspect_ratio"] = "16:9"
    n10["resolution_preset"] = "768p H3"
    n10["width"] = 1344
    n10["height"] = 768
    n10["seed"] = args.seed_base + idx
    n10["voice_mode"] = "none"
    n10["performance_preset"] = "质量优先二采样"
    n10["sampling_method"] = "standard"
    n10["community_lora_profile"] = "continuity"   # 治「莫名停顿」，不上 combat
    n10["postprocess_mode"] = "ai_upscale"
    n10["motion_smoothing"] = "off"

    if use_fl2va:
        d["11"]["inputs"]["image"] = ROLE_IMAGE[role]
        if args.last_image_same:
            # 首尾同图 → 模型只让首帧微动，正好是 V3 要的「定妆图 + 微动」
            d["12"] = {"class_type": "LoadImage",
                       "inputs": {"image": ROLE_IMAGE[role]},
                       "_meta": {"title": "API 尾帧图片（同首帧）"}}
        for nid in MEDIA_NODES:
            if nid != "12" or not args.last_image_same:
                d.pop(nid, None)
        for k in [k for k in list(n10) if k.startswith("reference_image")]:
            n10.pop(k, None)
        if not args.last_image_same:
            n10.pop("last_image", None)
    else:
        for k in [k for k in list(n10) if k.startswith("first_image") or
                  k.startswith("last_image") or k.startswith("reference_image")]:
            n10.pop(k, None)
        for nid in MEDIA_NODES | {"11"}:
            d.pop(nid, None)

    # 27 号音色桥被删，16 号不能再引用它
    if "27" not in d:
        d["16"]["inputs"].pop("generated_voice_audio", None)

    d["18"]["inputs"]["noise_seed"] = args.seed_base + idx
    d["24"]["inputs"]["filename_prefix"] = f"FYJ_{cid}"
    validate_refs(d)
    return d


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("/tmp/wf_report/fyj_v3"))
    p.add_argument("--duration", type=int, default=4,
                   help="H3 最小 4s；每镜后期裁到目标秒")
    p.add_argument("--seed-base", type=int, default=20261214)
    p.add_argument("--mode", choices=["fl2va", "t2va"], default="fl2va",
                   help="fl2va=定妆图作首帧锁脸（默认）；t2va=纯文生（锁脸弱）")
    p.add_argument("--last-image-same", action="store_true",
                   help="首尾同图；FL2VA 报缺尾帧时开启")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    manifest = {"design": "风云决·侠影 V3",
                "reference": "docs/风云决-原片逐帧勘验与V3复刻设计.md",
                "mode": args.mode, "aspect": "16:9", "resolution": [1344, 768],
                "gen_duration": args.duration, "seed_base": args.seed_base,
                "profile": "continuity", "shots": []}

    for idx, shot in enumerate(SHOTS):
        cid, secs, role, kind, palette, subject, camera = shot
        api = build_one(shot, args, idx)
        (args.out / f"{cid}.json").write_text(json.dumps(api, ensure_ascii=False, indent=2))
        first = ROLE_IMAGE.get(role) if args.mode == "fl2va" else None
        manifest["shots"].append({
            "id": cid, "target_sec": secs, "kind": kind, "palette": palette,
            "first_image": first, "seed": args.seed_base + idx,
            "subject": subject.strip(), "camera": camera.strip()})
        print(f"wrote {cid}.json  kind={kind:2s} palette={palette:5s} "
              f"first={first or '-':16s} target={secs}s seed={args.seed_base+idx}")

    (args.out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2))

    # 硬切拼接：跳过最不稳的起始 0.3s，裁到目标秒，无叠化无淡入淡出
    lines = ["#!/bin/bash",
             "# 《风云决·侠影》V3 硬切拼接。16:9 横屏，配《风云决》在剪辑软件里卡点。",
             "# 每片 >=4s，裁到 0.8-3.7s；硬切，不加转场（叠化会暴露 AI 帧漂移）。",
             "set -e", 'cd "$(dirname "$0")"', ""]
    for cid, secs, *_ in SHOTS:
        lines.append(f"ffmpeg -y -ss 0.3 -i {cid}.mp4 -t {secs} -an "
                     f"-c:v libx264 -crf 16 -preset medium -pix_fmt yuv420p "
                     f"-r 24 {cid}_cut.mp4")
    lines += ["", "cat > list.txt <<'LIST'"]
    lines += [f"file '{cid}_cut.mp4'" for cid, *_ in SHOTS]
    lines += ["LIST", "ffmpeg -y -f concat -safe 0 -i list.txt -c copy fengyunjue_v3.mp4",
              "echo 'built fengyunjue_v3.mp4'", ""]
    (args.out / "concat.sh").write_text("\n".join(lines))

    total = sum(s[1] for s in SHOTS)
    (args.out / "README.txt").write_text(
        "《风云决·侠影》V3 — 30 镜 / 16:9 横屏 / 约 %.1fs\n\n"
        "1) 上传定妆图到服务器 ComfyUI/input/：\n"
        "   generated-images/女侠定妆_16x9.png -> heroine_v3.jpg (JPEG q95)\n"
        "   generated-images/刀客定妆_16x9.png -> blade_v3.jpg (JPEG q95)\n"
        "   ⚠ 网关禁用 scp/SFTP 且单命令体积有限，大文件走 tools/rput_b64.exp 分块传；\n"
        "     一键脚本见 tools/go_v3_probe.sh。\n"
        "   （原竖图右下角有 AI 水印，_16x9 版本已裁成 16:9 且不含水印）\n"
        "2) 先提交 3 个探针镜：01 正脸大特写 / 20 起手式 / 23 双人交手。\n"
        "   验收：脸不换、皮肤不塑料、手不畸、动作一秒就切走。\n"
        "3) 通过后批量提交 30 个账本到 ComfyUI /prompt。\n"
        "   ⚠ 按实际 job / 队列状态判定完成，每批独立输出目录与 job id；\n"
        "     不要按固定文件数轮询（旧 monitor_cuts.sh 因此空转 4h TIMEOUT）。\n"
        "4) 收集 FYJ_XX_*.mp4 为本目录 01.mp4 .. 30.mp4，跑 concat.sh 硬切。\n"
        "5) 后期：铺任贤齐《风云决》卡鼓点、加书法体金庸名句字幕 / 开场\n"
        "   「你们怎么可以对张真人这么无礼？」台词采样、统一调色、轻颗粒。\n\n"
        "切勿在提示词里写「切镜 / 台词 / 字幕」——全是后期动作。\n"
        "若 FL2VA 报缺尾帧，重新生成时加 --last-image-same；\n"
        "若服务器不支持 FL2VA，退回 --mode t2va（锁脸能力下降）。\n" % total)

    print(f"wrote concat.sh / manifest.json / README.txt  total={total}s "
          f"fl2va_shots={sum(1 for s in SHOTS if s[2] in ROLE_IMAGE) if args.mode=='fl2va' else 0}")


if __name__ == "__main__":
    main()
