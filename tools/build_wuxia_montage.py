#!/usr/bin/env python3
"""《山河·武侠梦》国风意境蒙太奇镜头表生成器。

对标抖音「嘟嘟ai《世人皆有武侠梦》#风云决」一类国风武侠意象卡点片，
以及站外被逐镜拆解的 51 秒 / 22 镜武侠蒙太奇配方。

与前几版的根本区别
------------------
前六版《断刃》死磕打斗，第七版《风沙渡》把「武侠梦」窄化成
「一个客栈里两个人交锋定格」——都不是用户要的「整体国风武侠的绝美」。
这一版推倒重来，做『走遍山河的意境蒙太奇』：

* 一镜一景：16 个不同地理坐标，硬切，不写「切镜」进提示词。
* 三层构图交替：单人肖像 / 群像行旅 / 山河大全景。
  用户明确指出「不一定一人一镜，还可以是群像」——群像正是江湖气来源。
* 冷暖撞色：冷蓝（雪夜/云海/湖畔）× 暖金（秋叶/灯笼/落日/尘沙）。
* 用光影雾背影藏住 AI 短板：不露正脸、不给正面大特写、不做复杂打斗、
  慢动作只给衣袂/发丝/雪/落叶/水雾，人不做大幅肢体动作。
* 关键修正：写「持续缓慢运动 gentle continuous motion」，绝不写
  `hang still / no one is moving`——上一版因此变成双人静止顶牛。
* 不锁同一张脸：这类片是「世人皆有武侠梦」的群像，不同人不同地方，
  靠统一色调与光影语法串联，不靠角色一致性。

画幅 9:16 竖屏（抖音手法）。关掉武戏 LoRA（会把画面往对峙打斗推），
只留 continuity 动作连续性修复 LoRA（专治「莫名停顿」）。

Usage:
  python tools/build_wuxia_montage.py --out /tmp/wf_report/wuxia_montage
  # 先提交探针镜 01/02/03 验证画风，再批量提交全部，最后跑 concat.sh
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE_API = ROOT / "templates" / "u11_api.json"

# ---------------------------------------------------------------------------
# 全片统一视觉宪法：每镜原样粘贴，只有 [SCENE] / [SUBJECT] / [ACTION] /
# [CAMERA] / [PALETTE] 变化。靠这套语法把 16 个不同场景焊成一条片。
# ---------------------------------------------------------------------------
STYLE_HEAD = """A cinematic live-action wuxia montage frame, photorealistic,
naturalistic period costumes with real fabric weight and detailed physical
textures, shot on 35mm film with subtle grain, atmospheric perspective
(distant layers fade to soft grey), shallow depth of field.
NOT game CG, NOT anime, NOT ink-wash cartoon, NOT oversaturated.

Side-backlit 45-degree rim light tracing hair and shoulder edges, volumetric
fog in soft layers, Tyndall light shafts cutting THROUGH structure (through
bamboo leaves / cloud / mist / window lattice / lantern gaps), dark areas
retain detail rather than crushed black.

Faces are never fully shown: the figure is a back view, a three-quarter
profile, hidden under a low conical hat or a face veil, or reduced to a
silhouette. No frontal face close-up. Weapons, if present, are only a sheathed
straight narrow jian at the waist; no drawn blades, no clashing, no fighting.
"""

PALETTES = {
    "cold": """Cold palette: desaturated blue-grey and cold blue snow / river
mist / sea-of-clouds, faint cyan-grey, a single thin warm rim of dawn light.
Quiet, vast, lonely, ink-wash calm without being a painting.""",
    "warm": """Warm palette: warm golden autumn leaves, amber lantern light,
dust-gold haze over the grassland, faded ochre, low-angle golden backlight
with floating dust motes in the light shaft. Nostalgic, epic, tender.""",
    "clash": """Cold-warm contrast: cold blue stone alley, wet flagstones and
blue mist against rows of glowing amber-red lanterns and warm window light —
the two colour systems collide in one frame, reflections shivering on wet
ground. This contrast is the source of the cinematic 'expensive' look.""",
}

# 持续缓慢运动 + 防崩后缀。上一版写 frozen/hang still 导致两人顶牛，这里反向写死。
MOTION_AND_NEG = """Gentle, continuous, unhurried motion throughout — only
sleeves, hair, drifting snow, falling leaves, mist, water ripples, dust motes
and light move slowly; the figure holds one calm posture and barely moves.
The camera makes ONE slow move. Nothing freezes, nothing stops, no pose-down.

Negative: no frontal face close-up, no complex fighting, no grappling, no
blade clash, no magic glow, no glowing runes, no colourful sword trails, no
high-saturation neon, no extra limbs, no extra fingers, no deformed body,
no face/costume/weapon swap, no flicker, no frame jumps, no text, no
subtitles, no watermark, no dialogue. Stable, fluid, cinematic, serene."""

AUDIO_BASE = """Ambient stereo only: low wind, soft fabric rustle, distant
water or hooves, one far-off xun / dizi flute note. No dialogue, no singing,
no score (music is added in post)."""

# ---------------------------------------------------------------------------
# 16 镜镜头表。字段：(id, 建议碎镜秒数, 构图类别, 色调, 主体+场景+动作, 运镜, seed后缀)
# 三层构图 s=solo 单人 / g=group 群像 / v=vista 山河大全景，按 2-3 秒节奏交替。
# ---------------------------------------------------------------------------
SHOTS = [
    ("01", 2.2, "s", "cold",
     "A lone wanderer in layered off-white Song-style robes, black hair half-tied, seen from behind in three-quarter profile, stands still in falling snow at night; only long hair, wide sleeves and snowflakes drift slowly on the wind.",
     "Medium close shot from behind, one very slow dolly-in.", 0),

    ("02", 2.6, "v", "cold",
     "A lone white-robed swordsman, small in frame, stands on a bare cliff stone above a churning sea of clouds, back to camera; faint snow mountains and the silhouette of a cloud-wrapped mountain gate / palace eaves far behind. Sleeves and hair lift on a strong high wind, cloud sea rolls slowly.",
     "Extreme wide low-angle vista, one very slow crane-up; the figure is tiny, the mountains immense.", 1),

    ("03", 2.4, "g", "warm",
     "A tight formation of three robed riders on three separate horses sweeps across a golden steppe at low sunset, three distinct figures and three distinct horses each clearly countable and small in frame, dust-gold haze rising behind them, manes and cloak hems streaming, distant folded hills. Faces indistinct, no one fighting.",
     "Wide lateral tracking shot, camera glides parallel to the riders.", 2),

    ("04", 2.0, "s", "cold",
     "A lone figure in grey-green robe walks slowly away through a deep misty bamboo grove at dawn, back view; Tyndall light shafts cut through bamboo leaves and drift as the leaves stir, thin fog streams horizontally between the stalks.",
     "Medium tracking shot from behind, slow steady back-follow.", 3),

    ("05", 1.8, "s", "warm",
     "A young wanderer's three-quarter profile half-hidden behind a branch of pale blossom, eyes lifting slightly; a few petals fall slowly through a warm shaft of light, hair stirs. Face mostly obscured by the branch and soft focus.",
     "Close-up, one very slow push-in, shallow focus on drifting petals.", 4),

    ("06", 2.4, "v", "warm",
     "A single rider crosses a vast empty wilderness at golden hour, tiny against enormous dunes of wind-blown grass, a long trail of dust-gold hanging in the air; low sun flares through the haze.",
     "Extreme wide vista, near-static with one almost imperceptible drift.", 5),

    ("07", 2.2, "s", "clash",
     "A conical-hatted traveller in a dark straw cape walks away down a narrow cold-blue stone alley hung with rows of glowing amber-red lanterns; wet flagstones mirror the lantern light, fine rain or snow drifts through, the cape hem sways gently. Back view, face hidden.",
     "Medium shot, slow steady back-follow, lantern reflections shivering on wet stone.", 6),

    ("08", 2.6, "v", "warm",
     "Suspended palace halls and temple eaves on a cliff above a sea of clouds at sunrise, backlit golden rim light, cloud waterfalls spilling slowly over terraces; a few tiny distant figures on the steps for scale. Architecture is the subject.",
     "Extreme wide vista, one very slow pull-back revealing more of the cloud sea.", 7),

    ("09", 2.0, "s", "warm",
     "A lone figure in a white cape stands under a canopy of golden autumn leaves in a quiet courtyard, back view; leaves detach and turn slowly in the air, dust motes float in a warm light shaft, cape hem breathes in the breeze.",
     "Medium shot, static with one very slow dolly-in.", 8),

    ("10", 2.2, "s", "cold",
     "A solitary boat and a reed-caped figure sit far out on a still misty lake at blue hour, side silhouette; thin fog slides over the water, faint ripple rings spread, distant reeds and low hills fade into grey.",
     "Wide shot, one very slow lateral drift.", 9),

    ("11", 2.6, "g", "cold",
     "Three riders rein in along a high cliff rim and look down over a vast river valley filled with morning mist, three distinct figures on three separate horses each clearly countable and small in frame, horses' manes and cloak hems stirring, cold fog below, a warm rim of sunrise on the far ridge. Faces indistinct.",
     "Extreme wide high-angle vista, slow crane-down toward the valley.", 10),

    ("12", 2.2, "g", "warm",
     "Weathered ancient city steps in late afternoon, a group of four or five travellers in period robes ascending and descending at an unhurried pace, several distinct figures each clearly countable and small in frame, long shadows, warm ochre stone, dust in the slanted light, a lived-in jianghu, no one fighting.",
     "Wide shot, static with one very slow dolly-in.", 11),

    ("13", 1.6, "v", "cold",
     "Extreme close-up of a straight narrow ancient jian resting unsheathed on wet moss, a single bead of dew sliding down the cold blade, faint mist drifting past, a sliver of pale dawn light along the edge. No person in frame.",
     "Macro close-up, near-static, one very slow focus drift.", 12),

    ("14", 2.0, "s", "cold",
     "A lone swordsman pauses at the edge of a dark forest clearing, back three-quarter view, one hand resting near the sheathed jian at the waist; thin mist threads between the trunks, a few leaves turn slowly down, faint cool rim light on the shoulder.",
     "Medium shot, static with one very slow push-in.", 13),

    ("15", 2.4, "v", "cold",
     "From a high cliff, a tiny lone figure overlooks a far valley village with thin cooking smoke rising, layered blue-grey ridges fading into atmospheric haze; a warm pinpoint of evening light in the village against the cold mountains. Figure tiny, world immense.",
     "Extreme wide high-angle vista, one very slow pull-back.", 14),

    ("16", 3.0, "s", "cold",
     "A lone pale-robed swordswoman stands at the edge of a still blue lake where mist thins, back view, sleeves and hair barely stirring; the image grows quiet and begins to fade. This is the closing frame — vast, lonely, resolved.",
     "Wide static shot, an almost imperceptible slow drift, gentle fade at the very end.", 15),
]


def build_one(shot, base_duration: int, seed_base: int) -> dict:
    cid, _secs, _kind, palette, subject_action, camera, suffix = shot
    d = json.loads(BASE_API.read_text())
    n10 = d["10"]["inputs"]

    prompt = (
        f"{STYLE_HEAD}\n\n{PALETTES[palette]}\n\n"
        f"{subject_action}\n\n{camera}\n\n"
        f"{MOTION_AND_NEG}\n\n{AUDIO_BASE}"
    )

    n10["mode"] = "T2VA"
    n10["prompt"] = prompt
    n10["duration"] = base_duration
    # 9:16 竖屏：抖音国风武侠卡点片的画幅。三条路径锁成一致的 768x1344：
    # aspect_ratio=9:16 + resolution_preset="768p H3" 由 calculate_resolution
    # 直接返回 EXACT_OUTPUT_TARGETS (768,1344)，width/height 也同值，
    # 无论代码走哪条分支都不会把竖屏改回横屏。
    n10["aspect_ratio"] = "9:16"
    n10["resolution_preset"] = "768p H3"
    n10["width"] = 768
    n10["height"] = 1344
    n10["seed"] = seed_base + suffix
    n10["voice_mode"] = "none"
    n10["performance_preset"] = "质量优先二采样"
    n10["sampling_method"] = "standard"
    # 关武戏，留动作连续性修复（专治莫名停顿），不把画面推向对峙打斗。
    n10["community_lora_profile"] = "continuity"
    n10["postprocess_mode"] = "ai_upscale"
    n10["motion_smoothing"] = "off"

    for k in [k for k in list(n10) if k.startswith("first_image") or
              k.startswith("last_image") or k.startswith("reference_image")]:
        n10.pop(k, None)

    for nid in {"11", "12", "13", "25", "26", "27",
                "31", "32", "33", "34", "35", "36", "37", "38", "39"}:
        d.pop(nid, None)
    d["16"]["inputs"].pop("generated_voice_audio", None)

    d["18"]["inputs"]["noise_seed"] = seed_base + suffix
    d["24"]["inputs"]["filename_prefix"] = f"Wuxia_{cid}"
    return d


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("/tmp/wf_report/wuxia_montage"))
    p.add_argument("--duration", type=int, default=4,
                   help="H3 最小 4s；每镜后期裁到建议碎镜秒数")
    p.add_argument("--seed-base", type=int, default=9120)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    order = []
    for shot in SHOTS:
        cid, secs, kind, palette, _sa, _cam, _s = shot
        api = build_one(shot, args.duration, args.seed_base)
        (args.out / f"{cid}.json").write_text(
            json.dumps(api, ensure_ascii=False, indent=2))
        order.append((cid, secs, kind, palette))
        print(f"wrote {cid}.json  kind={kind} palette={palette} target={secs}s "
              f"seed={args.seed_base + shot[6]}")

    # 硬切拼接：每片跳过最不稳的起始 0.4s，裁到建议秒数，无叠化无淡入淡出。
    lines = ["#!/bin/bash",
             "# 《山河·武侠梦》硬切拼接。竖屏 9:16，配古风歌在剪辑软件里卡点。",
             "# 每片 >=4s，裁到 1.6-3.0s；硬切，不加转场（叠化会暴露 AI 帧漂移）。",
             "set -e", "cd \"$(dirname \"$0\")\"", ""]
    for cid, secs, _kind, _pal in order:
        lines.append(
            f"ffmpeg -y -ss 0.4 -i {cid}.mp4 -t {secs} -an -c:v libx264 -crf 16 "
            f"-preset medium -pix_fmt yuv420p -r 24 {cid}_cut.mp4")
    lines.append("")
    lines.append("cat > list.txt <<'LIST'")
    for cid, _s, _k, _p in order:
        lines.append(f"file '{cid}_cut.mp4'")
    lines.append("LIST")
    lines.append("ffmpeg -y -f concat -safe 0 -i list.txt -c copy shanhe_wuxia_montage.mp4")
    lines.append("echo 'built shanhe_wuxia_montage.mp4'")
    (args.out / "concat.sh").write_text("\n".join(lines) + "\n")
    print("wrote concat.sh")

    (args.out / "README.txt").write_text(
        "《山河·武侠梦》16 镜意境蒙太奇\n"
        "1) 先提交 01/02/03 探针镜验证画风（单人/山河大全景/群像 + 冷/暖）。\n"
        "2) 画风对了再提交全部 16 镜到 ComfyUI /prompt。\n"
        "3) 收集 Wuxia_XX_*.mp4 为本目录 01.mp4 .. 16.mp4，跑 concat.sh 硬切。\n"
        "4) 剪辑软件里铺古风歌、对鼓点卡切点、加书法体歌词字幕、统一调色。\n"
        "切勿在提示词里写「切镜」——切镜是后期动作，模型只会把动作揉成一团。\n")


if __name__ == "__main__":
    main()
