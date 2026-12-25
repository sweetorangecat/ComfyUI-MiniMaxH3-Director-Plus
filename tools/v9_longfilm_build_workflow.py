#!/usr/bin/env python3
"""把 61s「主链路化」执行计划落成可提交的 ComfyUI API 工作流（零 GPU）。

依据 ComfyUI 0.48.2 的真实节点签名（远端 /object_info 核对，2026-12-24）：

  UNETLoader -> [MiniMaxLowVRAMAttention -> MiniMaxChunkFeedForward]
             -> MiniMaxH3ContextWindows -> BasicGuider
  CLIPLoader / VAELoader x2 / LoadImage xN / LoadAudio xN
  N x MiniMaxH3ReferenceToVideo -> ConditioningCombine 链 -> BasicGuider
  BasicScheduler / KSamplerSelect / RandomNoise / SamplerCustomAdvanced
  VAEDecode / VAEDecodeAudio -> CreateVideo -> SaveVideo

关键口径：
  - Autogrow 输入在 API prompt 里是带点号前缀的名字，如
    "ref_images.ref_image_0" / "ref_audios.ref_audio_0"（0-based，见
    comfy_api/latest/_io.py 的 Autogrow.TemplatePrefix / finalize_prefix）。
  - split_conds_to_windows=true 时，ConditioningCombine 串接的每个 conditioning
    按 region index 分给对应窗口，因此区间数必须等于窗口数。
  - 官方硬约束：每个区间的 R2V 节点都要接同一套参考，否则中间窗口丢身份。

用法：
  python3 tools/v9_longfilm_build_workflow.py \
      --plan docs/assets/风云决-V9-61s主链路化-R2V执行计划.json \
      --story templates/u61_longfilm_apex.json \
      --out docs/assets/风云决-V9-61s主链路化-R2V工作流.json \
      --prompts-out docs/assets/风云决-V9-61s主链路化-区间提示词.json
  python3 tools/v9_longfilm_build_workflow.py --check <工作流.json>
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# 0.48.2 /object_info 实测存在的权重与素材
UNET = "minimax/minimax_h3_hybrid_fl2va_ref2va_b25-49-int8.safetensors"
CLIP = "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
VIDEO_VAE = "minimax_h3_video_vae_fp16.safetensors"
AUDIO_VAE = "minimax_h3_audio_vae_fp32.safetensors"
DEFAULT_REF_IMAGES = ["linghuchong_v4.jpg", "qiaofeng_v4.jpg",
                      "rainpass1212_Gate_f1_f1596de7.png"]
DEFAULT_REF_AUDIOS = ["ep01meal_dub_guide_00_8c5b4327b0ed.wav"]

# 官方节点签名（0.48.2 object_info）
REQUIRED_INPUTS = {
    "UNETLoader": ["unet_name", "weight_dtype"],
    "CLIPLoader": ["clip_name", "type"],
    "VAELoader": ["vae_name"],
    "LoadImage": ["image"],
    "LoadAudio": ["audio"],
    "MiniMaxLowVRAMAttention": ["model", "head_chunks"],
    "MiniMaxChunkFeedForward": ["model", "chunks", "seq_threshold"],
    "MiniMaxH3ContextWindows": ["model", "context_length", "context_overlap",
                                "fuse_method", "freenoise",
                                "split_conds_to_windows"],
    "MiniMaxH3ReferenceToVideo": ["clip", "prompt", "width", "height",
                                  "length", "ref_image_size"],
    "ConditioningCombine": ["conditioning_1", "conditioning_2"],
    "BasicGuider": ["model", "conditioning"],
    "BasicScheduler": ["model", "scheduler", "steps", "denoise"],
    "KSamplerSelect": ["sampler_name"],
    "RandomNoise": ["noise_seed"],
    "SamplerCustomAdvanced": ["noise", "guider", "sampler", "sigmas",
                              "latent_image"],
    "LayerUtility: PurgeVRAM V2": ["anything", "purge_cache", "purge_models"],
    "VAEDecode": ["samples", "vae"],
    "VAEDecodeAudio": ["samples", "vae"],
    "VAEDecodeTiled": ["samples", "vae", "tile_size", "overlap",
                       "temporal_size", "temporal_overlap"],
    "VAEDecodeAudioTiled": ["samples", "vae", "tile_size", "overlap"],
    "CreateVideo": ["images", "fps"],
    "SaveVideo": ["video", "filename_prefix", "format"],
}
LINK_TYPES = {"MODEL": "model", "CONDITIONING": "conditioning", "LATENT": "latent_image",
              "CLIP": "clip", "VAE": "vae", "IMAGE": "images", "AUDIO": "audio",
              "GUIDER": "guider", "SIGMAS": "sigmas", "SAMPLER": "sampler",
              "NOISE": "noise", "VIDEO": "video"}


def _node(wf: dict, nid: str, cls: str, **inputs):
    wf[nid] = {"class_type": cls, "inputs": inputs, "_meta": {"title": cls}}
    return [nid, 0]


def _trim(text: str, limit: int) -> str:
    """按句子边界裁切，避免把 7 卡长文本整段塞进单个窗口 conditioning。"""
    text = " ".join(str(text).split())
    if len(text) <= limit:
        return text
    cut = text[:limit]
    for sep in (". ", "; ", ", "):
        i = cut.rfind(sep)
        if i > limit * 0.6:
            return cut[:i + 1]
    return cut.rstrip() + " ..."


MAX_BEATS_PER_INTERVAL = 6       # 每窗口最多 6 个节拍；窗口越长越早偏离提示词
BEAT_CHARS = 200


def reference_binding_line(imgs: list[str], auds: list[str]) -> str:
    """与原 REF2VA 主链路同口径的参考绑定行：每个窗口逐字重复，不随区间变化。

    - 图 1..N 定身份/服装/道具/环境（等价主链路 reference_image_1..9）
    - 音频 1..M 定音色/语速/节奏基线（等价主链路 voice_reference_audio_1..3，
      但这里走官方 ref_audios 而非 Fish S2；见 VOICE_BINDING_NOTE）
    """
    return (
        "REFERENCE BINDING (repeat in every interval): %s fix the two fighters' "
        "faces, builds and costumes; %s fixes the mountain-gate environment; "
        "%s supplies the voice/timbre/rhythm baseline. Keep the SAME two men, "
        "the same nicked dao, the same two paper lanterns and the same rain-lashed "
        "stone stairway across every window; identity, costume and props never reset. "
        "A stays on frame left and B on frame right."
        % (", ".join(imgs[:2]) or "no character portrait",
           ", ".join(imgs[2:]) or "no environment portrait",
           ", ".join(auds) or "no reference audio")
    )


# 官方 ref_audios 与主链路音色克隆的口径差，写进产物 JSON 供提示词方案引用
VOICE_BINDING_NOTE = (
    "官方 ref_audios 把整段参考音频作为条件输入，只保证音色/语速/节奏基线，"
    "不是只提取音色的声纹克隆器（主链路 voice_mode=fish_lock 才是）。"
    "要纯音色：先按官方两遍法 pass1 用 32x32 画布 40-50 步只出音频，"
    "把 wav 放进 input/ 再作为 ref_audios.ref_audio_0，关系取 reference。"
)


def interval_prompts(story: dict, plan: dict, ref_images: list[str],
                     ref_audios: list[str]) -> list[dict]:
    """按窗口边界把 7 卡 27 拍重切成区间提示词（专家交付《分镜 + 提示词》）。"""
    cards = story.get("cards", [])
    length = plan["length"]
    windows = plan["windows"]
    imgs = ["<Picture %d>" % (i + 1) for i in range(len(ref_images))]
    auds = ["<Audio %d>" % (i + 1) for i in range(len(ref_audios))]
    g_setting = _trim(story.get("global_setting", ""), 900)
    g_sound = _trim(story.get("overall_soundscape", ""), 380)
    g_music = _trim(story.get("non_diegetic_music", ""), 200)

    def card_at(frame: int) -> dict:
        for c in cards:
            if int(c.get("start_frame", 0)) <= frame < int(c.get("end_frame", 0)):
                return c
        return cards[-1] if cards else {}

    out = []
    for w in windows:
        s, e = w["start"], w["end"]
        c0, c1 = card_at(s), card_at(e - 1)
        hits = []
        for c in cards:
            for b in c.get("beats", []):
                bs, be = int(b.get("start_frame", 0)), int(b.get("end_frame", 0))
                ov = min(be, e) - max(bs, s)
                # 小于一个 17 帧块的碎片不占节拍槽（属相邻窗口的重叠尾）
                if ov >= 17:
                    hits.append((ov, max(bs, s), min(be, e),
                                 b.get("action", "").strip()))
        # 按帧序连续取，保证区间从起点开始的时间线不断档；尾部 39 帧由相邻
        # 窗口的重叠区承接（见 overlap_note），不做跳跃式摘要。
        ordered = sorted(hits, key=lambda x: x[1])
        selected = ordered[:MAX_BEATS_PER_INTERVAL]
        beats = ["[frames %d-%d] %s" % (a, b, _trim(t, BEAT_CHARS))
                 for _, a, b, t in selected]
        sounds = []
        covered = []
        for c in cards:
            cs, ce = int(c.get("start_frame", 0)), int(c.get("end_frame", 0))
            if cs < e and ce > s:
                covered.append(c.get("id"))
                if c.get("soundscape"):
                    sounds.append(c["soundscape"].strip())

        binding = reference_binding_line(imgs, auds)
        overlap_note = (
            "OVERLAP: this window shares %d frames with the neighbouring window(s); "
            "the shared frames must depict the SAME action, body positions and "
            "prop states, not a repeated or restarted beat."
            % plan.get("context_overlap", 39))
        prompt = "\n".join([
            "[Interval %d/%d | frames %d-%d of %d | ONE continuous camera path, no hard cut]"
            % (w["index"] + 1, len(windows), s, e, length),
            g_setting,
            binding,
            "STATE AT INTERVAL START: " + _trim(c0.get("opening_state", ""), 420),
            "CAMERA: " + _trim(c0.get("camera", ""), 560),
            "ACTION BEATS IN THIS WINDOW:\n" + "\n".join(" - " + b for b in beats),
            "STATE TO HAND OVER: " + _trim(c1.get("ending_state", ""), 420),
            "SOUND: " + _trim("; ".join(sounds), 320),
            "OVERALL SOUNDSCAPE: " + g_sound,
            "NON-DIEGETIC MUSIC: " + g_music,
            overlap_note,
            ("CONTINUITY: visible motion continues at the last frame; no freeze, "
             "no held pose, no cut, no reset of props or costume."),
        ])
        out.append({
            "index": w["index"],
            "window_start": s, "window_end": e,
            "source_cards": sorted(set(covered)),
            "beat_count": len(beats),
            "beat_frames": ["%d-%d" % (a, b) for _, a, b, _ in selected],
            "overlap_frames": plan.get("context_overlap", 39),
            "ref_images": imgs, "ref_audios": auds,
            "prompt": prompt,
        })
    return out


def build_workflow(plan: dict, story: dict, ref_images: list[str],
                   ref_audios: list[str], steps: int = 30, seed: int = 12061,
                   prefix: str = "FYJ9LF61", lowvram: bool = True,
                   sequential_steps: int = 0, width: int = 1344, height: int = 768,
                   tiled_decode: bool = False, tile_size: int = 512,
                   temporal_size: int = 64, unet: str = UNET,
                   clip_model: str = CLIP,
                   purge_before_decode: bool = True) -> tuple[dict, list[dict]]:
    prompts = interval_prompts(story, plan, ref_images, ref_audios)
    n = len(plan["windows"])
    assert len(prompts) == n and n == len(plan["intervals"])
    wf: dict = {}

    # --- 模型侧：官方 UNET -> 低显存 patch -> ContextWindows ---
    model = _node(wf, "1", "UNETLoader", unet_name=unet, weight_dtype="default")
    if lowvram:
        model = _node(wf, "2", "MiniMaxLowVRAMAttention",
                      model=model, head_chunks=4)
        model = _node(wf, "3", "MiniMaxChunkFeedForward",
                      model=model, chunks=2, seq_threshold=4096)
    cw = _node(wf, "4", "MiniMaxH3ContextWindows",
               model=model,
               context_length=plan["context_length"],
               context_overlap=plan["context_overlap"],
               fuse_method="pyramid", freenoise=True,
               split_conds_to_windows=True,
               sequential_steps=sequential_steps, carry_frames=5)
    clip = _node(wf, "5", "CLIPLoader", clip_name=clip_model, type="minimax",
                 device="default")
    vvae = _node(wf, "6", "VAELoader", vae_name=VIDEO_VAE)
    avae = _node(wf, "7", "VAELoader", vae_name=AUDIO_VAE)

    # --- 参考素材（每区间接同一套） ---
    img_links = []
    for i, name in enumerate(ref_images):
        img_links.append(_node(wf, str(10 + i), "LoadImage", image=name))
    aud_links = []
    for i, name in enumerate(ref_audios):
        aud_links.append(_node(wf, str(13 + i), "LoadAudio", audio=name))

    # --- N 个 R2V 区间 -> ConditioningCombine 链 ---
    r2v_links = []
    for i, p in enumerate(prompts):
        inp = {
            "clip": clip, "prompt": p["prompt"],
            "width": width, "height": height, "length": plan["length"],
            "ref_image_size": "match", "vae": vvae, "audio_vae": avae,
        }
        for j, link in enumerate(img_links):
            inp["ref_images.ref_image_%d" % j] = link
        for j, link in enumerate(aud_links):
            inp["ref_audios.ref_audio_%d" % j] = link
        # 分区 ID：context_length 降档会让窗口数增到 17/28/43，
        # 与 Combine/采样节点共用 20+ 段会静默撞车。
        r2v_links.append(_node(wf, str(100 + i), "MiniMaxH3ReferenceToVideo", **inp))

    comb = r2v_links[0]
    for i in range(1, n):
        comb = _node(wf, str(200 + i - 1), "ConditioningCombine",
                     conditioning_1=comb, conditioning_2=r2v_links[i])

    # --- 采样与输出 ---
    guider = _node(wf, "300", "BasicGuider", model=cw, conditioning=comb)
    sigmas = _node(wf, "301", "BasicScheduler", model=cw, scheduler="simple",
                   steps=steps, denoise=1.0)
    sampler = _node(wf, "302", "KSamplerSelect", sampler_name="res_multistep")
    noise = _node(wf, "303", "RandomNoise", noise_seed=seed)
    sampled = _node(wf, "304", "SamplerCustomAdvanced", noise=noise,
                    guider=guider, sampler=sampler, sigmas=sigmas,
                    latent_image=[r2v_links[0][0], 1])
    # 62GB cgroup OOM（R1 exit137）+ 音频 IndexError（R2）双重教训：
    # (1) 解码前必须卸载 UNET+CLIP（~46GB 宿主内存），否则叠加 ~18GB 解码帧超 62GiB 被 OOM Kill。
    # (2) H3 latent 是 NestedTensor((video,audio))；音频必须取 304 的 output 1（denoised，
    #     经 process_latent_out/_scale_audio_slice 做音频缩放），output 0 未缩放、结构不同，
    #     喂音频解码会 IndexError。音频很小，用非分块 VAEDecodeAudio 避开 tiled 音频维度 bug。
    # 两个 PurgeVRAM V2 分别透传 output 0（视频）/output 1（音频），逐字保留基线张量路由。
    video_src = sampled           # [304, 0]
    audio_src = [sampled[0], 1]   # [304, 1]
    if purge_before_decode:
        video_src = _node(wf, "309", "LayerUtility: PurgeVRAM V2",
                          anything=sampled, purge_cache=True, purge_models=True)
        audio_src = _node(wf, "310", "LayerUtility: PurgeVRAM V2",
                          anything=[sampled[0], 1], purge_cache=True, purge_models=True)
    if tiled_decode:
        # 视频帧巨大：官方时空分块解码，避免 1467 帧全量 VAE 解码爆显存
        frames = _node(wf, "305", "VAEDecodeTiled", samples=video_src, vae=vvae,
                       tile_size=tile_size, overlap=64,
                       temporal_size=temporal_size, temporal_overlap=8)
    else:
        frames = _node(wf, "305", "VAEDecode", samples=video_src, vae=vvae)
    sound = _node(wf, "306", "VAEDecodeAudio", samples=audio_src, vae=avae)
    video = _node(wf, "307", "CreateVideo", images=frames, fps=24.0, audio=sound)
    _node(wf, "308", "SaveVideo", video=video, filename_prefix=prefix,
          format="auto")

    return wf, prompts


def validate_workflow(wf: dict, plan: dict, prompts: list[dict],
                      ref_images: list[str], ref_audios: list[str]) -> list[str]:
    problems: list[str] = []
    ids = set(wf)

    # 1. 节点类型与必需输入
    for nid, node in wf.items():
        cls = node.get("class_type")
        if cls not in REQUIRED_INPUTS:
            problems.append("节点 %s 类型未在白名单: %s" % (nid, cls))
            continue
        ins = node.get("inputs", {})
        for name in REQUIRED_INPUTS[cls]:
            if name not in ins:
                problems.append("节点 %s (%s) 缺必需输入 %s" % (nid, cls, name))

    # 2. 连线引用
    for nid, node in wf.items():
        for name, v in (node.get("inputs") or {}).items():
            if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str) \
                    and isinstance(v[1], int):
                if v[0] not in ids:
                    problems.append("节点 %s 的 %s 指向不存在的节点 %s" % (nid, name, v[0]))

    # 3. ContextWindows 契约
    cw = wf.get("4", {}).get("inputs", {})
    if cw.get("context_length") != plan["context_length"]:
        problems.append("context_length 与计划不一致")
    if cw.get("context_overlap") != plan["context_overlap"]:
        problems.append("context_overlap 与计划不一致")
    if cw.get("split_conds_to_windows") is not True:
        problems.append("未开启 split_conds_to_windows")
    if (cw.get("context_length") - 5) % 17 or (cw.get("context_overlap") - 5) % 17:
        problems.append("context_length/overlap 不满足 17n+5 网格")

    # 4. 区间数 == 窗口数 == ConditioningCombine+1
    r2v = [k for k, v in wf.items() if v["class_type"] == "MiniMaxH3ReferenceToVideo"]
    comb = [k for k, v in wf.items() if v["class_type"] == "ConditioningCombine"]
    if len(r2v) != len(plan["windows"]):
        problems.append("R2V 区间数 %d != 窗口数 %d" % (len(r2v), len(plan["windows"])))
    if len(comb) != len(plan["windows"]) - 1:
        problems.append("ConditioningCombine 数应为窗口数-1")

    # 5. 官方硬约束：每区间同一套参考 + length 一致
    exp_img = ["ref_images.ref_image_%d" % j for j in range(len(ref_images))]
    exp_aud = ["ref_audios.ref_audio_%d" % j for j in range(len(ref_audios))]
    pics = ["<Picture %d>" % (j + 1) for j in range(len(ref_images))]
    tags = ["<Audio %d>" % (j + 1) for j in range(len(ref_audios))]
    binding = reference_binding_line(pics, tags)
    loaders = {nid: n for nid, n in wf.items()
               if n["class_type"] in ("LoadImage", "LoadAudio")}
    for k in sorted(r2v):
        ins = wf[k]["inputs"]
        if ins.get("length") != plan["length"]:
            problems.append("R2V %s length 与计划不一致" % k)
        got_img = sorted(n for n in ins if n.startswith("ref_images.ref_image_"))
        got_aud = sorted(n for n in ins if n.startswith("ref_audios.ref_audio_"))
        if got_img != exp_img or got_aud != exp_aud:
            problems.append("R2V %s autogrow 输入名不连续或不是 0-based 展开名" % k)
        # 与原 REF2VA 主链路同口径：接线必须真的落到对应素材的 LoadImage/LoadAudio
        for j, key in enumerate(exp_img):
            target = ins.get(key)
            node = loaders.get(target[0]) if isinstance(target, list) else None
            if not node or node["inputs"].get("image") != ref_images[j]:
                problems.append("R2V %s 的 %s 未指向 %s" % (k, key, ref_images[j]))
        for j, key in enumerate(exp_aud):
            target = ins.get(key)
            node = loaders.get(target[0]) if isinstance(target, list) else None
            if not node or node["inputs"].get("audio") != ref_audios[j]:
                problems.append("R2V %s 的 %s 未指向 %s" % (k, key, ref_audios[j]))
        p = ins.get("prompt", "")
        for tag in pics + tags:
            if tag not in p:
                problems.append("R2V %s prompt 缺标签 %s" % (k, tag))
        if binding not in p:
            problems.append("R2V %s 缺逐字一致的 REFERENCE BINDING 行" % k)
        if "ref_image_1" in ins or "ref_audio_1" in ins:
            problems.append("R2V %s 误用 1-based 简名" % k)
    # 所有区间必须同一套画布（降档时也不允许混尺寸）
    canvases = {(wf[k]["inputs"].get("width"), wf[k]["inputs"].get("height"))
                for k in r2v}
    if len(canvases) != 1:
        problems.append("R2V 区间画布尺寸不一致")
    elif (width := next(iter(canvases))) and (width[0] % 32 or width[1] % 32):
        problems.append("R2V 画布不满足 H3 width/height step=32 网格")
    # 音频必须能出片：audio_vae 与音频解码节点都在
    if ref_audios and not any(n["class_type"] in ("VAEDecodeAudio", "VAEDecodeAudioTiled")
                              for n in wf.values()):
        problems.append("接了参考音频但没有音频解码节点")
    # 解码前内存卸载 + 音频路由契约（R1 OOM / R2 音频 IndexError 教训）：
    # 309 透传 304 output 0 给视频解码；310 透传 304 output 1（denoised，含音频缩放）给音频解码；
    # 音频必须用非分块 VAEDecodeAudio（tiled 音频路径对 H3 nested 音频有维度 bug）。
    if "309" in wf:
        for nid, src_out, dec in (("309", ["304", 0], "305"),
                                  ("310", ["304", 1], "306")):
            purge = wf.get(nid, {})
            if purge.get("class_type") != "LayerUtility: PurgeVRAM V2":
                problems.append("节点 %s 不是 PurgeVRAM V2" % nid)
            pi = purge.get("inputs", {})
            if pi.get("anything") != src_out:
                problems.append("PurgeVRAM %s 未透传 304 输出 %s" % (nid, src_out[1]))
            if not (pi.get("purge_cache") and pi.get("purge_models")):
                problems.append("PurgeVRAM %s 未同时开启 purge_cache/purge_models" % nid)
            src = wf.get(dec, {}).get("inputs", {}).get("samples")
            if not (isinstance(src, list) and src == [nid, 0]):
                problems.append("解码节点 %s 未从 PurgeVRAM %s 输出 0 取 samples" % (dec, nid))
        if wf.get("306", {}).get("class_type") != "VAEDecodeAudio":
            problems.append("音频解码应为非分块 VAEDecodeAudio")
    if len(ref_images) > 9 or len(ref_audios) > 3:
        problems.append("超过官方上限 9 图 / 3 音频")

    # 6. 区间提示词覆盖
    if len(prompts) != len(plan["windows"]):
        problems.append("区间提示词数与窗口数不一致")
    for p, w in zip(prompts, plan["windows"]):
        if p["window_start"] != w["start"] or p["window_end"] != w["end"]:
            problems.append("区间 %s 与窗口边界不一致" % p["index"])
        if p["beat_count"] == 0:
            problems.append("区间 %s 没有任何节拍" % p["index"])
    return problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default="docs/assets/风云决-V9-61s主链路化-R2V执行计划.json")
    ap.add_argument("--story", default="templates/u61_longfilm_apex.json")
    ap.add_argument("--out", default="docs/assets/风云决-V9-61s主链路化-R2V工作流.json")
    ap.add_argument("--prompts-out", default="docs/assets/风云决-V9-61s主链路化-区间提示词.json")
    ap.add_argument("--ref-images", default=",".join(DEFAULT_REF_IMAGES))
    ap.add_argument("--ref-audios", default=",".join(DEFAULT_REF_AUDIOS))
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--seed", type=int, default=12061)
    ap.add_argument("--prefix", default="FYJ9LF61")
    ap.add_argument("--sequential-steps", type=int, default=0)
    ap.add_argument("--width", type=int, default=1344)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--tiled-decode", action="store_true",
                    help="用官方 VAEDecodeTiled/VAEDecodeAudioTiled 替换全量解码（8GB 档）")
    ap.add_argument("--tile-size", type=int, default=512)
    ap.add_argument("--temporal-size", type=int, default=64)
    ap.add_argument("--unet", default=UNET, help="UNETLoader.unet_name（8GB 档可换更小权重）")
    ap.add_argument("--clip-model", default=CLIP, help="CLIPLoader.clip_name")
    ap.add_argument("--no-lowvram", action="store_true")
    ap.add_argument("--check", default="")
    a = ap.parse_args()

    plan = json.loads((ROOT / a.plan).read_text(encoding="utf-8"))
    story = json.loads((ROOT / a.story).read_text(encoding="utf-8"))
    imgs = [x for x in a.ref_images.split(",") if x]
    auds = [x for x in a.ref_audios.split(",") if x]

    if a.check:
        wf = json.loads(Path(a.check).read_text(encoding="utf-8"))
        prompts = json.loads((ROOT / a.prompts_out).read_text(encoding="utf-8"))["intervals"]
    else:
        wf, prompts = build_workflow(plan, story, imgs, auds, a.steps, a.seed,
                                     a.prefix, not a.no_lowvram, a.sequential_steps,
                                     a.width, a.height, a.tiled_decode,
                                     a.tile_size, a.temporal_size,
                                     a.unet, a.clip_model)
    problems = validate_workflow(wf, plan, prompts, imgs, auds)
    print("V9_LONGFILM_WORKFLOW", "PASS" if not problems else "FAIL",
          "nodes=%d windows=%d intervals=%d refs=%d/%d length=%s" %
          (len(wf), len(plan["windows"]), len(prompts), len(imgs), len(auds),
           plan["length"]))
    for p in problems:
        print(" -", p)
    if not problems and not a.check:
        out = ROOT / a.out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(wf, ensure_ascii=False, indent=1), encoding="utf-8")
        pout = ROOT / a.prompts_out
        pout.write_text(json.dumps({
            "title": "V9 61s 主链路化 · 窗口区间提示词（分镜 + 提示词）",
            "source_story": a.story, "source_plan": a.plan,
            "model_boundary": ("ComfyUI 0.48.2 / MiniMax H3 ref2va 开放权重；"
                               "窗口化采样非单次 61s 采样，不承诺一次成片"),
            "length": plan["length"], "fps": 24,
            "sampling_canvas": [a.width, a.height],
            "tiled_decode": a.tiled_decode,
            "voice_binding_note": VOICE_BINDING_NOTE,
            "windows": plan["windows"],
            "ref_images": imgs, "ref_audios": auds,
            "intervals": prompts,
        }, ensure_ascii=False, indent=1), encoding="utf-8")
        print("OUT", a.out)
        print("OUT", a.prompts_out)
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
