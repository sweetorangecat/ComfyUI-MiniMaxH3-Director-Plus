"""61 秒长片运行后端：Herrgotts H3 Infinite v1.4 原生续接适配器。

设计要点（与 docs/superpowers/specs/2026-09-07-u11-61s-long-film-design.md 一致）：
- 每段走「条件构造 → 采样 → 解码 → 交接到磁盘」的独立链路；
- 第一段用 H3ContinuousStartV14（T2VA / 首帧 I2VA），后续段用
  H3ContinuousContinueV14 的 phase_aligned_extended 直接 AV latent 续拍；
- 续接几何完全按 longfilm_plan 的账本执行：上下文 39 帧、落点尾帧
  （landing tail）等于上一段采样长度减去可见末端，保证总账严格 1464 帧；
- 采样配方采用套件验证基线：res_multistep + simple 调度 + 15 步，
  模型未打 SigmaShift 补丁时自动应用 12/3；
- 提示词按官方 Base 三字段（integrated_multimodal_description /
  overall_soundscape / non_diegetic_music）渲染，I2VA 首段带官方对齐指令行；
- 交接信息（handover）必须 JSON 可序列化，供断点续跑校验使用。

重依赖（torch/comfy/套件节点）都在方法内部延迟导入，模块本身保持
无 ComfyUI 环境可导入，便于单元测试。
"""
from __future__ import annotations

import json
import logging
import math

from .longfilm_plan import FPS

LOGGER = logging.getLogger("MiniMaxH3.DirectorPlus.LongFilmBackend")

BACKEND_NAME = "herrgotts_h3_infinite_v1.4"
DEFAULT_STEPS = 15
DEFAULT_SAMPLER = "res_multistep"
DEFAULT_SCHEDULER = "simple"
DEFAULT_SHIFT_VIDEO = 12.0
DEFAULT_SHIFT_AUDIO = 3.0
CONTEXT_FRAMES = 39
DEFAULT_LANDING_TAIL = 34
EXPORT_TARGETS = {
    # 源画布按短边等比放大，尺寸保持偶数（H.264 yuv420p）
    "1080p": (1890, 1080),
    "2K": (2520, 1440),
}

# 采样画布分辨率（16:9，能被 VAE 下采样整除，显存可控）。
# 默认 1344x768 为套件验证基线；追求打击/兵器清晰度可升到 1536x864。
# 注意：源画布比例是 7:4（1344/768 = 1.75），导出按短边等比放大，
# 因此改采样分辨率时务必保持 7:4，否则导出会变形。
SAMPLE_WIDTH_DEFAULT = 1344
SAMPLE_HEIGHT_DEFAULT = 768
SAMPLE_WIDTH_HIGH = 1536
SAMPLE_HEIGHT_HIGH = 864


def _unwrap(result):
    """兼容 io.NodeOutput 与旧式元组返回值。"""
    value = getattr(result, "result", result)
    if isinstance(value, (tuple, list)) and len(value) == 1:
        return value[0]
    return value


def format_prompt(fields, with_first_frame_instruction):
    """把官方三字段渲染成最终 Base 提示词文本。"""
    missing = [key for key in
               ("integrated_multimodal_description", "overall_soundscape", "non_diegetic_music")
               if not isinstance(fields.get(key), str) or not fields[key].strip()]
    if missing:
        raise ValueError("长片段提示词缺少官方字段: " + ", ".join(missing))
    parts = []
    if with_first_frame_instruction:
        parts.append(
            "For the target video, at 0.00 seconds into the target video, "
            "<Picture 1> (from [Shot 1]) is fully referenced."
        )
    parts.append("integrated_multimodal_description: " + fields["integrated_multimodal_description"])
    parts.append("overall_soundscape: " + fields["overall_soundscape"])
    parts.append("non_diegetic_music: " + fields["non_diegetic_music"])
    return "\n\n".join(parts)


def _jsonable(value):
    """递归把 numpy/张量标量转成 JSON 可序列化的原生类型。"""
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return float(value)
    # numpy 标量 / torch 标量等
    for converter, caster in ((lambda v: hasattr(v, "item"), lambda v: v.item()),):
        if converter(value):
            try:
                return _jsonable(caster(value))
            except (ValueError, TypeError, RuntimeError):
                pass
    return str(value)


def _detect_total_vram_gb():
    try:
        import torch
        if torch.cuda.is_available():
            total = torch.cuda.get_device_properties(0).total_memory
            return round(total / (1024 ** 3), 1)
    except Exception:  # pragma: no cover - 无 GPU 环境回退
        pass
    return 32.0


def _tensor_fingerprint(tensor):
    import hashlib
    try:
        data = tensor.detach().to(device="cpu", dtype=__import__("torch").float32).numpy().tobytes()
    except Exception:
        return "unavailable"
    return hashlib.sha256(data).hexdigest()[:32]


def _model_signature(model):
    signature = {}
    config = getattr(model, "model_config", None)
    if config is not None:
        signature["config_hash"] = str(getattr(config, "hash", "") or "")
        signature["config_class"] = type(config).__name__
    options = getattr(model, "model_options", None) or {}
    transformer_options = options.get("transformer_options", {}) if isinstance(options, dict) else {}
    if "minimax_h3_sigma_shift_video" in transformer_options:
        signature["shift_video"] = _jsonable(transformer_options["minimax_h3_sigma_shift_video"])
        signature["shift_audio"] = _jsonable(transformer_options.get("minimax_h3_sigma_shift_audio"))
    return signature


def _capability_names(capabilities):
    return sorted(name for name in (capabilities or {}))


class LongFilmBackend:
    """run_project 所需的分段渲染与目标导出实现。

    ``capabilities`` 是 ComfyUI NODE_CLASS_MAPPINGS 中 Herrgotts H3 Infinite
    v1.4 的三个节点类；缺一不可，由 longfilm.require_capabilities 校验。
    """

    backend_name = BACKEND_NAME

    def __init__(self, model, clip, video_vae, audio_vae, capabilities=None,
                 first_image=None, prompt=None,
                 steps=DEFAULT_STEPS, sampler_name=DEFAULT_SAMPLER,
                 scheduler=DEFAULT_SCHEDULER,
                 shift_video=DEFAULT_SHIFT_VIDEO, shift_audio=DEFAULT_SHIFT_AUDIO,
                 sample_width=SAMPLE_WIDTH_DEFAULT, sample_height=SAMPLE_HEIGHT_DEFAULT):
        self.model = model
        self.clip = clip
        self.video_vae = video_vae
        self.audio_vae = audio_vae
        self.capabilities = dict(capabilities or {})
        self.first_image = first_image
        self.steps = max(1, int(steps))
        self.sampler_name = str(sampler_name)
        self.scheduler = str(scheduler)
        self.shift_video = float(shift_video)
        self.shift_audio = float(shift_audio)
        self.width = int(sample_width)
        self.height = int(sample_height)
        self.total_vram_gb = _detect_total_vram_gb()
        self.generation_config = {
            "backend": BACKEND_NAME,
            "backend_contract": 2,
            "capabilities": _capability_names(self.capabilities),
            "width": self.width,
            "height": self.height,
            "fps": FPS,
            "steps": self.steps,
            "sampler_name": self.sampler_name,
            "scheduler": self.scheduler,
            "shift_video": self.shift_video,
            "shift_audio": self.shift_audio,
            "model": _model_signature(self.model),
            "video_vae": type(self.video_vae).__name__,
            "audio_vae": type(self.audio_vae).__name__,
            "clip": type(self.clip).__name__,
            "first_image": None if self.first_image is None else _tensor_fingerprint(self.first_image),
            "context_frames": CONTEXT_FRAMES,
            "default_landing_tail": DEFAULT_LANDING_TAIL,
        }
        self.export_config = {
            "targets": sorted(EXPORT_TARGETS),
            "scaler": "lanczos",
            "source": f"{self.width}x{self.height}",
        }

    # ------------------------------------------------------------------ utils

    def _capability(self, name):
        try:
            return self.capabilities[name]
        except KeyError as exc:
            raise RuntimeError(f"61 秒长片缺少 Herrgotts 节点能力：{name}") from exc

    def _resolve_model(self):
        """模型未打 SigmaShift 补丁时自动应用默认 12/3。"""
        options = getattr(self.model, "model_options", None) or {}
        transformer_options = options.get("transformer_options", {}) if isinstance(options, dict) else {}
        if "minimax_h3_sigma_shift_video" in transformer_options:
            return self.model
        from .guide import native_node
        LOGGER.info("[H3 长片] 模型未检测到 SigmaShift，自动应用 %s/%s",
                    self.shift_video, self.shift_audio)
        shifted = _unwrap(native_node("MiniMaxH3SigmaShift").execute(
            self.model, self.shift_video, self.shift_audio))
        return shifted

    def _decode_av(self, latent):
        """解码完整 AV latent → (images BHWC, audio dict)。"""
        from .vae_decode import MiniMaxH3SafeVAEDecode
        from comfy_extras import nodes_audio
        images = _unwrap(MiniMaxH3SafeVAEDecode().decode(vae=self.video_vae, samples=latent))
        audio = _unwrap(nodes_audio.VAEDecodeAudio.execute(vae=self.audio_vae, samples=latent))
        return images, audio

    @staticmethod
    def _slice_audio(audio, start_frame, end_frame):
        """按像素帧窗口裁音频，并对齐到 encode_segment 要求的精确样本数。"""
        import torch
        rate = int(audio["sample_rate"])
        waveform = audio["waveform"]
        a0 = int(round(start_frame * rate / FPS))
        a1 = int(round(end_frame * rate / FPS))
        a1 = min(a1, waveform.shape[-1])
        a0 = min(a0, a1)
        sliced = waveform[..., a0:a1].clone()
        expected = int(round((end_frame - start_frame) * rate / FPS))
        if sliced.shape[-1] != expected:
            if sliced.shape[-1] < expected:
                padding = torch.zeros((*sliced.shape[:-1], expected - sliced.shape[-1]),
                                      dtype=sliced.dtype, device=sliced.device)
                sliced = torch.cat([sliced, padding], dim=-1)
            else:
                sliced = sliced[..., :expected]
        return {"waveform": sliced, "sample_rate": rate}

    # ------------------------------------------------------------- rendering

    def render_chunk(self, chunk, prompt, seed, previous_latent=None, handover=None):
        fields = json.loads(prompt)
        sample_frames = int(chunk["sample_frames"])
        visible_frames = int(chunk["visible_frames"])
        head = int(chunk["context_frames"])
        seed = int(seed) % (2 ** 63)

        first_chunk = head == 0
        text = format_prompt(
            fields,
            with_first_frame_instruction=bool(first_chunk and self.first_image is not None),
        )

        if first_chunk:
            start_cls = self._capability("H3ContinuousStartV14")
            LOGGER.info("[H3 长片] 第 1 段：Start 条件构造（%s 帧，含尾部储备）", sample_frames)
            result = _unwrap(start_cls().build(
                clip=self.clip, vae=self.video_vae, prompt=text,
                width=self.width, height=self.height,
                duration=sample_frames / FPS,
                first_frame=self.first_image,
            ))
            result = result if isinstance(result, (tuple, list)) else (result,)
            positive, latent = result[0], result[1]
            head_actual = 0
        else:
            if not isinstance(handover, dict) or not handover.get("available"):
                raise ValueError(
                    "第 %d 段缺少上一段的原生安全交接元数据（H3_CONTINUOUS_HANDOVER），无法续接"
                    % (int(chunk.get("index", 0)) + 1)
                )
            continue_cls = self._capability("H3ContinuousContinueV14")
            LOGGER.info(
                "[H3 长片] 第 %d 段：Continue 原生掩码续接（净新增 %d 帧 + 上下文 %d）",
                chunk.get("index", 0) + 1, sample_frames - CONTEXT_FRAMES, CONTEXT_FRAMES,
            )
            result = _unwrap(continue_cls().build(
                clip=self.clip, vae=self.video_vae, previous_latent=previous_latent,
                prompt=text, width=self.width, height=self.height,
                duration=(sample_frames - CONTEXT_FRAMES) / FPS,
                masked_context_frames=str(CONTEXT_FRAMES),
                audio_feather_ticks=0,
                ref_image_size="match",
                duration_mode="Net New Content",
                audio_tail_carryover="Full Previous Tail",
                handover=handover,
            ))
            result = result if isinstance(result, (tuple, list)) else (result,)
            positive, latent = result[0], result[1]
            head_actual = int(result[2])

        model = self._resolve_model()
        from comfy_extras.nodes_custom_sampler import (
            BasicScheduler, BasicGuider, KSamplerSelect, RandomNoise, SamplerCustomAdvanced,
        )
        guider = _unwrap(BasicGuider.execute(model, positive))
        noise = _unwrap(RandomNoise.execute(seed))
        sampler = _unwrap(KSamplerSelect.execute(self.sampler_name))
        sigmas = _unwrap(BasicScheduler.execute(model, self.scheduler, self.steps, 1.0))
        sampled, _denoised = _unwrap(SamplerCustomAdvanced.execute(
            noise, guider, sampler, sigmas, latent))

        images, audio = self._decode_av(sampled)
        total_frames = int(images.shape[0])
        visible_start = head_actual

        # 原生安全交接：冻结/亮度安全边界决定本段可见末端，接缝天然无缝。
        handover_out = self._analyze_handover(images)
        safe_end = handover_out.get("handover_end_frame")
        if isinstance(safe_end, int) and head_actual < safe_end < total_frames:
            visible_end = int(safe_end)
        else:
            # 兜底：分析器未给出安全边界时退回计划账本窗口。
            visible_end = head_actual + visible_frames
            LOGGER.warning(
                "[H3 长片] 安全交接边界缺失（%r），退回计划可见窗口 %d–%d",
                safe_end, visible_start, visible_end,
            )
        if visible_end > total_frames:
            visible_end = total_frames
        if visible_end <= visible_start:
            raise ValueError(
                f"长片段 {chunk.get('index', 0) + 1} 可见窗口为空（{visible_start}–{visible_end} / {total_frames}）"
            )

        kept_images = images[visible_start:visible_end]
        kept_audio = self._slice_audio(audio, visible_start, visible_end)

        latent_clean = {"samples": sampled["samples"]} if isinstance(sampled, dict) else sampled
        LOGGER.info(
            "[H3 长片] 段完成：可见 %d–%d / %d 帧，安全边界 %s，落点尾 %s，冻结检测 %s",
            visible_start, visible_end, total_frames,
            handover_out.get("handover_end_frame"),
            handover_out.get("landing_tail_frames"),
            "有" if handover_out.get("freeze_detected") else "无",
        )
        return {
            "images": kept_images,
            "audio": kept_audio,
            "latent": latent_clean,
            "handover": handover_out,
            "kept_frames": int(visible_end - visible_start),
            "head_actual": int(head_actual),
            "visible_end_local": int(visible_end),
        }

    def _analyze_handover(self, images):
        """对完整解码帧跑 V14 冻结分析，返回原生 H3_CONTINUOUS_HANDOVER 元数据。"""
        analyzer = self._capability("H3ContinuousAnalyzeHandoverV14")
        result = _unwrap(analyzer().analyze(
            images=images, preset="Balanced", context_frames=str(CONTEXT_FRAMES)))
        analysis = result[0] if isinstance(result, (tuple, list)) else result
        if not isinstance(analysis, dict) or "handover_end_frame" not in analysis:
            raise ValueError("H3 长片：安全交接分析器未返回 handover_end_frame")
        handover = _jsonable(analysis)
        handover["available"] = True
        handover["frame_count"] = int(images.shape[0])
        handover["backend"] = BACKEND_NAME
        if handover.get("freeze_detected"):
            LOGGER.warning(
                "[H3 长片] 检测到本段尾部冻结（起点约 %s 帧）：安全边界回退到 %s",
                handover.get("freeze_start_frame"), handover.get("handover_end_frame"),
            )
        return handover

    # --------------------------------------------------------------- exports

    def export_segment(self, video_path, export_path, target):
        """把段 mkv 按 target 升档（lanczos）重编码，保持帧数与音频样本严格一致。"""
        if target not in EXPORT_TARGETS:
            raise ValueError(f"未知导出档位：{target}")
        out_width, out_height = EXPORT_TARGETS[target]
        self._export_lanczos(video_path, export_path, out_width, out_height, target)
        return str(export_path)

    @staticmethod
    def _export_lanczos(video_path, export_path, out_width, out_height, target):
        import av
        import numpy as np
        import torch
        from fractions import Fraction

        import comfy.utils
        from . import longfilm_media as media

        with av.open(str(video_path)) as source:
            video_stream = source.streams.video[0]
            audio_stream = source.streams.audio[0]
            rate = int(audio_stream.codec_context.sample_rate)
            channels = int(audio_stream.codec_context.channels)
            frames = []
            waveform_chunks = []
            for packet in source.demux(video_stream, audio_stream):
                for frame in packet.decode():
                    if isinstance(frame, av.VideoFrame):
                        pixels = frame.to_ndarray(format="rgb24")
                        frames.append(torch.from_numpy(pixels.copy()))
                    else:
                        pcm = frame.to_ndarray()
                        if pcm.ndim == 1:
                            pcm = pcm[None, :]
                        values = pcm.astype(np.float32) / 32768.0
                        if channels == 2 and values.shape[0] == 2:
                            values = values.T.reshape(1, 2, -1)
                        else:
                            values = values.reshape(1, 1, -1).repeat(1, 2, 1) if channels == 1 else values[None, ...]
                        waveform_chunks.append(torch.from_numpy(values.copy()))

        if not frames:
            raise ValueError(f"导出段没有视频帧：{video_path}")
        images = torch.stack(frames)  # [N, H, W, 3] uint8
        waveform = torch.cat(waveform_chunks, dim=-1) if waveform_chunks else torch.zeros(1, 2, 1)

        count, height, width, _ = images.shape
        expected_samples = round(count * rate / FPS)
        if waveform.shape[-1] != expected_samples:
            if waveform.shape[-1] < expected_samples:
                waveform = torch.cat([waveform, torch.zeros(
                    (*waveform.shape[:-1], expected_samples - waveform.shape[-1]),
                    dtype=waveform.dtype)], dim=-1)
            else:
                waveform = waveform[..., :expected_samples]

        audio = {"waveform": waveform.float(), "sample_rate": rate}

        # 分批 lanczos 放大（BCHW fp32 CPU）
        batch = 24
        upscaled = []
        for start in range(0, count, batch):
            block = images[start:start + batch].float() / 255.0
            block = block.movedim(-1, 1)  # BCHW
            block = comfy.utils.common_upscale(block, out_width, out_height, "lanczos", "disabled")
            upscaled.append(block.movedim(1, -1))
        images = torch.cat(upscaled)

        media.encode_segment(export_path, images, audio, fps=FPS)
        LOGGER.info("[H3 长片] 导出 %s： %dx%d × %d 帧", target, out_width, out_height, count)


NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
