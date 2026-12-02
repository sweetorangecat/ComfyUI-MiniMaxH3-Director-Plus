import json

import pytest

from nodes.longfilm_backend import (
    CONTEXT_FRAMES,
    EXPORT_TARGETS,
    LongFilmBackend,
    _jsonable,
    format_prompt,
)

FIELDS = {
    "integrated_multimodal_description": "A woman walks beside a canal.",
    "overall_soundscape": "Footsteps and water.",
    "non_diegetic_music": "None.",
}


def test_format_prompt_t2va_has_three_fields_only():
    text = format_prompt(FIELDS, with_first_frame_instruction=False)
    assert text.startswith("integrated_multimodal_description: A woman walks")
    assert "overall_soundscape: Footsteps and water." in text
    assert "non_diegetic_music: None." in text
    assert "<Picture" not in text


def test_format_prompt_i2va_prepends_alignment_instruction():
    text = format_prompt(FIELDS, with_first_frame_instruction=True)
    assert text.splitlines()[0].startswith("For the target video, at 0.00 seconds")
    assert "<Picture 1>" in text.splitlines()[0]
    assert text.count("integrated_multimodal_description:") == 1


def test_format_prompt_rejects_missing_fields():
    with pytest.raises(ValueError):
        format_prompt({"integrated_multimodal_description": "x"}, False)
    with pytest.raises(ValueError):
        format_prompt({**FIELDS, "overall_soundscape": "  "}, False)


def test_jsonable_recurses_and_converts_scalars():
    class FakeScalar:
        def item(self):
            return 3.5

    value = {"a": [1, FakeScalar(), "x"], "b": (True, None), "c": float("nan")}
    out = _jsonable(value)
    assert out == {"a": [1, 3.5, "x"], "b": [True, None], "c": None}
    json.dumps(out)


def _make_backend(**overrides):
    capabilities = overrides.pop(
        "capabilities",
        {
            "H3ContinuousStartV14": object,
            "H3ContinuousContinueV14": object,
            "H3ContinuousAnalyzeHandoverV14": object,
        },
    )
    return LongFilmBackend(
        model=object(), clip=object(), video_vae=object(), audio_vae=object(),
        capabilities=capabilities, **overrides,
    )


def test_backend_generation_config_is_stable_and_jsonable():
    backend = _make_backend(first_image=None, steps=8, scheduler="beta")
    config = backend.generation_config
    assert config["backend"] == "herrgotts_h3_infinite_v1.4"
    assert config["steps"] == 8
    assert config["scheduler"] == "beta"
    assert config["context_frames"] == CONTEXT_FRAMES
    assert sorted(config["capabilities"]) == [
        "H3ContinuousAnalyzeHandoverV14",
        "H3ContinuousContinueV14",
        "H3ContinuousStartV14",
    ]
    json.dumps(config)
    assert backend.export_config["scaler"] == "lanczos"


def test_backend_missing_capability_raises():
    backend = _make_backend(capabilities={"H3ContinuousStartV14": object})
    with pytest.raises(RuntimeError):
        backend._capability("H3ContinuousContinueV14")


def test_export_targets_are_even_and_wider_than_source():
    for width, height in EXPORT_TARGETS.values():
        assert width % 2 == 0 and height % 2 == 0
        assert width / height == pytest.approx(1344 / 768, rel=1e-3)
        assert height >= 1080
