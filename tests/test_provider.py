"""Unit tests for the token-plan-video provider (no network access).

Run with core on PYTHONPATH:
    HERMES_AGENT_REPO=../hermes-agent PYTHONPATH=../hermes-agent python -m pytest -q
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

PLUGIN_DIR = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("token_plan_video_under_test", PLUGIN_DIR / "__init__.py")
m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m)


def _provider():
    return m.TokenPlanVideoGenProvider()


def _payload(**overrides):
    kwargs = dict(
        prompt="a cat", model="wan3.0-video", image_url=None, reference_image_urls=None,
        duration=5, aspect_ratio="16:9", resolution="720p", audio=None, seed=None,
    )
    kwargs.update(overrides)
    prompt = kwargs.pop("prompt")
    return _provider()._build_payload(prompt, **kwargs)


def test_capabilities_shape():
    caps = _provider().capabilities()
    assert caps["min_duration"] == 2 and caps["max_duration"] == 30
    assert "21:9" in caps["aspect_ratios"] and "adaptive" in caps["aspect_ratios"]
    assert caps["supports_audio"] is True
    assert caps["supports_negative_prompt"] is False
    assert caps["max_reference_images"] == 10
    assert set(caps["resolutions"]) == {"480p", "720p", "1080p"}
    assert caps["description_notes"]


def test_catalog_and_default_model():
    p = _provider()
    assert p.default_model() == "wan3.0-video"
    assert p.list_models()[0]["id"] == "wan3.0-video"
    assert p.name == "token-plan-video"


def test_payload_text_to_video():
    payload = _payload()
    assert payload["model"] == "wan3.0-video"
    assert payload["input"] == {"prompt": "a cat"}
    params = payload["parameters"]
    assert params["resolution"] == "720P"
    assert params["ratio"] == "16:9"
    assert params["duration"] == 5
    assert params["prompt_extend"] is True
    assert params["watermark"] is False
    assert "audio" not in params and "seed" not in params


def test_payload_first_frame_routing():
    payload = _payload(image_url="https://example.com/f.png")
    assert payload["input"]["media"] == [{"type": "first_frame", "url": "https://example.com/f.png"}]


def test_payload_reference_routing_capped_at_ten():
    refs = [f"https://example.com/{i}.png" for i in range(15)]
    payload = _payload(reference_image_urls=refs)
    media = payload["input"]["media"]
    assert len(media) == 10
    assert all(e["type"] == "reference_image" for e in media)


@pytest.mark.parametrize("seconds,expected", [(1, 2), (99, 30), (None, 5), (7, 7)])
def test_duration_clamp(seconds, expected):
    assert _payload(duration=seconds)["parameters"]["duration"] == expected


@pytest.mark.parametrize("resolution,expected", [
    ("480p", "480P"), ("540p", "480P"), ("720p", "720P"), ("1080p", "1080P"), ("2160p", "1080P"),
])
def test_resolution_clamp(resolution, expected):
    assert _payload(resolution=resolution)["parameters"]["resolution"] == expected


def test_ratio_known_and_fallback():
    assert _payload(aspect_ratio="21:9")["parameters"]["ratio"] == "21:9"
    assert _payload(aspect_ratio="adaptive")["parameters"]["ratio"] == "adaptive"
    assert _payload(aspect_ratio="bogus")["parameters"]["ratio"] == "adaptive"


def test_audio_and_seed_passthrough():
    params = _payload(audio=False, seed=42)["parameters"]
    assert params["audio"] is False
    assert params["seed"] == 42


def test_generate_rejects_mixed_media():
    res = _provider().generate("x", image_url="https://a/f.png", reference_image_urls=["https://a/r.png"])
    assert res["success"] is False
    assert res["error_type"] == "invalid_request"
    assert res["provider"] == "token-plan-video"


def test_generate_rejects_empty_prompt():
    res = _provider().generate("   ")
    assert res["success"] is False
    assert res["error_type"] == "invalid_request"


def test_generate_missing_key(monkeypatch):
    monkeypatch.setattr(m, "_api_key", lambda: "")
    res = _provider().generate("x")
    assert res["success"] is False
    assert res["error_type"] == "missing_credentials"


def _mock_transport(monkeypatch, p, tmp_path, *, video_url="https://oss.example/v.mp4"):
    monkeypatch.setattr(m, "_api_key", lambda: "sk-sp-test")
    monkeypatch.setattr(p, "_submit", lambda payload, key: ("task-123", "https://token-plan.maas.qianwenaiapi.com"))
    monkeypatch.setattr(p, "_poll", lambda task_id, base, key: {
        "output": {"task_status": "SUCCEEDED", "video_url": video_url},
        "usage": {"output_video_duration": 5.0, "SR": 720, "fps": 30},
    })
    target = tmp_path / "v.mp4"
    target.write_bytes(b"fake-mp4")
    monkeypatch.setattr(m, "save_url_video", lambda url, prefix="video": target)
    return target


def test_generate_success(monkeypatch, tmp_path):
    p = _provider()
    target = _mock_transport(monkeypatch, p, tmp_path)
    res = p.generate("a cat", duration=5)
    assert res["success"] is True
    assert res["video"] == str(target)
    assert res["model"] == "wan3.0-video"
    assert res["modality"] == "text"
    assert res["duration"] == 5
    # success_response flattens extra keys to the top level (setdefault).
    assert res["task_id"] == "task-123"
    assert res["usage"]["SR"] == 720


def test_generate_i2v_modality(monkeypatch, tmp_path):
    p = _provider()
    _mock_transport(monkeypatch, p, tmp_path)
    res = p.generate("a cat", image_url="https://example.com/f.png")
    assert res["success"] is True
    assert res["modality"] == "image"


def test_generate_download_failure_falls_back_to_url(monkeypatch, tmp_path):
    p = _provider()
    _mock_transport(monkeypatch, p, tmp_path)

    def _boom(url, prefix="video"):
        raise RuntimeError("disk full")

    monkeypatch.setattr(m, "save_url_video", _boom)
    res = p.generate("a cat")
    assert res["success"] is True
    assert res["video"] == "https://oss.example/v.mp4"


def test_generate_task_failure_envelope(monkeypatch):
    p = _provider()
    monkeypatch.setattr(m, "_api_key", lambda: "sk-sp-test")
    monkeypatch.setattr(p, "_submit", lambda payload, key: ("task-err", "https://base"))

    def _fail_poll(task_id, base, key):
        raise RuntimeError("video task FAILED: code=InvalidParameter message=bad ratio")

    monkeypatch.setattr(p, "_poll", _fail_poll)
    res = p.generate("a cat")
    assert res["success"] is False
    assert res["error_type"] == "api_error"
    assert "FAILED" in res["error"]
    assert res["provider"] == "token-plan-video"


def test_is_available(monkeypatch):
    monkeypatch.setattr(m, "get_secret_str",
                        lambda name, default="": "sk-sp-x" if name == "HERMES_CUSTOM_ALIYUN_TOKEN_PLAN_API_KEY" else "")
    assert _provider().is_available() is True
    monkeypatch.setattr(m, "get_secret_str", lambda name, default="": "")
    assert _provider().is_available() is False
