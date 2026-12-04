"""Aliyun Token Plan video generation backend (wan3.0-video).

Async DashScope-style task API on the Token Plan subscription endpoint:
submit -> poll -> download. Reuses the account's existing Token Plan ``sk-sp-``
key (the same credential as the Token Plan chat provider), so generation is
billed against the subscription's Credits, not pay-as-you-go.

Complements the community ``dashscope-video`` plugin (HappyHorse 1.1): this
backend exposes the newer wan3.0-video All-in-One model — up to 30 s, native
audio, first/last-frame and multi-modal reference modes — on the China-site
Token Plan endpoint.

Official API reference:
https://help.aliyun.com/zh/model-studio/wan3-video-generation-api-reference
Token Plan video integration:
https://help.aliyun.com/zh/model-studio/token-plan-video-generation
"""
from __future__ import annotations

import json
import logging
import os
import time
import urllib.error
import urllib.request
from typing import Any, Optional

from agent.secret_scope import get_secret_str
from agent.video_gen_provider import (
    VideoGenProvider,
    error_response,
    save_url_video,
    success_response,
)

logger = logging.getLogger(__name__)

# Key candidates, most specific first. The chat provider's key_env is the
# canonical one on a typical Token Plan install; the media-plugin aliases are
# fallbacks so an existing audio setup works without new configuration.
_KEY_NAMES = (
    "HERMES_CUSTOM_ALIYUN_TOKEN_PLAN_API_KEY",
    "ALIBABA_TOKEN_PLAN_CN_PERSONAL_API_KEY",
    "ALIBABA_TOKEN_PLAN_CN_API_KEY",
    "QWEN_TOKEN_PLAN_API_KEY",
    "BAILIAN_TOKEN_PLAN_API_KEY",
    "ALIBABA_TOKEN_PLAN_API_KEY",
    "TOKEN_PLAN_API_KEY",
)

# Primary: Alibaba Cloud's official CN Token Plan API host on aliyuncs.com — the SAME host
# Hermes core's alibaba-token-plan-cn provider uses (plugins/model-providers/alibaba/__init__.py).
# Fallback: the Qwen platform's Token Plan host (documented at platform.qianwenai.com). Both are
# Alibaba-operated. Domain fallback only on network/404-class failures, never auth/parameter errors.
_DEFAULT_BASE_URL = "https://token-plan.cn-beijing.maas.aliyuncs.com"
_FALLBACK_BASE_URL = "https://token-plan.maas.qianwenaiapi.com"
_SUBMIT_PATH = "/api/v1/services/aigc/video-generation/video-synthesis"
_TASK_PATH = "/api/v1/tasks/{task_id}"

_POLL_INTERVAL_S = 10.0
_POLL_DEADLINE_S = 1200.0  # wan3.0 typically 1-5 min; long 1080P clips can run longer
_HTTP_TIMEOUT_S = 60.0

_RATIOS = {"16:9", "9:16", "1:1", "4:3", "3:4", "21:9", "adaptive"}
_MODEL = "wan3.0-video"


def _api_key() -> str:
    for name in _KEY_NAMES:
        try:
            value = get_secret_str(name)
        except Exception:
            value = ""
        if value and value.strip():
            return value.strip()
    return ""


def _base_urls() -> list[str]:
    """Configured base first, then the official-docs domain as fallback."""
    candidates: list[str] = []
    env = os.environ.get("TOKEN_PLAN_VIDEO_BASE_URL", "").strip()
    if env:
        candidates.append(env.rstrip("/"))
    try:
        from hermes_cli.config import load_config_readonly

        cfg = (load_config_readonly().get("video_gen") or {}).get("token-plan-video") or {}
        value = cfg.get("base_url")
        if isinstance(value, str) and value.strip():
            candidates.append(value.strip().rstrip("/"))
    except Exception:
        pass
    candidates.append(_DEFAULT_BASE_URL)
    candidates.append(_FALLBACK_BASE_URL)
    seen: set[str] = set()
    out: list[str] = []
    for url in candidates:
        if url not in seen:
            seen.add(url)
            out.append(url)
    return out


def _http_json(method: str, url: str, key: str, payload: Optional[dict] = None,
               *, async_header: bool = False) -> dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }
    if async_header:
        headers["X-DashScope-Async"] = "enable"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=_HTTP_TIMEOUT_S) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")[:2000]
        except Exception:
            pass
        raise _ApiHttpError(exc.code, body) from exc


class _ApiHttpError(RuntimeError):
    def __init__(self, status: int, body: str):
        self.status = status
        self.body = body
        super().__init__(f"HTTP {status}: {body[:500]}")


def _interrupted() -> bool:
    try:
        from tools.interrupt import is_interrupted

        return bool(is_interrupted())
    except Exception:
        return False


def _clamp_resolution(resolution: str) -> str:
    digits = "".join(ch for ch in str(resolution) if ch.isdigit())
    try:
        height = int(digits) if digits else 720
    except ValueError:
        height = 720
    if height < 720:
        return "480P"
    if height < 1080:
        return "720P"
    return "1080P"


class TokenPlanVideoGenProvider(VideoGenProvider):
    """wan3.0-video All-in-One over the Token Plan async task API."""

    name = "token-plan-video"
    display_name = "Token Plan Video (Wan 3.0)"

    def is_available(self) -> bool:
        return bool(_api_key())

    def list_models(self) -> list[dict[str, Any]]:
        return [
            {
                "id": _MODEL,
                "display": "Wan 3.0 (All-in-One)",
                "speed": "~1-5 min",
                "strengths": "30s native audio, first/last frame, multi-modal reference",
                "price": "Token Plan Credits",
                "modalities": ["text", "image"],
            }
        ]

    def default_model(self) -> Optional[str]:
        return _MODEL

    def capabilities(self) -> dict[str, Any]:
        return {
            "modalities": ["text", "image"],
            "aspect_ratios": ["16:9", "9:16", "1:1", "4:3", "3:4", "21:9", "adaptive"],
            "resolutions": ["480p", "720p", "1080p"],
            "min_duration": 2,
            "max_duration": 30,
            "supports_audio": True,
            "supports_negative_prompt": False,
            "supports_seed": True,
            "supports_upscale": False,
            "max_reference_images": 10,
            "description_notes": [
                "wan3.0-video All-in-One: image_url -> first-frame mode; reference_image_urls -> reference mode. The two are mutually exclusive upstream; pass only one kind.",
                "Outputs native audio (dialogue/BGM/SFX) by default; set audio=false to mute.",
                "Async task, typically 1-5 minutes. 30fps MP4, duration 2-30 seconds.",
                "For first-frame (image_url) or reference modes, prefer aspect_ratio=\"adaptive\" so the output matches the source material.",
            ],
        }

    def get_setup_schema(self) -> dict[str, Any]:
        return {
            "name": self.display_name,
            "badge": "subscription",
            "tag": "Aliyun Bailian Token Plan — wan3.0-video, reuses the existing sk-sp- key (Credits)",
            "env_vars": [
                {
                    "key": "HERMES_CUSTOM_ALIYUN_TOKEN_PLAN_API_KEY",
                    "prompt": "Token Plan API key (sk-sp-)",
                    "url": "https://bailian.console.aliyun.com/cn-beijing/subscription/token-plan",
                }
            ],
        }

    # -- internals ---------------------------------------------------------

    def _build_payload(
        self, prompt: str, *, model: str, image_url: Optional[str],
        reference_image_urls: Optional[list[str]], duration: Optional[int],
        aspect_ratio: str, resolution: str, audio: Optional[bool],
        seed: Optional[int],
    ) -> dict[str, Any]:
        media: list[dict[str, str]] = []
        if reference_image_urls:
            media = [
                {"type": "reference_image", "url": u}
                for u in reference_image_urls[:10]
                if isinstance(u, str) and u.strip()
            ]
        elif image_url:
            media = [{"type": "first_frame", "url": image_url}]
        input_block: dict[str, Any] = {"prompt": prompt}
        if media:
            input_block["media"] = media
        try:
            seconds = int(duration) if duration else 5
        except (TypeError, ValueError):
            seconds = 5
        seconds = max(2, min(30, seconds))
        parameters: dict[str, Any] = {
            "resolution": _clamp_resolution(resolution),
            "ratio": aspect_ratio if aspect_ratio in _RATIOS else "adaptive",
            "duration": seconds,
            "prompt_extend": True,
            "watermark": False,
        }
        if audio is not None:
            parameters["audio"] = bool(audio)
        if seed is not None:
            parameters["seed"] = int(seed)
        return {"model": model, "input": input_block, "parameters": parameters}

    def _submit(self, payload: dict[str, Any], key: str) -> tuple[str, str]:
        """Return (task_id, base_url). Falls back across domains only on
        network/404-class failures, never on auth or parameter errors."""
        last_error: Optional[Exception] = None
        for base in _base_urls():
            url = base + _SUBMIT_PATH
            try:
                data = _http_json("POST", url, key, payload, async_header=True)
            except (urllib.error.URLError, _ApiHttpError) as exc:
                status = getattr(exc, "status", None)
                if status is not None and status not in (404, 405, 502, 503):
                    raise  # auth/parameter error: same on every domain
                last_error = exc
                logger.debug("token-plan-video submit failed on %s: %s", base, exc)
                continue
            output = data.get("output") or {}
            task_id = output.get("task_id")
            if task_id:
                return task_id, base
            raise RuntimeError(
                f"submit returned no task_id: code={data.get('code')} message={data.get('message')}"
            )
        raise RuntimeError(f"video submit failed on all Token Plan endpoints: {last_error}")

    def _poll(self, task_id: str, base: str, key: str) -> dict[str, Any]:
        url = base + _TASK_PATH.format(task_id=task_id)
        deadline = time.monotonic() + _POLL_DEADLINE_S
        while True:
            if _interrupted():
                raise RuntimeError("interrupted while waiting for video task")
            data = _http_json("GET", url, key)
            output = data.get("output") or {}
            status = output.get("task_status")
            if status == "SUCCEEDED":
                return data
            if status in ("FAILED", "CANCELED", "UNKNOWN"):
                raise RuntimeError(
                    f"video task {status}: code={output.get('code')} message={output.get('message')}"
                )
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"video task {task_id} not terminal within {int(_POLL_DEADLINE_S)}s (last={status})"
                )
            time.sleep(_POLL_INTERVAL_S)

    # -- ABC ---------------------------------------------------------------

    def generate(
        self, prompt: str, *, model: Optional[str] = None, image_url: Optional[str] = None,
        reference_image_urls: Optional[list[str]] = None, duration: Optional[int] = None,
        aspect_ratio: str = "16:9", resolution: str = "720p",
        negative_prompt: Optional[str] = None, audio: Optional[bool] = None,
        seed: Optional[int] = None, **kwargs: Any,
    ) -> dict[str, Any]:
        model_id = model or self.default_model() or _MODEL

        def fail(error: str, error_type: str) -> dict[str, Any]:
            return error_response(
                error=error, error_type=error_type, provider=self.name,
                model=model_id, prompt=prompt, aspect_ratio=aspect_ratio,
            )

        if not prompt or not prompt.strip():
            return fail("prompt is required", "invalid_request")
        if image_url and reference_image_urls:
            return fail(
                "image_url (first-frame) and reference_image_urls are mutually exclusive upstream; pass only one",
                "invalid_request",
            )
        key = _api_key()
        if not key:
            return fail("Token Plan API key not found (HERMES_CUSTOM_ALIYUN_TOKEN_PLAN_API_KEY)", "missing_credentials")

        payload = self._build_payload(
            prompt, model=model_id, image_url=image_url,
            reference_image_urls=reference_image_urls, duration=duration,
            aspect_ratio=aspect_ratio, resolution=resolution, audio=audio, seed=seed,
        )
        try:
            task_id, base = self._submit(payload, key)
            logger.info("token-plan-video task submitted: %s (%s)", task_id, base)
            result = self._poll(task_id, base, key)
        except Exception as exc:
            logger.debug("token-plan-video generation failed", exc_info=True)
            return fail(f"Token Plan video generation failed: {exc}", "api_error")

        output = result.get("output") or {}
        video_url = output.get("video_url")
        if not video_url:
            return fail("task SUCCEEDED but no video_url in response", "empty_response")
        try:
            video_ref = str(save_url_video(video_url, prefix="token-plan"))
        except Exception as exc:
            logger.debug("token-plan-video: local save failed (%s); returning URL", exc)
            video_ref = video_url
        usage = result.get("usage") or {}
        return success_response(
            video=video_ref, model=model_id, prompt=prompt,
            modality="image" if (image_url or reference_image_urls) else "text",
            aspect_ratio=aspect_ratio,
            duration=int(usage.get("output_video_duration") or payload["parameters"]["duration"]),
            provider=self.name,
            extra={"task_id": task_id, "usage": usage},
        )


def register(ctx) -> None:
    ctx.register_video_gen_provider(TokenPlanVideoGenProvider())
