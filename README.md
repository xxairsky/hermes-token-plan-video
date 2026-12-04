# token-plan-video

Video-generation backend plugin for [Hermes Agent](https://github.com/NousResearch/hermes-agent):
**Aliyun Bailian Token Plan `wan3.0-video` (Wan 3.0 All-in-One)** through the native
`video_generate` tool, billed against the subscription's **Credits** — no pay-as-you-go setup.

Complements the community [`dashscope-video`](https://github.com/rriggs/hermes-plugin-dashscope-video)
plugin (HappyHorse 1.1, 3–10 s): this backend exposes the newer wan3.0-video model —
up to **30 s**, **native audio** (dialogue/BGM/SFX), first-frame and multi-modal reference
modes, 21:9 — on the China-site Token Plan endpoint.

## Requirements

- Hermes Agent **>= 0.23.0** (video-generation provider plugin API)
- An Aliyun Bailian **Token Plan** subscription (Personal or Team, China site) —
  `wan3.0-video` is included in the plan's model list
- The plan's `sk-sp-` API key (the same key used for Token Plan chat/TTS)

## Install

From the plugin catalog (once the catalog pin lands):

```bash
hermes plugins install token-plan-video
hermes plugins enable token-plan-video
```

Manual install: place this directory at `~/.hermes/plugins/video_gen/token-plan-video/`
(or `~/.hermes/plugins/token-plan-video/`), then enable it (`hermes plugins enable
video_gen/token-plan-video` for the category path).

## Configure

```yaml
video_gen:
  provider: token-plan-video
  model: wan3.0-video
```

The key is resolved through Hermes's scoped secret API (`agent.secret_scope`), first hit wins:

1. `HERMES_CUSTOM_ALIYUN_TOKEN_PLAN_API_KEY` (the Token Plan chat provider's `key_env`)
2. `ALIBABA_TOKEN_PLAN_CN_PERSONAL_API_KEY` / `ALIBABA_TOKEN_PLAN_CN_API_KEY`
3. `QWEN_TOKEN_PLAN_API_KEY` / `BAILIAN_TOKEN_PLAN_API_KEY` / `ALIBABA_TOKEN_PLAN_API_KEY` / `TOKEN_PLAN_API_KEY`

Optional endpoint override (defaults to the CN Token Plan host, with the help-docs
domain as a network-level fallback):

```yaml
video_gen:
  token-plan-video:
    base_url: https://token-plan.maas.qianwenaiapi.com
```

or `TOKEN_PLAN_VIDEO_BASE_URL` in the environment.

## Usage

Once enabled, Hermes's `video_generate` tool routes through this backend:

| Parameter | Values | Notes |
|---|---|---|
| `prompt` | text | required; `prompt_extend` is on server-side |
| `duration` | 2–30 s | clamped; default 5 |
| `resolution` | 480p / 720p / 1080p | clamped to the nearest tier |
| `aspect_ratio` | 16:9, 9:16, 1:1, 4:3, 3:4, 21:9, adaptive | unknown values fall back to `adaptive` |
| `audio` | true / false | native audio track on by default; `false` mutes |
| `seed` | int | reproducibility |
| `image_url` | URL | first-frame image-to-video |
| `reference_image_urls` | ≤ 10 URLs | reference-to-video; **mutually exclusive** with `image_url` |

For first-frame/reference modes prefer `aspect_ratio: adaptive` so the output matches
the source material. Watermark is off.

**Timeout note.** Generation is an async task (submit → poll every 10 s → download),
typically 1–5 minutes; the plugin's own polling deadline is 1200 s and its timeout
error carries the `task_id` so a task can be resumed without resubmitting (never
resubmit a running task — it wastes Credits). If the executor's generic tool deadline
is lower (default 420 s), raise it so the plugin's own timeout fires first:

```yaml
timeouts:
  tools:
    sequential_call: 1260
    concurrent_batch: 1260
```

Generated MP4s are saved under `$HERMES_HOME/cache/generated/videos/` because the
platform's `video_url` expires after 24 h; the local path is returned for native
media delivery, falling back to the URL if the download fails.

## Disclosure

- Sends the prompt and any reference-media URLs, with the account's Token Plan key,
  to Alibaba Cloud's official China Token Plan host `token-plan.cn-beijing.maas.aliyuncs.com`
  (the same `aliyuncs.com` host Hermes core's own `alibaba-token-plan-cn` provider uses),
  falling back only on network/404-class errors to the Qwen platform host
  `token-plan.maas.qianwenaiapi.com` (documented at `platform.qianwenai.com`). Both hosts are
  Alibaba-operated; the primary is the `aliyuncs.com` domain recognized by Hermes core.
- Downloads the generated video to the local Hermes cache.
- Keys are read through Hermes's secret API; nothing is logged or persisted by the plugin.
- No telemetry, no pay-as-you-go fallback, no automatic model substitution.
- Billing: subscription Credits (video consumes significantly more than text/image;
  see the Bailian console usage statistics for exact rates).

## Tests

```bash
HERMES_AGENT_REPO=../hermes-agent PYTHONPATH=../hermes-agent python -m pytest -q
```

Unit tests cover payload construction, mode routing, clamping, error envelopes and
the submit/poll/download cycle with mocked transport — no network access.

## License

MIT
