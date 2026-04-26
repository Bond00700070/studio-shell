# lowvram-studio

A local, all-in-one AI media generation studio aimed at consumer GPUs
(6–8 GB VRAM, including 10-series Nvidia cards). Wraps **ComfyUI** as
the inference engine and adds:

- a **chat-driven agent** that turns plain English into queued jobs,
- a **persistent job queue** with retries and cancellation,
- a **gallery browser** with metadata sidecars,
- curated **low-VRAM workflow presets** for Flux Schnell, SDXL Turbo,
  LTX-Video, Hunyuan Video (FP8 + sequential offload), Wan 2.1, and
  4× Real-ESRGAN upscale,
- a **CivitAI downloader with a content-policy gate**,
- a **minimal vanilla-JS web UI** (no build step).

Why "wraps ComfyUI" rather than reimplementing it? ComfyUI is the de-facto
low-VRAM-friendly inference engine for these models. Reinventing diffusion
loading and sampling would only produce a half-broken clone; the value is
in the layer above.

## What this is NOT

- **Not a model bundle.** Studio ships workflow templates, not weights.
  The installer + CivitAI downloader help you get the weights you need.
- **Not a deepfake / look-alike tool.** The CivitAI downloader refuses
  models that look like real-person LoRAs / embeddings (celebrity,
  actress, athlete, youtuber, "deepfake of …"). NSFW content is gated
  behind an explicit `--allow-mature` opt-in. **Anything tagged or
  described as involving minors is refused outright** — there is no
  bypass flag.
- **Not for hosting public services.** It's a single-user, localhost-bound
  tool by default. Exposing it to the internet is your responsibility.

## Hardware targets

| GPU                          | Workflows that should run        |
| ---------------------------- | -------------------------------- |
| GTX 1060 6 GB / 1660 6 GB    | Flux Schnell FP8, SDXL Turbo, Wan 2.1, Upscale |
| RTX 2060 / 3060 8 GB         | + LTX-Video                       |
| RTX 4060 / 4070 8 GB         | + Hunyuan Video FP8 (slow but OK) |
| 12 GB+                       | everything                        |

CPU-only inference works for the smaller models but is glacial; treat it
as a fallback for testing the pipeline, not for real workflows.

## Install

```bash
git clone <this-repo>
cd lowvram-studio
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -v                 # 99/99 should pass

# One-time: install ComfyUI
studio install --cuda 12.1   # or --cuda 11.8, --cuda 12.4, or omit for CPU
# (--dry-run to see exactly what it'll do first)

# Then in two separate terminals:
studio serve              # web UI + API on http://127.0.0.1:8765
# elsewhere:
cd <your ComfyUI install dir>
./venv/bin/python main.py --listen 127.0.0.1 --port 8188
# elsewhere again:
studio worker             # consumes the queue, submits to ComfyUI
```

Open <http://127.0.0.1:8765/>. Use the chat box to describe what you
want — for example:

> *flux: a fox in snow, 1024x1024, 4 steps, queue 4*

> *make a video of a city street at sunset, 49 frames, 24 fps*

> *upscale the last image*

The agent translates that into tool calls (`select_workflow`, `set_prompt`,
`set_resolution`, …, `queue`) and the worker picks the jobs up.

## Configuration

Optional `~/.lowvram-studio/config.toml`:

```toml
[studio]
root = "~/.lowvram-studio"
allow_mature = false          # CivitAI NSFW opt-in (default: off)

[comfy]
host = "127.0.0.1"
port = 8188
install_dir = "~/.lowvram-studio/comfy"

[civitai]
token = "civitai_..."         # optional, only needed for some downloads

[huggingface]
token = "hf_..."              # optional, used by some workflows

[agent]
backend = "echo"              # "echo" (built-in, no key) | "anthropic" | "openai"
anthropic_api_key = "..."     # for "anthropic"
openai_api_key = "..."        # for "openai" or any compatible endpoint
openai_base_url = "..."       # e.g. http://localhost:11434/v1 for Ollama
```

## CLI

```
studio install     [--cuda 12.1] [--dry-run]   clone + set up ComfyUI
studio serve       [--host] [--port]           web UI + API
studio worker                                   queue worker
studio agent       "instruction in english"    one-off agent run
studio queue       list [--status pending]
                   cancel <id>
studio gallery     [--limit N]
studio civitai     info <model_id> [--version-id N]
                   download <model_id> --version-id N [--allow-mature]
```

## Workflows shipped

| Name                | Kind     | VRAM     | Notes                                        |
| ------------------- | -------- | -------- | -------------------------------------------- |
| `flux-schnell-fp8`  | image    | ~6 GB    | 4-step distilled, CFG=1                      |
| `sdxl-turbo-fp8`    | image    | ~6 GB    | 1–4 step                                     |
| `ltx-video`         | video    | ~8 GB    | 24fps, ~97 frames default                    |
| `hunyuan-video-fp8` | video    | ~8 GB *  | Sequential CPU offload — slow but functional |
| `wan-2-1`           | video    | ~6 GB    | 1.3B model, 16fps, 81 frames default         |
| `upscale-4x`        | upscale  | ~4 GB    | 4×-UltraSharp / Real-ESRGAN                  |

Each workflow has an entry under `studio/workflows/builders.py`. To add
a new preset, write a builder and register it in `registry.py`. Look at
the existing builders for the wiring patterns.

## CivitAI content policy

The studio refuses the following categories outright (no opt-in flag):

- Anything CivitAI labels as `minor` / `loli` / `shota` / `child` / etc.
- LoRAs / embeddings of **named real people** (heuristic: tags or model
  card text mentioning *celebrity*, *actor*, *actress*, *singer*,
  *athlete*, *youtuber*, *deepfake*, *look-alike*, etc.). These are
  deepfake tooling.

NSFW (`Soft` / `Mature` / `X` / `XXX`) downloads require explicit
`--allow-mature` (CLI) or `allow_mature = true` (config). Refusals
always take precedence over the mature opt-in.

These rules live in <code>studio/civitai/gate.py</code> and are covered
by the test suite.

## Architecture

```
studio/
  config.py         settings, paths, defaults
  workflows/        ComfyUI graph builders + registry
  comfy/            HTTP client + subprocess manager
  queue/            SQLite-backed job queue
  worker.py         pulls jobs → submits → records outputs
  agent/            tool-use loop + Echo / Anthropic / OpenAI backends
  gallery/          outputs index + metadata sidecars
  civitai/          API client + content-policy gate
  installer/        ComfyUI installer planner
  api/              FastAPI app
  web/              Jinja templates + vanilla-JS client
  cli.py            `studio` entry point
tests/              99 tests, no GPU required
```

## Tests

```bash
pytest -v
```

What's covered without a GPU:

- **workflows**: per-preset graph shape (12 tests)
- **civitai/gate**: refusals (minor terms, real-person LoRAs), mature
  gating, precedence, error messaging (15 tests)
- **civitai/client**: gate-before-download, atomic rename, auth headers,
  mature opt-in, refusal-without-fetching-bytes (7 tests)
- **comfy**: submit / history / wait / view round-trip via `httpx.MockTransport`,
  timeout, status-error (10 tests)
- **queue**: enqueue / claim / mark / retries / cancel / persistence (10 tests)
- **gallery**: indexing, sidecars, mtime sort, by-workflow (7 tests)
- **agent**: tool dispatch, validation, end-to-end EchoBackend grammar (19 tests)
- **worker**: success / failure / empty paths against a stub ComfyUI (3 tests)
- **installer**: planner, torch index detection, branch pinning (5 tests)
- **api**: health, workflows, jobs CRUD, chat, gallery + traversal block (11 tests)

Total: **99 tests passing**. None require a GPU, network, ComfyUI, or
real model weights.

What's **not** covered: actual diffusion inference (it requires GPU +
multi-gigabyte weights). Use the smoke command in the install section to
sanity-check end-to-end on real hardware.

## License

See <code>LICENSE</code>.
