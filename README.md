# GLM 5.2 + Qwen-VL Vision Bridge

An MCP server that lets **GLM 5.2** — a text-only model driving Claude Code —
"see" images and video by **delegating to a vision-capable model**. The backend
is pluggable: use the default **Ollama** (`qwen3.5:397b`) on Ollama Cloud or a
local `ollama serve`, **or** point it at any **OpenAI-compatible** vision
endpoint — OpenAI (`gpt-4o`), OpenRouter (one key → Claude/Gemini/etc.),
Together, Groq, Mistral, Azure OpenAI, or a local vLLM/LM Studio server. When
GLM encounters an image it can't interpret, it calls a vision tool, gets back a
text description, and continues coding.

```
user task with image ──▶ GLM 5.2 (text model, Claude Code)
                              │  calls describe_image tool
                              ▼
                    glm-vision-bridge (MCP server, stdio)
                              │  routes by VISION_PROVIDER to one of:
                              │    • ollama  -> POST {OLLAMA_URL}/api/chat
                              │    • openai  -> POST {VISION_BASE_URL}/chat/completions
                              │  Authorization: Bearer $..._API_KEY
                              ▼
                    vision LLM (qwen3.5 / gpt-4o / Claude / Gemini / ...) ──▶ text
                              │
                              ▼
                    GLM 5.2 reads the description, continues coding
```

This repo also layers a **modality-aware medical imaging assistant**
(research/education only, behind an UNVALIDATED banner) on the same bridge.

## Quickstart (clone & run, with the wizard)

The recommended path if you want to **use it *and* change it**: clone, run the
wizard, and an editable install keeps your edits live.

```powershell
git clone https://github.com/nikhilram/glm-vision-bridge.git
cd glm-vision-bridge
python setup_wizard.py
```

The wizard walks you through: (1) optional identity for re-publishing, (2)
`pip install -e .` so the `glm-vision-bridge` command is on PATH **and your
edits take effect immediately**, (3) your Ollama connection (Cloud key or local
URL), and (4) registering the MCP server with Claude Code. It never writes your
API key to a file in this folder.

### Manual setup (no wizard)

```powershell
git clone https://github.com/nikhilram/glm-vision-bridge.git
cd glm-vision-bridge
pip install -e .            # editable: edits to this folder take effect live
```

Then register the MCP server, picking a backend by setting env vars:

```powershell
# 1) Ollama Cloud (default provider; key from https://ollama.com/settings/keys):
claude mcp add glm-vision-bridge -e OLLAMA_API_KEY=sk-.... -- glm-vision-bridge

# 2) local ollama serve (no key):
claude mcp add glm-vision-bridge -e OLLAMA_URL=http://localhost:11434 -- glm-vision-bridge

# 3) ANY OpenAI-compatible provider (OpenAI, OpenRouter, Together, Groq, ...):
claude mcp add glm-vision-bridge \
  -e VISION_PROVIDER=openai \
  -e VISION_API_KEY=sk-.... \
  -e VISION_MODEL=gpt-4o \
  -- glm-vision-bridge
#    For OpenRouter (one key -> Claude/Gemini/etc.):
#      -e VISION_BASE_URL=https://openrouter.ai/api/v1 -e VISION_MODEL=anthropic/claude-sonnet-4
#    VISION_API_KEY falls back to OPENAI_API_KEY if you already have it in env.
```

Then restart Claude Code and ask GLM about any image. A sanitized
`.mcp.json.example` is included if you prefer a project-local config — copy it
to `.mcp.json` and fill in your key (`.mcp.json` is gitignored).

> Want a frozen, non-editable install instead? `pipx install glm-vision-bridge`
> works once the package is published to PyPI — but you lose the "edit and run"
> workflow that cloning gives you.

## Prerequisites

1. A **vision-capable LLM** you can reach. The default provider is **Ollama**
   (Ollama Cloud key from https://ollama.com/settings/keys, or a local
   `ollama serve`). Or any **OpenAI-compatible** provider with an API key:
   OpenAI, OpenRouter, Together, Groq, Mistral, Azure OpenAI, or a local
   vLLM/LM Studio server.
2. A **vision-capable model** the backend serves, referenced by tag. Ollama
   default: `qwen3.5:397b` (other cloud tags: `kimi-k2.7-code`,
   `mistral-large-3:675b`, `gemma4:31b`, `minimax-m3`). OpenAI-compatible:
   `gpt-4o`, `anthropic/claude-sonnet-4` (via OpenRouter), etc. — set via
   `VISION_MODEL`.
3. **Python 3.10+** available as `python`.

> **Local Ollama instead of Cloud?** Set `OLLAMA_URL=http://localhost:11434`,
> leave `OLLAMA_API_KEY` empty, and `ollama pull qwen2.5vl:7b` once.
>
> **Any OpenAI-compatible provider instead?** Set `VISION_PROVIDER=openai`,
> `VISION_API_KEY=...` (or rely on `OPENAI_API_KEY`), `VISION_MODEL=...`, and
> `VISION_BASE_URL=...` if not OpenAI's default.

## How GLM uses it

Once the MCP server is registered, Claude Code spawns it over stdio and GLM
gets the vision tools. The `CLAUDE.md` in this repo tells GLM when and how to
call them. No per-task setup — just ask:

> "Recreate the login screen from `mockups/login.png` as a React component."

GLM calls `describe_image(source="mockups/login.png", question="Describe the
UI layout, colors, and text so I can recreate it in React.")`, reads the
result, and writes the component.

## Configuration

All settings are environment variables (set in `.mcp.json`'s `env` block, or
passed via `claude mcp add -e ...`). `VISION_PROVIDER` selects the backend;
the other `VISION_*` vars are shared, and the `OLLAMA_*` vars are used only by
the `ollama` provider (the default, for back-compat).

| Variable | Default | Purpose |
|---|---|---|
| `VISION_PROVIDER` | `ollama` | Backend: `ollama` (native `/api/chat`) or `openai` (OpenAI-compatible `/chat/completions`) |
| `VISION_MODEL` | `qwen3.5:397b` | Vision model tag — shared by both providers (set `gpt-4o`, `anthropic/claude-sonnet-4`, ...) |
| `VISION_BASE_URL` | `https://api.openai.com/v1` | OpenAI-compatible endpoint root (openai provider); override for OpenRouter/Together/Groq/local |
| `VISION_API_KEY` | *(empty)* | Key for the openai provider; falls back to `OPENAI_API_KEY` |
| `OLLAMA_URL` | `https://ollama.com` | Ollama endpoint (ollama provider) — use `http://localhost:11434` for local |
| `OLLAMA_API_KEY` | *(empty)* | Bearer key for Ollama Cloud (ollama provider) — ignored for local |
| `VISION_DEFAULT_QUESTION` | *(descriptive)* | Fallback question if GLM omits one |
| `VISION_MAX_TOKENS` | `1024` | Max tokens in a description |
| `MEDICAL_MAX_TOKENS` | `2048` | Max tokens for a medical report |
| `VISION_TIMEOUT` | `120` | Seconds — URL download + LLM call |
| `VISION_MAX_IMAGE_BYTES` | `15728640` (15 MB) | Hard cap on input image size |

## Tools

Four MCP tools, all of which **never raise** — every failure comes back as a
readable `Vision bridge error: ...` string so GLM's agent loop keeps running.

```python
describe_image(
    source: str,            # file path | http(s) URL | base64 | data-URI
    question: str = <auto>,  # what to ask the vision model
    max_tokens: int = 1024,  # max description length
) -> str                     # the description, or "Vision bridge error: ..."

describe_clipboard_image(
    question: str = <auto>,   # describe the image currently on the OS clipboard
    max_tokens: int = 1024,
) -> str                     # description, or "Vision bridge error: ..."
                             # (no image on clipboard / too large / Ollama error)

describe_video(
    source: str,             # local path to a video of UI interaction (.mp4, ...)
    question: str = <auto>,  # sequence-aware prompt; defaults to a UI-interaction prompt
    n_frames: int = 8,       # evenly-spaced frames sampled into ONE call
    max_tokens: int = 1024,
) -> str                     # one time-ordered narrative of the interaction

analyze_medical_image(
    source: str,             # file path | http(s) URL | base64 | data-URI
    modality: str,           # "chest_xray" | "ct_slice" | "fundus"
    question: str | None,    # observational question; diagnosis-seeking is rewritten
    max_tokens: int = 2048,
) -> str                     # JSON of structured findings (with UNVALIDATED banner),
                             # or "Vision bridge error: ..."
```

## Medical imaging assistant (research/education only)

A general VLM is **not** validated for medicine. Every medical output is
stamped with `UNVALIDATED — research/education only — NOT for diagnosis or
patient care.` and is not for diagnosis or patient care. Diagnosis-seeking
questions are rewritten to observational language automatically.

The `ModalityAdapter` interface (`medical/adapter.py`) is the linchpin:
`preprocess → prompt → parse`. Adapters self-register; **adding a modality =
one new file in `medical/adapters/` + one import line in `__init__.py`**.
Built-in adapters: `chest_xray`, `ct_slice`, `fundus`.

### Interactive

GLM calls `analyze_medical_image(source, modality="chest_xray", question=None)`
and gets a JSON string of structured findings (banner always included).

### Batch (CLI)

```bash
python -m batch_runner \
  --dataset manifest.csv \
  --modality chest_xray \
  --out report.jsonl \
  --workers 4
```

`manifest.csv` needs `image_id,path` columns. Output is one JSON line per image,
resumable by `image_id`. Per-image errors become error records and never crash
the run (exit 0; exit 2 = config/manifest problem).

## Robustness workflow (clipboard + video helpers)

GLM 5.2 is text-only and can't see images pasted into chat. For pasted images,
GLM calls `describe_clipboard_image` directly — snip with Win+Shift+S and GLM
reads the OS clipboard with no file-saving step. Two small helper scripts
exist as fallbacks / for video frame extraction:

- **`tools/clip.py`** — save the current clipboard image to `inbox/` and print
  its path. Fallback when `describe_clipboard_image` isn't loaded.
  `python tools/clip.py`.
- **`tools/sample_video.py`** — extract N evenly-spaced frames from a video
  into `inbox/` and print each path. Fallback when `describe_video` isn't
  loaded. `python tools/sample_video.py <video.mp4> --n 8`. Requires
  `opencv-python` (install with `pip install -e ".[video]"`).

The `inbox/` directory is created on demand. See `CLAUDE.md` for the full
per-scenario rules GLM follows.

## Testing

```powershell
pip install -e ".[dev]"     # installs pytest + build + twine
pytest -q                   # unit tests (mocked — no Ollama needed)
```

203 tests, all mocked (Ollama + HTTP), so they run with no backend running.

### Live smoke tests (require a live backend + a valid key)

The smoke scripts route through the same `llm_client` provider dispatcher the
MCP server uses, so they exercise whichever backend `VISION_PROVIDER` selects —
`ollama` (needs `OLLAMA_API_KEY`) or `openai` (needs `VISION_API_KEY`, with an
`OPENAI_API_KEY` fallback).

```powershell
python smoke_test.py --image samples/vision_test.png                 # describe_image round-trip
python video_smoke_test.py --video samples/ui_interaction.mp4         # describe_video round-trip
python medical_smoke_test.py --modality chest_xray --image samples/normal_cxr_pa.jpg
python medical_smoke_test.py --modality ct_slice   --image samples/ct_slice_axial.jpg
python medical_smoke_test.py --modality fundus     --image samples/fundus_normal.jpg
```

The smoke tests read your key from `.mcp.json` (set it once there); a real
environment variable overrides `.mcp.json` if present. To smoke-test the
OpenAI-compatible backend instead, set `VISION_PROVIDER=openai` and
`VISION_API_KEY` in `.mcp.json` (see `.mcp.json.openai.example`).

### Batch runner (dataset scale)

```powershell
python -m batch_runner --dataset manifest.csv --modality chest_xray --out report.jsonl --workers 4
```

## Layout

```
vision_bridge/        MCP server: describe_image, describe_clipboard_image, describe_video
  server.py           tool registration + dispatch (describe_video samples
                      frames via tools/sample_video.extract_frames_bytes)
  ollama_client.py    Ollama /api/chat call
  image_io.py         resolve source -> bytes (file/url/base64)
  config.py           env-driven settings
medical/              modality-aware medical assistant (UNVALIDATED banner)
  adapter.py          ModalityAdapter Protocol + registry
  adapters/           chest_xray, ct_slice, fundus (+ shared _common.py)
  orchestrator.py     preprocess -> prompt -> VLM -> parse (never raises)
  schema.py           StructuredFindings data model
  safety.py           single-sourced UNVALIDATED banner + question rewriting
batch_runner/         dataset-scale CLI through the same adapters
tools/                clip.py (clipboard), sample_video.py (video frames)
tests/                203 unit tests (mocked, no backend needed)
samples/              vision_test.png, ui_interaction.mp4, normal_cxr_pa.jpg,
                      ct_slice_axial.jpg, fundus_normal.jpg (all CC0 / synthetic)
setup_wizard.py       clone-and-run guided setup
smoke_test.py         live describe_image round-trip
video_smoke_test.py   live describe_video round-trip
medical_smoke_test.py live medical adapter round-trip
.mcp.json.example     sanitized config template (copy to .mcp.json, fill key)
CLAUDE.md             tells GLM when/how to delegate to vision
```

## Publishing (maintainer)

This repo is set up for editable clone-and-run, not PyPI. If you do want to
publish a frozen wheel to PyPI: first edit `pyproject.toml` (`authors`,
`project.urls`) and confirm the `LICENSE` (MIT), then:

```powershell
python -m pip install --upgrade build twine
python -m build
twine upload dist/*
```

Recipients then `pipx install glm-vision-bridge`. Bump `version` in
`pyproject.toml` for each release.

## License

MIT — see [LICENSE](LICENSE).