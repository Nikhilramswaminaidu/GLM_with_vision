# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## The rule GLM must follow: you cannot see images

**You (GLM 5.2) have no vision input.** When a task involves an image — a UI
mockup, screenshot, chart, diagram, dataset sample, output PNG, anything
visual — do **not** reason about it blind. Delegate to a vision-capable LLM via
the `glm-vision-bridge` MCP server tools. The backend is pluggable
(`VISION_PROVIDER`): Ollama (`qwen3.5:397b` on Ollama Cloud or a local
`ollama serve`) **or** any OpenAI-compatible endpoint (OpenAI, OpenRouter,
Together, Groq, Mistral, Azure OpenAI, local vLLM/LM Studio).

1. Call `describe_image` (general) or `analyze_medical_image` (medical, see
   Architecture). Pass the image's **source**: a local file path, an
   `http(s)` URL, or a base64 string / data-URI.
2. Pass a focused **`question`** tailored to what you need next.
3. Read the text description that comes back, then **continue coding**.
4. For a different aspect of the *same* image, call again with a different
   `question` — each call is independent.

**Pasted image** → you only see a placeholder; you do NOT receive the bytes.
Ask the user to snip the image to the clipboard (Win+Shift+S), then call
`describe_clipboard_image` directly — it reads the OS clipboard with no
file-saving step. If that tool isn't loaded, fall back to
`python tools/clip.py` (saves the clipboard image to `inbox/` and prints its
path) then `describe_image` on that path.

**Video** (`*.mp4` etc.) of UI interaction → call `describe_video(source,
question=..., n_frames=8)`; it samples evenly-spaced frames and sends them to
the vision model in ONE call with a sequence-aware prompt, returning one
time-ordered narrative of the interaction to code from. (Low-level fallback:
`python tools/sample_video.py <path> --n 8`, then `describe_image` on each
printed frame path — N disconnected descriptions, no cross-frame context.)

**Many images** (a list of paths, a directory, or a glob) → loop `describe_image`
over them; do not attempt a single mega-call.

### Errors
`describe_image` / `describe_video` / `analyze_medical_image` **never raise** —
failures come back as `Vision bridge error: ...` strings. Both backends share the
same typed-exception contract (ConnectionError = unreachable/bad auth,
FileNotFoundError = 404/model not available, RuntimeError = other non-200/non-JSON):
- *"…not reachable…"* / *"…rejected credentials (HTTP 401/403)…"* — network issue
  or a bad/missing API key. For the **ollama** provider that's `OLLAMA_API_KEY`
  (in `.mcp.json`); for the **openai** provider it's `VISION_API_KEY` (which also
  falls back to `OPENAI_API_KEY`).
- *"model '…' not available…"* / HTTP 404 — `VISION_MODEL` isn't valid for the
  endpoint.
- *"image file not found…"* — the source path is wrong.

Do not crash; recover or surface the error to the user. The medical orchestrator
shares this never-raises invariant — per-image failures become structured
`parse_error` findings, not exceptions.

## Commands

This is a git project. Local-only SDD ledgers under `.superpowers/sdd/`
(gitignored — not in the public repo) serve as the per-phase record.

Run everything from the repo root (`cd D:\GLM_with_visual`).

```powershell
# Tests — unit tests mock the backend + HTTP, so no live backend is needed.
python -m pytest tests/ -q                 # full suite (203 tests)
python -m pytest tests/test_fundus.py -q   # one file
python -m pytest tests/test_fundus.py::test_parse_extracts_json_findings -v   # one test

# Live smoke tests — route through the same llm_client dispatcher as the MCP
# server, so they exercise whichever backend VISION_PROVIDER selects (ollama
# needs OLLAMA_API_KEY; openai needs VISION_API_KEY, see .mcp.json.openai.example).
python smoke_test.py --image samples/vision_test.png                     # general describe_image round-trip
python medical_smoke_test.py --modality chest_xray --image samples/normal_cxr_pa.jpg
python medical_smoke_test.py --modality ct_slice   --image samples/ct_slice_axial.jpg
python medical_smoke_test.py --modality fundus     --image samples/fundus_normal.jpg
python video_smoke_test.py --video samples/ui_interaction.mp4            # describe_video round-trip (n_frames sampled -> one narrative)

# Batch runner (dataset-scale medical runs through the SAME adapters)
python -m batch_runner --dataset manifest.csv --modality chest_xray --out report.jsonl --workers 4

# Run the MCP server directly (what Claude Code spawns)
python -m vision_bridge
```

**Test-running gotcha:** always run `pytest` from the repo root. The
`[tool.pytest.ini_options]` block in `pyproject.toml` sets
`testpaths=["tests"]` so a bare `pytest` from root collects only `tests/`.

**Samples:** Use `samples/vision_test.png` for the general smoke test. The
medical samples (`normal_cxr_pa.jpg`, `ct_slice_axial.jpg`,
`fundus_normal.jpg`) are all real CC0 images. `samples/ui_interaction.mp4` is a
synthetic screen recording (status `Ready→Uploading→Done`, filling progress bar,
Submit button, moving cursor) generated by `python tools/make_sample_video.py`
for the `describe_video` / `video_smoke_test.py` round-trip.

## Architecture

Three layers, all delegating to the same vision-capable LLM through a
provider-agnostic dispatcher:

```
describe_image / describe_clipboard_image / analyze_medical_image  (MCP tools)
        │                                       │
   vision_bridge/server.py                 medical/orchestrator.py
        │                                       │
        └────────────► llm_client.describe_images ◄──────────┐
                          │  reads config.VISION_PROVIDER:    │
                          │    ollama -> ollama_client         │
                          │             POST {OLLAMA_URL}/api/chat
                          │    openai -> openai_client        │
                          │             POST {VISION_BASE_URL}/chat/completions
                          ▼                                      │
                     vision LLM (qwen3.5 / gpt-4o / Claude / ...)  │
                                                                 │
   batch_runner/cli.py ──► medical/adapter.get_adapter(modality) ┘
                          (same adapters, same flow as the MCP tool)
```

`llm_client` is the provider dispatcher: it reads `config.VISION_PROVIDER` at
call time (default `ollama`, back-compat) and routes to `ollama_client`
(native `/api/chat`, images as base64 strings) or `openai_client`
(OpenAI-compatible `/chat/completions`, images as `data:` URI content blocks).
Both clients share the same typed-exception contract. `ollama_client.py` is
untouched — existing Ollama-only code paths and tests keep working.

### `vision_bridge/` — the MCP server
Registers four tools (stdio): `describe_image`, `describe_video`
(sampled-frame narrative of a UI-interaction video), `describe_clipboard_image`
(clipboard), and `analyze_medical_image` (medical). `image_io.resolve(source)`
turns a file path/URL/base64 into `(bytes, mime)`; `llm_client.describe(...)`
and `describe_images(...)` dispatch to the configured backend. Config is
env-driven via `.mcp.json` → `vision_bridge/config.py`.
`describe_images` (plural) is the underlying call; `describe_image` (singular)
preserves the single-image contract.

### `medical/` — modality-aware medical assistant (research/education only)
A **general VLM is NOT validated for medicine.** Every medical output carries
the structural banner `UNVALIDATED — research/education only — NOT for
diagnosis or patient care.` (single-sourced in `medical/safety.py`). Diagnosis-
seeking questions are rewritten to observational language by
`safety.refuse_or_rewrite`.

**The linchpin is the `ModalityAdapter` Protocol** (`medical/adapter.py`):
`preprocess(image_bytes) -> list[ImageInput]` → `prompt(question) -> str` →
`parse(vlm_text) -> StructuredFindings`. Adapters self-register via
`register(name, adapter)` at import; `medical/adapters/__init__.py` imports
each adapter module so registration fires on package import. **Adding a modality
= a new adapter file + one import line in `__init__.py`** — the MCP tool and
batch runner resolve it by name with zero consumer changes (`get_adapter(modality)`).

Adapters (all behind the same interface):
- `chest_xray` — grayscale, radiographic observations.
- `ct_slice` — grayscale 2D CT slice (volume windowing is a future v2; v1 treats
  input as an already-rendered 2D image).
- `fundus` — RGB retinal fundus (color is retained; no CLAHE in v1).

`medical/adapters/_common.py` holds the shared `resize_long_edge` (no-upscale)
and `parse_findings_json` (never raises; valid `[]` = empty result, NOT an error;
`SAFETY_BANNER` always stamped) used by all three adapters. New 2D adapters
should reuse these helpers rather than duplicating the parse/resize logic.

`medical/schema.py` defines `StructuredFindings { modality, adapter, findings:
[Finding{name, location, observation, confidence_note, differential}],
free_text_report, safety_banner, parse_error }`. `medical/report.py` renders
the human-readable report. `medical/orchestrator.py` runs the
preprocess→prompt→VLM→parse flow and **never raises**.

### `batch_runner/` — dataset-scale runs through the same adapters
`cli.py` reads a manifest (`image_id,path`), runs the adapter flow per image,
writes one JSON line per image to `--out`, resumable by `image_id`. Per-image
errors become JSONL records with exit 0 (never fatal). `--workers N>1` uses a
ThreadPoolExecutor; exit codes: 0 success, 2 config/manifest (exit 3 is
intentionally unused — the orchestrator never raises).

### Never-raises invariant
Across the MCP tools, the orchestrator, and the batch runner, failures are
caught and surfaced as structured error records / `Vision bridge error:`
strings — never propagated as exceptions. Preserve this when adding code: wrap
new fallible paths and return error records instead of raising.

## Configuration

All settings are env vars set in `.mcp.json`'s `env` block (injected by Claude
Code at spawn). Edit `.mcp.json` to change the model/key; do not commit a real
key to a public repo.

| Variable | Default | Purpose |
|---|---|---|
| `OLLAMA_URL` | `https://ollama.com` | Ollama endpoint — `http://localhost:11434` for local |
| `OLLAMA_API_KEY` | *(empty)* | Bearer key for Ollama Cloud (ignored for local) |
| `VISION_MODEL` | `qwen3.5:397b` | Vision model tag |
| `VISION_MAX_TOKENS` | `1024` | Max tokens for a description |
| `MEDICAL_MAX_TOKENS` | `2048` | Max tokens for a medical report |
| `VISION_TIMEOUT` | `120` | Seconds — URL download + Ollama call |
| `VISION_MAX_IMAGE_BYTES` | `15728640` | Hard cap on input image size |

See `README.md` for install/publish flows and the full tool reference.

## Design/plan records

Per-phase design specs and implementation plans live in `docs/superpowers/`.
Per-phase SDD ledgers + task reports live in `.superpowers/sdd/<phase>/`. Both
are local-only (gitignored — not in the public repo) and serve as the per-phase
record — read them before extending a phase.