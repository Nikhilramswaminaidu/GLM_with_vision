"""Runtime configuration for the vision bridge.

Everything is driven by environment variables (which Claude Code injects via
the `env` block in `.mcp.json`), so you can change the model or endpoint without
touching code.
"""

import os

# Where Ollama is listening. Default is Ollama Cloud (https://ollama.com);
# set OLLAMA_URL=http://localhost:11434 to use a local `ollama serve` instead.
OLLAMA_URL: str = os.environ.get("OLLAMA_URL", "https://ollama.com")

# Bearer key for Ollama Cloud (https://ollama.com/settings/keys). Required for
# the cloud endpoint; ignored for a local Ollama (which needs no auth).
OLLAMA_API_KEY: str = os.environ.get("OLLAMA_API_KEY", "")

# --- Provider selection (multi-provider support) ---
# Which backend the llm_client dispatcher routes to. "ollama" (default) keeps
# the original behavior reading OLLAMA_URL/OLLAMA_API_KEY below, so an existing
# .mcp.json keeps working with no changes. "openai" routes to an
# OpenAI-compatible /v1/chat/completions endpoint reading VISION_BASE_URL +
# VISION_API_KEY (covers OpenAI, OpenRouter, Together, Groq, Mistral, Azure
# OpenAI, and local Ollama/vLLM/LM Studio OpenAI-compat endpoints).
VISION_PROVIDER: str = os.environ.get("VISION_PROVIDER", "ollama")

# Base URL for the OpenAI-compatible provider. Defaults to OpenAI's endpoint so
# a plain OpenAI key just works; override for OpenRouter
# (https://openrouter.ai/api/v1), Together, Groq, Azure, or a local
# OpenAI-compatible server. Trailing slash is stripped by the client.
VISION_BASE_URL: str = os.environ.get("VISION_BASE_URL", "https://api.openai.com/v1")

# API key for the OpenAI-compatible provider. Falls back to OPENAI_API_KEY so a
# user who already has that in their environment gets it for free. Ignored when
# VISION_PROVIDER=ollama (which uses OLLAMA_API_KEY above).
VISION_API_KEY: str = (
    os.environ.get("VISION_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
)

# The vision model to delegate to. Default is qwen3.5:397b (a Qwen model with
# vision on Ollama Cloud). Other vision-capable cloud tags: kimi-k2.7-code,
# mistral-large-3:675b, gemma4:31b, minimax-m3. For a local ollama serve, use
# "qwen2.5vl:7b" (pull it first).
VISION_MODEL: str = os.environ.get("VISION_MODEL", "qwen3.5:397b")

# What we ask Qwen-VL when the caller doesn't pass an explicit question.
DEFAULT_QUESTION: str = os.environ.get(
    "VISION_DEFAULT_QUESTION",
    "Describe this image in detail for a coding task. Include any text, "
    "layout, colors, UI elements, and data visible.",
)

# How many tokens Qwen-VL may spend on its answer.
DEFAULT_MAX_TOKENS: int = int(os.environ.get("VISION_MAX_TOKENS", "1024"))

# Per-call timeout (seconds) for both the URL download and the Ollama request.
TIMEOUT: float = float(os.environ.get("VISION_TIMEOUT", "120"))

# Hard cap on input image size so we don't accidentally slurp a giant file.
# We do NOT pre-resize — Qwen2.5-VL uses native resolution and resizing degrades
# accuracy — we just refuse images above this limit.
MAX_IMAGE_BYTES: int = int(os.environ.get("VISION_MAX_IMAGE_BYTES", str(15 * 1024 * 1024)))

# Max tokens for a medical imaging report (a structured report is longer than a
# one-line image description). Override with MEDICAL_MAX_TOKENS if needed.
MEDICAL_MAX_TOKENS: int = int(os.environ.get("MEDICAL_MAX_TOKENS", "2048"))

# Default question for the `describe_video` tool. The frames are sampled in
# order from a UI-interaction recording, so the prompt frames the VLM to read
# them as a time-ordered sequence and produce one continuous narrative a
# developer can rebuild the flow from. The number of frames is interpolated in
# at call time, so the prompt below is the leading text; the tool appends the
# count + ordering note.
DEFAULT_VIDEO_QUESTION: str = os.environ.get(
    "VISION_DEFAULT_VIDEO_QUESTION",
    "You are shown frames sampled in order from a video recording of a user "
    "interacting with a user interface. Frame 1 is the earliest, the last "
    "frame is the latest. Describe the interaction as a continuous narrative: "
    "the screens/states that appear, the UI elements visible (buttons, fields, "
    "menus, text labels), what the user does (clicks, typing, navigation), and "
    "how the interface responds across frames. Be concrete about layout and "
    "text so a developer could rebuild the flow. Order your description by "
    "frame sequence.",
)

# Cap on how many frames `describe_video` will sample in one call. More frames
# = better temporal coverage but a heavier (and costlier) Ollama payload. The
# caller's `n_frames` is clamped to [1, VIDEO_MAX_FRAMES].
VIDEO_MAX_FRAMES: int = int(os.environ.get("VISION_VIDEO_MAX_FRAMES", "12"))