"""The MCP server: exposes one tool, `describe_image`, to GLM 5.2.

GLM is a text model and cannot see images. When a task involves an image
(file path, URL, or base64), GLM calls `describe_image`; the tool routes the
image to a Qwen2.5-VL model on Ollama and returns the description as text.
GLM then continues coding from that text.

Design rule: the tool NEVER raises. Every failure becomes a human-readable
error string so GLM's agent loop keeps running and can decide to retry,
ask the user, or proceed without vision. (Logging goes to stderr only —
stdout is reserved for the MCP protocol.)
"""

from __future__ import annotations

import base64
import io
import sys

from PIL import Image, ImageGrab

from mcp.server.fastmcp import FastMCP

from . import config, image_io, ollama_client
from tools import sample_video
from medical import adapter as medical_adapter
from medical import orchestrator as medical_orchestrator
from medical import report as medical_report
from medical.safety import SAFETY_BANNER as _MEDICAL_BANNER

mcp = FastMCP("glm-vision-bridge")


def _log(msg: str) -> None:
    # MCP speaks over stdout; only stderr is safe for our own logging.
    print(f"[vision-bridge] {msg}", file=sys.stderr, flush=True)


def _resolve_image_bytes(source: str) -> bytes | str:
    """Resolve an image source to bytes, or return a ``Vision bridge error:`` string.

    Encapsulates the resolve + size-cap logic shared by ``describe_image`` and
    ``analyze_medical_image`` so the two tools don't drift apart. Never raises.
    Returns the raw image bytes on success, or a human-readable error string
    (starting with ``"Vision bridge error:"``) on failure.
    """
    try:
        data, _mime = image_io.resolve(
            source, timeout=30.0, max_bytes=config.MAX_IMAGE_BYTES
        )
    except FileNotFoundError as e:
        return f"Vision bridge error: {e}"
    except (ValueError, ConnectionError) as e:
        return f"Vision bridge error: {e}"

    if len(data) > config.MAX_IMAGE_BYTES:
        return (
            f"Vision bridge error: image is too large ({len(data)} bytes); "
            f"max is {config.MAX_IMAGE_BYTES} bytes. Resize and retry."
        )
    return data


def _medical_error(msg: str) -> str:
    """An error string for the medical tool that still carries the safety banner.

    The medical bridge's rule is that *every* output carries the UNVALIDATED
    banner — including pre-pipeline failures (bad source, unknown modality) that
    never reach the orchestrator (which already stamps the banner on its own
    error findings). This keeps that guarantee uniform across all error paths.
    """
    return f"Vision bridge error: {msg}\n{_MEDICAL_BANNER}"


@mcp.tool()
def describe_image(
    source: str,
    question: str = config.DEFAULT_QUESTION,
    max_tokens: int = config.DEFAULT_MAX_TOKENS,
) -> str:
    """Describe an image by delegating to a Qwen2.5-VL vision model on Ollama.

    Use this whenever you (a text model) encounter an image you cannot see and
    need its contents to continue a coding task — a UI mockup to recreate, a
    chart to extract data from, a screenshot to understand, etc.

    Args:
        source: The image, as a local file path, an http(s) URL, or a base64
            string / data-URI.
        question: What to ask the vision model about the image. Tailor this to
            what you need (e.g. "Describe the UI layout and text so I can rebuild
            it in React" or "Extract the numbers from this chart as JSON").
        max_tokens: Maximum tokens the vision model may spend on its answer.

    Returns:
        The vision model's text description, or a readable error string starting
        with "Vision bridge error:" if something went wrong.
    """
    # 1. Resolve the source to image bytes (resolve + size cap, never raises).
    resolved = _resolve_image_bytes(source)
    if isinstance(resolved, str):
        return resolved
    data = resolved

    # 2. Encode and ask Qwen-VL.
    image_b64 = base64.b64encode(data).decode("ascii")
    try:
        result = ollama_client.describe(
            image_b64,
            question,
            ollama_url=config.OLLAMA_URL,
            model=config.VISION_MODEL,
            api_key=config.OLLAMA_API_KEY,
            max_tokens=max_tokens,
            timeout=config.TIMEOUT,
        )
    except FileNotFoundError as e:
        return f"Vision bridge error: {e}"
    except ConnectionError as e:
        return f"Vision bridge error: {e}"
    except Exception as e:  # noqa: BLE001 - tool must never throw
        _log(f"unexpected error: {type(e).__name__}: {e}")
        return f"Vision bridge error: {type(e).__name__}: {e}"

    return result if result else ""


@mcp.tool()
def describe_video(
    source: str,
    question: str = config.DEFAULT_VIDEO_QUESTION,
    n_frames: int = 8,
    max_tokens: int = config.DEFAULT_MAX_TOKENS,
) -> str:
    """Describe a video of UI interaction as a continuous, time-ordered narrative.

    Use this when a task involves a screen recording / UI-interaction video that
    you (a text model) cannot watch. The tool samples `n_frames` evenly-spaced
    frames from the video, sends them to a Qwen2.5-VL vision model on Ollama in
    a single call with a sequence-aware prompt, and returns one narrative of the
    interaction (screens, UI elements, user actions, interface responses across
    frames) so you can infer the flow and start coding from it.

    Args:
        source: Path to a local video file (e.g. .mp4). URL sources are not
            supported in v1.
        question: What to ask the vision model. Defaults to a sequence-aware
            UI-interaction prompt; override for a different framing.
        n_frames: Number of evenly-spaced frames to sample (default 8). Clamped
            to [1, VIDEO_MAX_FRAMES]; more frames = better temporal coverage but
            a heavier Ollama payload.
        max_tokens: Maximum tokens the vision model may spend on its answer.

    Returns:
        The vision model's narrative description, or a readable error string
        starting with "Vision bridge error:" if something went wrong (file
        missing, opencv not installed, video unreadable, Ollama error).
    """
    # 1. Clamp the frame count into the valid range.
    n = max(1, min(n_frames, config.VIDEO_MAX_FRAMES))

    # 2. Extract frames as in-memory PNG bytes (cv2; never writes to disk).
    try:
        frame_bytes = sample_video.extract_frames_bytes(source, n)
    except FileNotFoundError as e:
        return f"Vision bridge error: {e}"
    except Exception as e:  # noqa: BLE001 - tool must never throw
        _log(f"video frame extraction error: {type(e).__name__}: {e}")
        return f"Vision bridge error: {type(e).__name__}: {e}"

    # 3. Base64-encode each frame and ask Qwen-VL about them in ONE call so the
    #    model can reason across frames (order, motion, state changes).
    images = [base64.b64encode(f).decode("ascii") for f in frame_bytes]
    try:
        result = ollama_client.describe_images(
            images, question,
            ollama_url=config.OLLAMA_URL,
            model=config.VISION_MODEL,
            api_key=config.OLLAMA_API_KEY,
            max_tokens=max_tokens,
            timeout=config.TIMEOUT,
        )
    except FileNotFoundError as e:
        return f"Vision bridge error: {e}"
    except ConnectionError as e:
        return f"Vision bridge error: {e}"
    except Exception as e:  # noqa: BLE001 - tool must never throw
        _log(f"video describe error: {type(e).__name__}: {e}")
        return f"Vision bridge error: {type(e).__name__}: {e}"

    return result if result else ""


@mcp.tool()
def describe_clipboard_image(
    question: str = config.DEFAULT_QUESTION,
    max_tokens: int = config.DEFAULT_MAX_TOKENS,
) -> str:
    """Describe the image currently on the OS clipboard by delegating to a
    Qwen2.5-VL vision model on Ollama.

    Use this when the user has snipped/copied an image to the clipboard
    (e.g. Win+Shift+S on Windows) and you need to see it — it avoids the
    file-saving step of `describe_image` + `tools/clip.py`. If the clipboard
    holds no image (text, files, or empty), returns a Vision bridge error.

    Args:
        question: What to ask the vision model about the image. Tailor this to
            what you need (e.g. "Describe the UI layout and text" or "Read all
            text in this screenshot.").
        max_tokens: Maximum tokens the vision model may spend on its answer.

    Returns:
        The vision model's text description, or a readable error string
        starting with "Vision bridge error:" if something went wrong (no image
        on clipboard, clipboard unreadable, image too large, Ollama error).
    """
    # 1. Read the clipboard image.
    try:
        img = ImageGrab.grabclipboard()
    except Exception as e:  # noqa: BLE001 - tool must never throw
        _log(f"clipboard read error: {type(e).__name__}: {e}")
        return (
            f"Vision bridge error: could not read clipboard: "
            f"{type(e).__name__}: {e}"
        )
    if not isinstance(img, Image.Image):
        return (
            "Vision bridge error: no image on clipboard (clipboard holds text, "
            "files, or is empty). Snip/copy an image (e.g. Win+Shift+S) and "
            "retry, or save the image to a file and use describe_image."
        )

    # 2. Encode to PNG and enforce the size cap.
    buf = io.BytesIO()
    try:
        img.save(buf, "PNG")
    except Exception as e:  # noqa: BLE001 - tool must never throw
        return (
            f"Vision bridge error: could not encode clipboard image: "
            f"{type(e).__name__}: {e}"
        )
    data = buf.getvalue()
    if len(data) > config.MAX_IMAGE_BYTES:
        return (
            f"Vision bridge error: clipboard image is too large ({len(data)} bytes); "
            f"max is {config.MAX_IMAGE_BYTES} bytes. Snip a smaller region and retry, "
            f"or save to a file and use describe_image."
        )

    # 3. Encode and ask Qwen-VL.
    image_b64 = base64.b64encode(data).decode("ascii")
    try:
        result = ollama_client.describe(
            image_b64,
            question,
            ollama_url=config.OLLAMA_URL,
            model=config.VISION_MODEL,
            api_key=config.OLLAMA_API_KEY,
            max_tokens=max_tokens,
            timeout=config.TIMEOUT,
        )
    except FileNotFoundError as e:
        return f"Vision bridge error: {e}"
    except ConnectionError as e:
        return f"Vision bridge error: {e}"
    except Exception as e:  # noqa: BLE001 - tool must never throw
        _log(f"clipboard describe error: {type(e).__name__}: {e}")
        return f"Vision bridge error: {type(e).__name__}: {e}"

    return result if result else ""


@mcp.tool()
def analyze_medical_image(
    source: str,
    modality: str = "chest_xray",
    question: str | None = None,
    max_tokens: int = config.MEDICAL_MAX_TOKENS,
) -> str:
    """Analyze a MEDICAL image via a modality-aware adapter (research/education only).

    WARNING: the vision model is NOT validated for medicine. Output carries an
    UNVALIDATED banner and must NEVER be used for diagnosis or patient care.

    Args:
        source: The image, as a local file path, an http(s) URL, or base64 / data-URI.
        modality: Which adapter to use. Phase 1 ships "chest_xray".
        question: Optional observational question. Diagnosis-seeking questions are
            automatically rewritten to observational language.
        max_tokens: Max tokens for the report.

    Returns:
        A JSON string of structured findings (always includes the safety banner),
        or a readable error string starting with "Vision bridge error:".
    """
    try:
        adapter = medical_adapter.get_adapter(modality)
    except Exception as e:  # noqa: BLE001 - UnknownModalityError is a KeyError subclass
        return _medical_error(f"unknown modality '{modality}': {e}")

    # Resolve + size cap (never raises); stamp the banner on any failure so the
    # medical tool's every-output-carries-the-banner guarantee holds even here.
    resolved = _resolve_image_bytes(source)
    if isinstance(resolved, str):
        return f"{resolved}\n{_MEDICAL_BANNER}"
    data = resolved

    try:
        findings = medical_orchestrator.run_adapter(
            adapter, data, question,
            ollama_url=config.OLLAMA_URL,
            model=config.VISION_MODEL,
            api_key=config.OLLAMA_API_KEY,
            max_tokens=max_tokens,
            timeout=config.TIMEOUT,
        )
    except Exception as e:  # noqa: BLE001 - tool must never throw
        _log(f"medical orchestrator error: {type(e).__name__}: {e}")
        return _medical_error(f"{type(e).__name__}: {e}")

    try:
        return medical_report.build(findings)
    except Exception as e:  # noqa: BLE001 - tool must never throw
        _log(f"medical report build error: {type(e).__name__}: {e}")
        return _medical_error(f"failed to build report: {type(e).__name__}: {e}")


def main() -> None:
    """Run the MCP server over stdio (the default transport)."""
    mcp.run()


if __name__ == "__main__":
    main()