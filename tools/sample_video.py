"""Extract N evenly-spaced frames from a video into a directory; print paths.

GLM 5.2 cannot see video. This utility dumps a few representative frames to
PNG so GLM can call `describe_image` on each. Never raises.

  - success  -> one absolute path per line on stdout (frame order), exit 0
  - warning  -> "sample_video warning: ..." on stderr (a frame was skipped)
  - error    -> "sample_video error: <type>: <message>" on stdout, exit 2

Requires opencv-python (cv2).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

try:
    import cv2
except ImportError as _exc:  # opencv is an optional extra (glm-vision-bridge[video])
    cv2 = None
    _CV2_IMPORT_ERROR: Exception | None = _exc
else:
    _CV2_IMPORT_ERROR = None


def _evenly_spaced_indices(total: int, n: int) -> list[int]:
    """Pick n evenly-spaced frame indices in [0, total-1]; clamp n to total."""
    if total <= 0:
        return []
    n = max(1, min(n, total))
    if n == 1:
        return [0]
    return [round(i * (total - 1) / (n - 1)) for i in range(n)]


def extract_frames(
    video_path: str, n: int, out: str | os.PathLike = "inbox"
) -> list[str]:
    """Extract n evenly-spaced frames; return the saved absolute paths.

    Raises RuntimeError if the video can't be opened or yields zero saved
    frames. Per-frame read failures are skipped (not raised).
    """
    if cv2 is None:
        raise RuntimeError(
            "opencv-python is not installed; install it with "
            "'pip install glm-vision-bridge[video]'"
        )
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"could not open video: {video_path}")
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    skipped: list[int] = []
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if total <= 0:
            raise RuntimeError(f"video has 0 frames: {video_path}")
        for sample_i, frame_idx in enumerate(_evenly_spaced_indices(total, n)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                skipped.append(frame_idx)
                continue
            tsec = (frame_idx / fps) if fps > 0 else 0.0
            name = f"frame-{sample_i:02d}-{tsec:.2f}s.png"
            path = out_dir / name
            cv2.imwrite(str(path), frame)
            saved.append(str(path.resolve()))
    finally:
        cap.release()
    for idx in skipped:
        print(
            f"sample_video warning: skipped unreadable frame at index {idx}",
            file=sys.stderr,
        )
    if not saved:
        raise RuntimeError(f"no frames could be read from: {video_path}")
    return saved


def extract_frames_bytes(video_path: str, n: int) -> list[bytes]:
    """Extract n evenly-spaced frames as in-memory PNG bytes (no disk I/O).

    Same sampling and error contract as `extract_frames`, but returns the
    encoded PNG bytes directly instead of writing files — used by the
    `describe_video` MCP tool so it can base64-encode frames for one Ollama
    `describe_images` call without touching disk.

    Raises RuntimeError if opencv is missing, the video can't be opened, the
    video has 0 frames, or no frame could be read. Per-frame read failures are
    skipped (not raised) unless none succeed.
    """
    if cv2 is None:
        raise RuntimeError(
            "opencv-python is not installed; install it with "
            "'pip install glm-vision-bridge[video]'"
        )
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"could not open video: {video_path}")
    frames: list[bytes] = []
    skipped: list[int] = []
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            raise RuntimeError(f"video has 0 frames: {video_path}")
        for frame_idx in _evenly_spaced_indices(total, n):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                skipped.append(frame_idx)
                continue
            ok, buf = cv2.imencode(".png", frame)
            if not ok:
                skipped.append(frame_idx)
                continue
            frames.append(bytes(buf))
    finally:
        cap.release()
    if not frames:
        raise RuntimeError(f"no frames could be read from: {video_path}")
    return frames


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract evenly-spaced frames from a video; print saved paths."
    )
    parser.add_argument("video", help="path to the video file")
    parser.add_argument("--n", type=int, default=8, help="number of frames (default 8)")
    parser.add_argument("--out", default="inbox", help="output directory (default inbox)")
    args = parser.parse_args(argv)
    try:
        paths = extract_frames(args.video, args.n, args.out)
    except Exception as e:  # noqa: BLE001 - CLI must never crash
        print(f"sample_video error: {type(e).__name__}: {e}")
        return 2
    for p in paths:
        print(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())