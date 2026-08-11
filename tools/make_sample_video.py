#!/usr/bin/env python
"""Render a small synthetic UI-interaction screen recording for testing.

GLM 5.2 cannot see video, and `describe_video` had no sample to live-verify
against. This utility draws a fake app window — a status label that progresses
``Ready -> Uploading -> Done``, a progress bar that fills, a ``Submit`` button,
and a cursor that moves to and "clicks" the button — so the Qwen-VL model has a
real, ordered sequence of state changes to narrate across frames.

Output is an .mp4 (H.264 via cv2.VideoWriter). ASCII text only: ``cv2.putText``
renders non-ASCII glyphs as ``?``, so the label is ``Done`` (not ``Done ✓``).

Usage:
    python tools/make_sample_video.py                      # -> samples/ui_interaction.mp4
    python tools/make_sample_video.py --out samples/x.mp4
    python tools/make_sample_video.py --frames 24 --fps 4

Exit codes:
    0  success — video written
    2  opencv missing or writer could not be opened
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError:  # opencv is an optional extra (glm-vision-bridge[video])
    cv2 = None  # type: ignore[assignment]

_REPO_ROOT = Path(__file__).resolve().parent.parent

# Layout (px) for a 640x480 frame.
_W, _H = 640, 480
_BG = (245, 245, 245)          # near-white window background (BGR)
_PANEL = (255, 255, 255)
_BORDER = (210, 210, 210)
_TITLE = (40, 40, 40)
_BAR_BG = (220, 220, 220)
_BAR_FG = (60, 160, 60)        # green fill
_BTN = (220, 90, 40)           # orange "Submit"
_BTN_HOT = (255, 120, 50)
_TEXT = (40, 40, 40)
_STATUS_DONE = (40, 150, 40)
_CURSOR = (30, 30, 220)         # red pointer

_FONT = cv2.FONT_HERSHEY_SIMPLEX


def _label_for(progress: float) -> tuple[str, tuple[int, int, int]]:
    """Status label + color for a given progress fraction in [0, 1]."""
    if progress < 0.15:
        return "Ready", _TEXT
    if progress < 0.90:
        return "Uploading...", _TEXT
    return "Done", _STATUS_DONE


def _draw_frame(i: int, n: int) -> "cv2.typing.MatLike":
    """Draw frame ``i`` of ``n`` as the fake app window."""
    img = np.full((_H, _W, 3), _BG, dtype=np.uint8)  # solid background
    cv2.rectangle(img, (40, 40), (_W - 40, _H - 40), _PANEL, -1)
    cv2.rectangle(img, (40, 40), (_W - 40, _H - 40), _BORDER, 1)

    # Title bar.
    img = cv2.rectangle(img, (40, 40), (_W - 40, 90), (235, 235, 235), -1)
    cv2.putText(img, "Upload Form", (60, 75), _FONT, 0.7, _TITLE, 2)

    # Status label + progress bar.
    progress = i / max(1, n - 1)
    label, label_color = _label_for(progress)
    cv2.putText(img, f"Status: {label}", (60, 150), _FONT, 0.7, label_color, 2)

    bar_x, bar_y, bar_w, bar_h = 60, 180, 520, 28
    img = cv2.rectangle(img, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), _BAR_BG, -1)
    fill_w = int(bar_w * progress)
    if fill_w > 0:
        img = cv2.rectangle(img, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), _BAR_FG, -1)
    cv2.putText(img, f"{int(progress * 100)}%", (bar_x + bar_w + 12, bar_y + 22),
                _FONT, 0.6, _TEXT, 2)

    # Submit button (hot when the cursor is over it).
    btn_x, btn_y, btn_w, btn_h = 250, 320, 140, 50
    cursor_near_btn = 0.55 <= progress <= 0.70
    color = _BTN_HOT if cursor_near_btn else _BTN
    img = cv2.rectangle(img, (btn_x, btn_y), (btn_x + btn_w, btn_y + btn_h), color, -1)
    cv2.putText(img, "Submit", (btn_x + 28, btn_y + 34), _FONT, 0.7, (255, 255, 255), 2)

    # Cursor moves left-to-right, lands on the button around the middle.
    cursor_x = int(40 + (progress * (_W - 80)))
    cursor_y = 340 + (12 if 0.55 <= progress <= 0.70 else 0)
    cv2.circle(img, (cursor_x, cursor_y), 8, _CURSOR, -1)

    return img


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Render a synthetic UI-interaction screen recording (mp4)."
    )
    parser.add_argument("--out", default="samples/ui_interaction.mp4",
                        help="Output video path (default: samples/ui_interaction.mp4).")
    parser.add_argument("--frames", type=int, default=24, help="Number of frames (default 24).")
    parser.add_argument("--fps", type=int, default=4, help="Frames per second (default 4).")
    args = parser.parse_args(argv)

    if cv2 is None:
        print("make_sample_video error: opencv-python is not installed; "
              "install it with 'pip install glm-vision-bridge[video]'")
        return 2

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = _REPO_ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, args.fps, (_W, _H))
    if not writer.isOpened():
        print(f"make_sample_video error: could not open VideoWriter for {out_path}")
        return 2

    try:
        for i in range(args.frames):
            writer.write(_draw_frame(i, args.frames))
    finally:
        writer.release()

    print(f"make_sample_video: wrote {args.frames} frames -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())