"""Save the image currently on the OS clipboard to a file; print its path.

GLM 5.2 cannot see images pasted into the Claude Code chat (it only sees a
placeholder). This one-shot utility bridges that gap on Windows/macOS: the
user snips/copies an image to the clipboard (e.g. Win+Shift+S), runs this
script, and GLM then calls `describe_image` on the printed path.

Never raises. Outcomes are reported on stdout + the exit code:
  - success  -> absolute path of the saved PNG printed, exit 0
  - no image -> "no image on clipboard" printed, exit 1
  - error    -> "clip error: <type>: <message>" printed, exit 2

PIL.ImageGrab.grabclipboard() is Windows/macOS only; on a headless/unsupported
system grabclipboard raises, which is caught and reported (exit 2).
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageGrab


def save_clipboard_image(out: str | os.PathLike = "inbox") -> str | None:
    """Save the clipboard image to `<out>/clip-<timestamp>.png`.

    Returns the absolute path of the saved file, or None if the clipboard
    holds no image. Raises only if ImageGrab itself raises (main() handles).
    """
    img = ImageGrab.grabclipboard()
    if not isinstance(img, Image.Image):
        return None
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = datetime.now().strftime("clip-%Y%m%d-%H%M%S-%f") + ".png"
    path = out_dir / name
    img.save(path, "PNG")
    return str(path.resolve())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Save the clipboard image to a file and print its path."
    )
    parser.add_argument("--out", default="inbox", help="output directory (default: inbox)")
    args = parser.parse_args(argv)
    try:
        path = save_clipboard_image(args.out)
    except Exception as e:  # noqa: BLE001 - CLI must never crash
        print(f"clip error: {type(e).__name__}: {e}")
        return 2
    if path is None:
        print("no image on clipboard")
        return 1
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())