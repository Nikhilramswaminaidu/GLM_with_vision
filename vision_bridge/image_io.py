"""Resolve an image *source* into raw bytes + a mime type.

A source can be one of three things, auto-detected in this priority order:

  1. an `http(s)://` URL  -> downloaded (with a size cap)
  2. a `data:` URI        -> decoded
  3. an existing local file path -> read from disk
  4. otherwise            -> attempted as raw base64; if that fails we report a
                            file-not-found error (a missing path is by far the
                            most common cause)

This module raises plain exceptions (FileNotFoundError / ValueError /
ConnectionError). The MCP tool layer converts those into readable error
strings so GLM's agent loop never crashes on a bad image.
"""

from __future__ import annotations

import base64
import binascii
import os
from pathlib import Path

import requests

_DATA_URI_PREFIX = "data:"


def _mime_from_magic(data: bytes) -> str:
    """Sniff the image format from leading bytes."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp"
    if data.startswith(b"GIF87a") or data.startswith(b"GIF89a"):
        return "image/gif"
    # Fall back to PNG; Ollama accepts the bytes regardless of the declared type.
    return "image/png"


def _mime_from_data_uri_header(header: str) -> str:
    """`data:image/png;base64` -> `image/png`."""
    if header.startswith(_DATA_URI_PREFIX):
        rest = header[len(_DATA_URI_PREFIX):]
        mime = rest.split(";", 1)[0]
        return mime or "image/png"
    return "image/png"


def _from_file(path: str) -> tuple[bytes, str]:
    p = Path(path)
    if not p.exists() or not p.is_file():
        raise FileNotFoundError(f"image file not found: {path}")
    data = p.read_bytes()
    if not data:
        raise ValueError(f"image file is empty: {path}")
    return data, _mime_from_magic(data)


def _from_base64(source: str) -> tuple[bytes, str]:
    if source.startswith(_DATA_URI_PREFIX):
        header, _, payload = source.partition(",")
        if not payload:
            raise ValueError("data-URI has no base64 payload")
        return base64.b64decode(payload), _mime_from_data_uri_header(header)
    try:
        raw = base64.b64decode(source, validate=True)
    except (binascii.Error, ValueError) as e:
        raise FileNotFoundError(f"image file not found: {source}") from e
    if not raw:
        raise ValueError("decoded base64 image is empty")
    return raw, _mime_from_magic(raw)


def _from_url(url: str, *, timeout: float, max_bytes: int) -> tuple[bytes, str]:
    try:
        resp = requests.get(url, timeout=timeout, stream=True, allow_redirects=True)
        resp.raise_for_status()
    except requests.RequestException as e:
        raise ConnectionError(f"could not download image from {url}: {e}") from e

    chunks: list[bytes] = []
    total = 0
    try:
        for chunk in resp.iter_content(chunk_size=8192):
            if not chunk:
                continue
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(
                    f"image from {url} exceeds max size of {max_bytes} bytes"
                )
            chunks.append(chunk)
    finally:
        resp.close()

    data = b"".join(chunks)
    if not data:
        raise ValueError(f"image downloaded from {url} is empty")

    declared = resp.headers.get("Content-Type", "").split(";")[0].strip().lower()
    mime = declared if declared.startswith("image/") else _mime_from_magic(data)
    return data, mime


def resolve(
    source: str,
    *,
    timeout: float = 30.0,
    max_bytes: int = 15 * 1024 * 1024,
) -> tuple[bytes, str]:
    """Resolve `source` to (image_bytes, mime_type).

    Raises FileNotFoundError / ValueError / ConnectionError on failure.
    """
    s = (source or "").strip()
    if not s:
        raise ValueError("empty image source")

    if s.startswith("http://") or s.startswith("https://"):
        return _from_url(s, timeout=timeout, max_bytes=max_bytes)
    if s.startswith(_DATA_URI_PREFIX):
        return _from_base64(s)
    if os.path.exists(s):
        return _from_file(s)
    # Last resort: treat as raw base64 (a non-existent path fails here too).
    return _from_base64(s)