import re

import cv2
import numpy as np
import pytest

import tools.sample_video as sv


def _make_video(path, frames=12, fps=10, size=(32, 32)):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, size, isColor=True)
    assert writer.isOpened(), "VideoWriter would not open"
    for i in range(frames):
        shade = (i * 20) % 256
        frame = np.full((size[1], size[0], 3), shade, dtype=np.uint8)
        writer.write(frame)
    writer.release()


def test_evenly_spaced_indices_basic():
    assert sv._evenly_spaced_indices(12, 4) == [0, 4, 7, 11]


def test_evenly_spaced_indices_clamps_to_total():
    assert sv._evenly_spaced_indices(3, 10) == [0, 1, 2]


def test_evenly_spaced_indices_single():
    assert sv._evenly_spaced_indices(5, 1) == [0]


def test_evenly_spaced_indices_zero_total():
    assert sv._evenly_spaced_indices(0, 4) == []


def test_extracts_n_frames(tmp_path, capsys):
    video = tmp_path / "v.mp4"
    _make_video(video, frames=12, fps=10)
    out_dir = tmp_path / "frames"
    code = sv.main([str(video), "--n", "4", "--out", str(out_dir)])
    out = capsys.readouterr().out.strip().splitlines()
    assert code == 0
    files = sorted(out_dir.glob("frame-*.png"), key=lambda p: p.name)
    assert len(files) == 4
    assert len(out) == 4
    for f, line in zip(files, out):
        assert line == str(f.resolve())
        assert re.match(r"frame-\d{2}-\d+\.\d{2}s\.png", f.name)


def test_n_clamped_to_frame_count(tmp_path, capsys):
    video = tmp_path / "v.mp4"
    _make_video(video, frames=12, fps=10)
    out_dir = tmp_path / "frames"
    code = sv.main([str(video), "--n", "20", "--out", str(out_dir)])
    out = capsys.readouterr().out.strip().splitlines()
    assert code == 0
    files = list(out_dir.glob("frame-*.png"))
    assert len(files) == 12
    assert len(out) == 12


def test_missing_file(tmp_path, capsys):
    code = sv.main([str(tmp_path / "nope.mp4"), "--n", "4", "--out", str(tmp_path)])
    out = capsys.readouterr().out.strip()
    assert code == 2
    assert out.startswith("sample_video error: ")


def test_zero_frames_error(tmp_path, capsys):
    # An empty non-video file: VideoCapture reports 0 frames.
    bad = tmp_path / "not-a-video.txt"
    bad.write_text("hello")
    code = sv.main([str(bad), "--n", "4", "--out", str(tmp_path)])
    out = capsys.readouterr().out.strip()
    assert code == 2
    assert out.startswith("sample_video error: ")


# --- extract_frames_bytes: in-memory frame extraction (no disk) -----------

_PNG_SIG = b"\x89PNG\r\n\x1a\n"


def test_extract_frames_bytes_returns_n_png_bytes(tmp_path):
    video = tmp_path / "v.mp4"
    _make_video(video, frames=12, fps=10)
    frames = sv.extract_frames_bytes(str(video), 4)
    assert len(frames) == 4
    for f in frames:
        assert isinstance(f, bytes)
        assert f.startswith(_PNG_SIG)  # valid PNG
        assert len(f) > len(_PNG_SIG)   # non-empty payload


def test_extract_frames_bytes_clamps_n_to_frame_count(tmp_path):
    video = tmp_path / "v.mp4"
    _make_video(video, frames=5, fps=10)
    frames = sv.extract_frames_bytes(str(video), 20)
    assert len(frames) == 5


def test_extract_frames_bytes_single_frame(tmp_path):
    video = tmp_path / "v.mp4"
    _make_video(video, frames=8, fps=10)
    frames = sv.extract_frames_bytes(str(video), 1)
    assert len(frames) == 1
    assert frames[0].startswith(_PNG_SIG)


def test_extract_frames_bytes_missing_file_raises(tmp_path):
    with pytest.raises(RuntimeError):
        sv.extract_frames_bytes(str(tmp_path / "nope.mp4"), 4)


def test_extract_frames_bytes_zero_frame_video_raises(tmp_path):
    bad = tmp_path / "not-a-video.txt"
    bad.write_text("hello")
    with pytest.raises(RuntimeError):
        sv.extract_frames_bytes(str(bad), 4)