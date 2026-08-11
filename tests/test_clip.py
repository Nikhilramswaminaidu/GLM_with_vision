import pytest
from PIL import Image

import tools.clip as clip


def test_saves_image_and_prints_path(tmp_path, monkeypatch, capsys):
    fake = Image.new("RGB", (8, 8))
    monkeypatch.setattr(clip.ImageGrab, "grabclipboard", lambda: fake)
    code = clip.main(["--out", str(tmp_path)])
    out = capsys.readouterr().out.strip()
    assert code == 0
    files = list(tmp_path.glob("clip-*.png"))
    assert len(files) == 1
    assert out == str(files[0].resolve())


def test_creates_out_dir_if_missing(tmp_path, monkeypatch, capsys):
    fake = Image.new("RGB", (4, 4))
    monkeypatch.setattr(clip.ImageGrab, "grabclipboard", lambda: fake)
    out_dir = tmp_path / "nested" / "inbox"
    code = clip.main(["--out", str(out_dir)])
    assert code == 0
    assert out_dir.is_dir()
    assert list(out_dir.glob("clip-*.png"))


def test_no_image_on_clipboard(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(clip.ImageGrab, "grabclipboard", lambda: None)
    code = clip.main(["--out", str(tmp_path)])
    out = capsys.readouterr().out.strip()
    assert code == 1
    assert out == "no image on clipboard"
    assert list(tmp_path.glob("*.png")) == []


def test_non_image_clipboard(tmp_path, monkeypatch, capsys):
    # grabclipboard() returns a list of file paths when files are copied
    monkeypatch.setattr(clip.ImageGrab, "grabclipboard", lambda: ["C:/some/file.png"])
    code = clip.main(["--out", str(tmp_path)])
    out = capsys.readouterr().out.strip()
    assert code == 1
    assert out == "no image on clipboard"


def test_imagegrab_raises(tmp_path, monkeypatch, capsys):
    def boom():
        raise OSError("no display")

    monkeypatch.setattr(clip.ImageGrab, "grabclipboard", boom)
    code = clip.main(["--out", str(tmp_path)])
    out = capsys.readouterr().out.strip()
    assert code == 2
    assert out == "clip error: OSError: no display"