"""Tests for batch_runner.io — manifest read, JSONL write, checkpoint."""
import json, os

from batch_runner import io as batch_io


def test_read_manifest(tmp_path):
    f = tmp_path / "m.csv"
    f.write_text("image_id,path\nimg1,/a/1.png\nimg2,/b/2.png\n")
    rows = batch_io.read_manifest(str(f))
    assert rows == [("img1", "/a/1.png"), ("img2", "/b/2.png")]


def test_completed_ids_reads_existing(tmp_path):
    out = tmp_path / "out.jsonl"
    out.write_text(
        json.dumps({"image_id": "img1", "modality": "chest_xray"}) + "\n"
        + json.dumps({"image_id": "img2", "modality": "chest_xray"}) + "\n"
    )
    assert batch_io.completed_ids(str(out)) == {"img1", "img2"}


def test_completed_ids_missing_file_is_empty(tmp_path):
    assert batch_io.completed_ids(str(tmp_path / "nope.jsonl")) == set()


def test_completed_ids_skips_malformed_lines(tmp_path):
    out = tmp_path / "out.jsonl"
    out.write_text("not json\n" + json.dumps({"image_id": "img1"}) + "\n")
    assert batch_io.completed_ids(str(out)) == {"img1"}


def test_write_result_appends_one_line(tmp_path):
    out = tmp_path / "out.jsonl"
    batch_io.write_result(str(out), "img1", {"image_id": "img1", "modality": "chest_xray"})
    batch_io.write_result(str(out), "img2", {"image_id": "img2", "modality": "chest_xray"})
    lines = out.read_text().strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["image_id"] == "img1"


def test_error_record_has_banner():
    rec = batch_io.error_record("img9", "FileNotFoundError: gone")
    assert rec["image_id"] == "img9"
    assert "UNVALIDATED" in rec["error"]
    assert "UNVALIDATED" in rec["safety_banner"]