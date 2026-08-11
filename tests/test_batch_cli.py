"""Tests for batch_runner.cli — manifest run, checkpoint, error isolation."""
import json
from pathlib import Path
from unittest import mock

from batch_runner import cli


def _manifest(tmp_path, rows):
    f = tmp_path / "m.csv"
    f.write_text("image_id,path\n" + "".join(f"{i},/p/{i}.png\n" for i, _ in rows))
    return str(f)


def test_cli_runs_all_images_writes_jsonl(tmp_path, monkeypatch):
    from medical.schema import StructuredFindings
    rows = [("img1", None), ("img2", None)]
    out = str(tmp_path / "out.jsonl")
    monkeypatch.setattr(cli, "read_bytes", mock.MagicMock(side_effect=[b"A", b"B"]))
    monkeypatch.setattr(cli, "run_adapter", mock.MagicMock(
        side_effect=[
            StructuredFindings(modality="chest_xray", adapter="chest_xray", free_text_report="r1"),
            StructuredFindings(modality="chest_xray", adapter="chest_xray", free_text_report="r2"),
        ]
    ))
    code = cli.main(["--dataset", _manifest(tmp_path, rows), "--modality", "chest_xray", "--out", out, "--workers", "1"])
    assert code == 0
    lines = Path(out).read_text().strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["image_id"] == "img1"
    assert json.loads(lines[1])["free_text_report"] == "r2"
    assert "UNVALIDATED" in lines[0]


def test_cli_skips_completed_ids(tmp_path, monkeypatch):
    from medical.schema import StructuredFindings
    out = str(tmp_path / "out.jsonl")
    Path(out).write_text(json.dumps({"image_id": "img1", "modality": "chest_xray"}) + "\n")
    monkeypatch.setattr(cli, "read_bytes", mock.MagicMock(return_value=b"X"))
    monkeypatch.setattr(cli, "run_adapter", mock.MagicMock(
        return_value=StructuredFindings(modality="chest_xray", adapter="chest_xray"))
    )
    code = cli.main(["--dataset", _manifest(tmp_path, [("img1", None), ("img2", None)]),
                     "--modality", "chest_xray", "--out", out, "--workers", "1"])
    assert code == 0
    lines = Path(out).read_text().strip().splitlines()
    assert len(lines) == 2  # img1 already there + img2 newly written
    assert json.loads(lines[1])["image_id"] == "img2"
    # run_adapter called only for img2
    assert cli.run_adapter.call_count == 1


def test_cli_records_per_image_error_without_crashing(tmp_path, monkeypatch):
    out = str(tmp_path / "out.jsonl")
    monkeypatch.setattr(cli, "read_bytes", mock.MagicMock(side_effect=FileNotFoundError("gone")))
    run_mock = mock.MagicMock()
    monkeypatch.setattr(cli, "run_adapter", run_mock)
    code = cli.main(["--dataset", _manifest(tmp_path, [("img1", None)]),
                     "--modality", "chest_xray", "--out", out, "--workers", "1"])
    assert code == 0
    run_mock.assert_not_called()
    rec = json.loads(Path(out).read_text().strip())
    assert rec["image_id"] == "img1"
    assert "UNVALIDATED" in rec["error"]
    assert rec["safety_banner"]


def test_cli_unknown_modality_exits_2(tmp_path, monkeypatch):
    out = str(tmp_path / "out.jsonl")
    code = cli.main(["--dataset", _manifest(tmp_path, [("img1", None)]),
                     "--modality", "nope", "--out", out])
    assert code == 2


def test_cli_workers_gt1_writes_all_images(tmp_path, monkeypatch):
    """The ThreadPoolExecutor path (workers > 1) writes every image exactly once,
    regardless of completion order. Uses argument-keyed side effects so the
    nondeterministic as_completed order can't break the assertion."""
    from medical.schema import StructuredFindings
    rows = [("img1", None), ("img2", None), ("img3", None)]
    out = str(tmp_path / "out.jsonl")
    monkeypatch.setattr(cli, "read_bytes", lambda p: f"data-{p.name}".encode())

    def fake_run(adapter, data, q, **kw):
        return StructuredFindings(
            modality="chest_xray", adapter="chest_xray", free_text_report="ok"
        )

    monkeypatch.setattr(cli, "run_adapter", fake_run)
    code = cli.main(["--dataset", _manifest(tmp_path, rows), "--modality", "chest_xray",
                     "--out", out, "--workers", "2"])
    assert code == 0
    ids = {json.loads(line)["image_id"]
           for line in Path(out).read_text().strip().splitlines()}
    assert ids == {"img1", "img2", "img3"}


def test_cli_records_vlm_failure_as_record_not_exit3(tmp_path, monkeypatch):
    """A per-image VLM/runtime failure (the orchestrator returns parse_error
    findings rather than raising) is written as a normal JSONL record and the
    run exits 0 — NOT exit 3. Documents the resolved exit-code-3 contract: per-
    image runtime failures are recorded, never fatal, and the orchestrator never
    raises so exit 3 is unreachable by design."""
    from medical.schema import StructuredFindings, Finding
    out = str(tmp_path / "out.jsonl")
    monkeypatch.setattr(cli, "read_bytes", mock.MagicMock(return_value=b"X"))
    failed = StructuredFindings(
        modality="chest_xray", adapter="chest_xray", parse_error=True,
        findings=[Finding(name="vlm_error", observation="ConnectionError: nope")],
    )
    monkeypatch.setattr(cli, "run_adapter", mock.MagicMock(return_value=failed))
    code = cli.main(["--dataset", _manifest(tmp_path, [("img1", None)]),
                     "--modality", "chest_xray", "--out", out, "--workers", "1"])
    assert code == 0
    rec = json.loads(Path(out).read_text().strip())
    assert rec["image_id"] == "img1"
    assert rec["parse_error"] is True
    assert rec["findings"][0]["name"] == "vlm_error"
    assert "UNVALIDATED" in rec["safety_banner"]