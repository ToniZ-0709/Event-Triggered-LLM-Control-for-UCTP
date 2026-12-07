"""Tests for tools/validate_batch.py batch official validation runner."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import validate_batch


def _make_run(
    root: Path,
    rel_run: str,
    instance: str,
    *,
    hard: int = 0,
    total: int = 120,
    completion_status: str = "completed",
    existing_official: dict | None = None,
) -> Path:
    run_dir = root / rel_run
    inst_dir = run_dir / instance
    inst_dir.mkdir(parents=True, exist_ok=True)
    xml_path = inst_dir / "solution.xml"
    xml_path.write_text(f'<solution name="{instance}"/>\n', encoding="utf-8")
    digest = hashlib.sha256(xml_path.read_bytes()).hexdigest()
    (run_dir / "run_config.json").write_text(
        json.dumps({"completion_status": completion_status}), encoding="utf-8"
    )
    (inst_dir / "expected.json").write_text(
        json.dumps({
            "instance": instance,
            "classes": 2,
            "score": {"hard": hard, "total": total},
            "solution_sha256": digest,
            "official_status": "not_run",
        }),
        encoding="utf-8",
    )
    summary_row = {
        "instance": instance,
        "feasible": hard == 0,
        "score": {"hard": hard, "total": total},
        "validation": {"internal_feasible": hard == 0, "official_status": "not_run"},
    }
    (inst_dir / "result.json").write_text(json.dumps(summary_row), encoding="utf-8")
    summary_path = run_dir / "summary.json"
    rows = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else []
    rows.append(summary_row)
    summary_path.write_text(json.dumps(rows), encoding="utf-8")
    if existing_official is not None:
        if existing_official.get("solution_sha256") == "AUTO":
            existing_official = {**existing_official, "solution_sha256": digest}
        (inst_dir / "official_validation.json").write_text(
            json.dumps(existing_official), encoding="utf-8"
        )
    return xml_path


def test_load_token_prefers_env_and_strips_quotes_from_dotenv(monkeypatch, tmp_path):
    monkeypatch.delenv("ITC2019_TOKEN", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text('GEMINI_API_KEY_001=x\nITC2019_TOKEN="token-from-dotenv"\n', encoding="utf-8")
    assert validate_batch.load_itc2019_token(env_file, prompt=False) == "token-from-dotenv"

    monkeypatch.setenv("ITC2019_TOKEN", "'quoted-env-token'")
    assert validate_batch.load_itc2019_token(env_file, prompt=False) == "quoted-env-token"


def test_discover_targets_skips_passed_incomplete_infeasible_and_tmp(tmp_path):
    sol_pending = _make_run(tmp_path, "baseline/run_1", "wbg-fal10", hard=0, total=150)
    _make_run(
        tmp_path, "baseline/run_2", "mary-spr17", hard=0, total=200,
        existing_official={"official_status": "passed", "instance": "mary-spr17", "solution_sha256": "AUTO"},
    )
    _make_run(tmp_path, "baseline/run_3", "iku-spr18", hard=12, total=900)
    _make_run(tmp_path, "baseline/run_4", "pu-cs-fal07", completion_status="incomplete_api_failure")
    _make_run(tmp_path, "_failed_attempts/attempt_1", "wbg-fal10")
    _make_run(tmp_path, "baseline/.tmp-run", "wbg-fal10")

    pending, skipped = validate_batch.discover_targets(tmp_path)
    assert [item[0] for item in pending] == [sol_pending]
    assert skipped == 1

    all_pending, all_skipped = validate_batch.discover_targets(tmp_path, force=True)
    assert len(all_pending) == 2 and all_skipped == 0

    filtered, _ = validate_batch.discover_targets(tmp_path, force=True, path_filter="mary-spr17")
    assert len(filtered) == 1 and filtered[0][3]["instance"] == "mary-spr17"


def test_run_batch_writes_official_receipt_and_stops_on_auth_required(monkeypatch, tmp_path):
    sol_a = _make_run(tmp_path, "flash-high/single/run_1", "wbg-fal10", total=150)
    sol_b = _make_run(tmp_path, "llama/single/run_1", "pu-cs-fal07", total=300)

    submitted = []

    def fake_submit(solution, timeout=45.0):
        submitted.append(solution)
        if solution == sol_a:
            return {
                "official_status": "response_received",
                "http_status": 200,
                "published": False,
                "response": {
                    "obj": {
                        "result": "OK",
                        "instance": "wbg-fal10",
                        "assignedVariables": {"value": 2, "total": 2},
                        "totalCost": {"value": 150},
                    }
                },
            }
        return {"official_status": "auth_required", "http_status": 401, "published": False}

    monkeypatch.setattr(validate_batch, "submit", fake_submit)
    summary = validate_batch.run_batch(tmp_path, delay=0.0)
    assert summary == {"pending": 2, "passed": 1, "failed": 0, "skipped": 0, "auth_required": True}
    assert submitted == [sol_a, sol_b]
    receipt_a = json.loads((sol_a.parent / "official_validation.json").read_text(encoding="utf-8"))
    assert receipt_a["official_status"] == "passed" and receipt_a["official_total"] == 150
    assert json.loads((sol_a.parent / "expected.json").read_text(encoding="utf-8"))["official_status"] == "passed"
    assert json.loads((sol_a.parent / "result.json").read_text(encoding="utf-8"))["validation"]["official_status"] == "passed"
    assert json.loads((sol_a.parent.parent / "summary.json").read_text(encoding="utf-8"))[0]["validation"]["official_status"] == "passed"
    assert not (sol_b.parent / "official_validation.json").exists()
    assert json.loads((sol_b.parent / "result.json").read_text(encoding="utf-8"))["validation"]["official_status"] == "not_run"


def test_main_dry_run_requires_no_token(monkeypatch, tmp_path):
    monkeypatch.delenv("ITC2019_TOKEN", raising=False)
    monkeypatch.setattr(validate_batch, "ROOT", tmp_path)
    monkeypatch.setattr(validate_batch, "submit", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no network")))
    _make_run(tmp_path, "baseline/run_1", "wbg-fal10", total=100)
    assert validate_batch.main(["--result-root", str(tmp_path), "--dry-run"]) == 0
    assert validate_batch.main(["--result-root", str(tmp_path), "--limit", "1"]) == 2


def test_sync_cli_propagates_valid_receipts_and_ignores_stale_hashes(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("ITC2019_TOKEN", raising=False)
    monkeypatch.setattr(validate_batch, "ROOT", tmp_path)
    monkeypatch.setattr(validate_batch, "submit", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no network")))

    sol_ok = _make_run(
        tmp_path, "baseline/run_1", "wbg-fal10", total=100,
        existing_official={"official_status": "passed", "official_result": "OK", "official_total": 100,
                           "instance": "wbg-fal10", "solution_sha256": "AUTO"},
    )
    sol_unvalidated = _make_run(tmp_path, "baseline/run_1", "iku-spr18", hard=4, total=500)
    sol_stale = _make_run(
        tmp_path, "baseline/run_2", "mary-spr17", total=200,
        existing_official={"official_status": "passed", "official_result": "OK", "official_total": 200,
                           "instance": "mary-spr17", "solution_sha256": "wrong-sha"},
    )

    assert validate_batch.main(["--result-root", str(tmp_path), "--sync"]) == 0
    assert "[sync] synced_instances=1, updated_files=3" in capsys.readouterr().out

    assert json.loads((sol_ok.parent / "expected.json").read_text(encoding="utf-8"))["official_status"] == "passed"
    assert json.loads((sol_ok.parent / "result.json").read_text(encoding="utf-8"))["validation"]["official_status"] == "passed"
    summary_rows = json.loads((sol_ok.parent.parent / "summary.json").read_text(encoding="utf-8"))
    by_name = {row["instance"]: row for row in summary_rows}
    assert by_name["wbg-fal10"]["validation"]["official_status"] == "passed"
    assert by_name["iku-spr18"]["validation"]["official_status"] == "not_run"
    assert json.loads((sol_stale.parent / "result.json").read_text(encoding="utf-8"))["validation"]["official_status"] == "not_run"

    # Idempotent second run.
    assert validate_batch.main(["--result-root", str(tmp_path), "--sync"]) == 0
    assert "[sync] synced_instances=0, updated_files=0" in capsys.readouterr().out


def test_validate_itc2019_import_syncs_official_status(monkeypatch, tmp_path):
    from tools import validate_itc2019

    sol = _make_run(tmp_path, "baseline/run_1", "wbg-fal10", total=120)
    resp_file = tmp_path / "resp.json"
    resp_file.write_text(json.dumps({
        "obj": {
            "result": "OK",
            "instance": "wbg-fal10",
            "assignedVariables": {"value": 2, "total": 2},
            "totalCost": {"value": 120},
        }
    }), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [
        "validate_itc2019.py", "import", "--solution", str(sol), "--response", str(resp_file),
    ])
    validate_itc2019.main()
    assert json.loads((sol.parent / "official_validation.json").read_text(encoding="utf-8"))["official_status"] == "passed"
    assert json.loads((sol.parent / "expected.json").read_text(encoding="utf-8"))["official_status"] == "passed"
    assert json.loads((sol.parent / "result.json").read_text(encoding="utf-8"))["validation"]["official_status"] == "passed"
    assert json.loads((sol.parent.parent / "summary.json").read_text(encoding="utf-8"))[0]["validation"]["official_status"] == "passed"
