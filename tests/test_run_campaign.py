"""Tests for queued execution and retry semantics in tools/run_campaign.ps1."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import venv

import pytest

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN_SCRIPT = ROOT / "tools" / "run_campaign.ps1"
POWERSHELL = shutil.which("powershell.exe") or shutil.which("pwsh")

pytestmark = pytest.mark.skipif(POWERSHELL is None, reason="PowerShell is required to execute run_campaign.ps1")

FAKE_RUNNER = r'''
import json
import pathlib
import sys

args = sys.argv[1:]
def flag_value(name, default=None):
    if name in args:
        idx = args.index(name)
        if idx + 1 < len(args):
            return args[idx + 1]
    return default

pipeline = flag_value("--pipeline")
model = flag_value("--model", "")
ablation = flag_value("--ablation", "")
output = flag_value("--output", "")
seed = int(flag_value("--seed"))

root = pathlib.Path(__file__).resolve().parent
plan = json.loads((root / "plan.json").read_text(encoding="utf-8"))
log_path = root / "invocations.jsonl"
counts_path = root / "counts.json"
counts = json.loads(counts_path.read_text(encoding="utf-8")) if counts_path.is_file() else {}
key = f"{pipeline}:{model}:{ablation}:{seed}" if ablation else f"{pipeline}:{model}:{seed}"
attempt = counts.get(key, 0) + 1
counts[key] = attempt
counts_path.write_text(json.dumps(counts), encoding="utf-8")

codes = plan.get(key, [0])
code = codes[min(attempt - 1, len(codes) - 1)]
with log_path.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({
        "pipeline": pipeline, "model": model, "ablation": ablation,
        "output": output, "seed": seed, "attempt": attempt, "code": code,
    }) + "\n")
raise SystemExit(code)
'''


def _setup_sandbox(tmp_path: Path, plan: dict[str, list[int]], *, with_ablations: bool = False) -> Path:
    (tmp_path / "tools").mkdir()
    shutil.copy2(CAMPAIGN_SCRIPT, tmp_path / "tools" / "run_campaign.ps1")

    (tmp_path / "settings").mkdir()
    preset = {
        "provenance": {
            "seeds": [17, 42, 73],
            "pipeline_order": ["baseline", "single"],
        }
    }
    (tmp_path / "settings" / "experiment.json").write_text(json.dumps(preset), encoding="utf-8")
    if with_ablations:
        ablations_preset = {
            "provenance": {
                "seeds": [17, 42, 73],
                "base_pipeline": "single",
                "base_model": "gemini_hydrogen",
                "ablation_root": "stage3",
                "ablations": ["no_struct", "fixed_interval", "no_history"],
            }
        }
        (tmp_path / "settings" / "ablations.json").write_text(
            json.dumps(ablations_preset), encoding="utf-8"
        )
    (tmp_path / "run_experiment.py").write_text(FAKE_RUNNER, encoding="utf-8")
    (tmp_path / "plan.json").write_text(json.dumps(plan), encoding="utf-8")

    venv_dir = tmp_path / ".venv"
    scripts_dir = venv_dir / "Scripts"
    source_py = ROOT / ".venv" / "Scripts" / "python.exe"
    source_cfg = ROOT / ".venv" / "pyvenv.cfg"
    if os.name == "nt" and source_py.is_file() and source_cfg.is_file():
        scripts_dir.mkdir(parents=True)
        shutil.copy2(source_cfg, venv_dir / "pyvenv.cfg")
        shutil.copy2(source_py, scripts_dir / "python.exe")
    else:
        venv.create(venv_dir, with_pip=False)
    return tmp_path


def _run_campaign(sandbox: Path, *cli_args: str) -> tuple[subprocess.CompletedProcess[str], list[dict]]:
    cmd = [
        POWERSHELL,
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(sandbox / "tools" / "run_campaign.ps1"),
        *cli_args,
    ]
    proc = subprocess.run(cmd, cwd=sandbox, capture_output=True, text=True, check=False)
    log_path = sandbox / "invocations.jsonl"
    calls = (
        [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if log_path.is_file()
        else []
    )
    return proc, calls


def test_queue_retries_unfinished_item_after_full_pass(tmp_path):
    sandbox = _setup_sandbox(tmp_path, {"single:gemini_hydrogen:42": [3, 0]})
    proc, calls = _run_campaign(
        sandbox,
        "single", "-Model", "gemini_hydrogen",
        "single", "-Model", "cloudflare_mistral",
        "-ConfirmFreeTier",
        "-MaxRetries", "2",
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert [(c["pipeline"], c["model"], c["seed"], c["code"]) for c in calls] == [
        ("single", "gemini_hydrogen", 17, 0),
        ("single", "gemini_hydrogen", 42, 3),
        ("single", "cloudflare_mistral", 17, 0),
        ("single", "cloudflare_mistral", 42, 0),
        ("single", "cloudflare_mistral", 73, 0),
        ("single", "gemini_hydrogen", 42, 0),
        ("single", "gemini_hydrogen", 73, 0),
    ]
    assert "[queue retry 1/2] retrying 1 unfinished item(s): single/gemini_hydrogen" in proc.stdout
    assert "single/gemini_hydrogen -> ok (exit 0)" in proc.stdout


def test_queue_respects_max_retries_limit(tmp_path):
    sandbox = _setup_sandbox(tmp_path, {"baseline::17": [3, 3, 3]})
    proc, calls = _run_campaign(sandbox, "baseline", "random", "-MaxRetries", "1")
    assert proc.returncode == 3
    assert [(c["pipeline"], c["seed"]) for c in calls] == [
        ("baseline", 17),
        ("random", 17),
        ("random", 42),
        ("random", 73),
        ("baseline", 17),
    ]
    assert "baseline -> exited (code 3)" in proc.stdout
    assert "random -> ok (exit 0)" in proc.stdout


def test_max_retries_zero_disables_retries(tmp_path):
    sandbox = _setup_sandbox(tmp_path, {"baseline::42": [3, 0]})
    proc, calls = _run_campaign(sandbox, "baseline", "-MaxRetries:0")
    assert proc.returncode == 3
    assert [(c["pipeline"], c["seed"]) for c in calls] == [("baseline", 17), ("baseline", 42)]


def test_single_item_queue_retries_with_default_budget(tmp_path):
    sandbox = _setup_sandbox(tmp_path, {"baseline::17": [3, 0]})
    proc, calls = _run_campaign(sandbox, "baseline")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert [(c["pipeline"], c["seed"], c["code"]) for c in calls] == [
        ("baseline", 17, 3),
        ("baseline", 17, 0),
        ("baseline", 42, 0),
        ("baseline", 73, 0),
    ]
    assert "[queue retry 1/2]" in proc.stdout


@pytest.mark.parametrize("interrupt_code", [130, -2, -15, -1073741510])
def test_interrupt_stops_immediately_without_advancing_or_retrying(tmp_path, interrupt_code):
    sandbox = _setup_sandbox(tmp_path, {"baseline::17": [interrupt_code]})
    proc, calls = _run_campaign(sandbox, "baseline", "random", "-MaxRetries", "2")
    assert proc.returncode == (interrupt_code & 0xFFFFFFFF)
    assert [(c["pipeline"], c["seed"]) for c in calls] == [("baseline", 17)]
    assert "advancing" not in proc.stdout
    assert "retry" not in proc.stdout.lower()


def test_all_mode_runs_rest_then_retries_failed_item(tmp_path):
    sandbox = _setup_sandbox(tmp_path, {"baseline::17": [3, 0]})
    proc, calls = _run_campaign(sandbox, "-Pipeline", "all", "-ConfirmFreeTier", "-MaxRetries", "1")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert calls[0] == {"pipeline": "baseline", "model": "", "ablation": "", "output": str((sandbox / "Result").resolve()), "seed": 17, "attempt": 1, "code": 3}
    assert calls[-1] == {"pipeline": "baseline", "model": "", "ablation": "", "output": str((sandbox / "Result").resolve()), "seed": 17, "attempt": 2, "code": 0}
    assert len(calls) == 16  # 3 seeds * (1 baseline + 4 non-explicit single models) + 1 retry


@pytest.mark.parametrize("bad_args", [
    ("-Pipeline", "baseline", "-MaxRetries", "-1"),
    ("-Pipeline", "all", "-Watch", "-MaxRetries", "1"),
    ("-Pipeline", "ablations", "-Watch", "-DryRun"),
    ("-Pipeline", "ablations", "-MaxRetries", "0"),  # requires -ConfirmFreeTier
    ("-Pipeline", "all", "no_struct", "-ConfirmFreeTier"),
])
def test_invalid_retry_flag_usage_fails(tmp_path, bad_args):
    sandbox = _setup_sandbox(tmp_path, {}, with_ablations=True)
    proc, _ = _run_campaign(sandbox, *bad_args)
    assert proc.returncode != 0


def test_ablations_mode_runs_all_ablations_in_seed_order_and_retries(tmp_path):
    sandbox = _setup_sandbox(
        tmp_path,
        {"single:gemini_hydrogen:no_struct:17": [3, 0]},
        with_ablations=True,
    )
    proc, calls = _run_campaign(
        sandbox, "-Pipeline", "ablations", "-ConfirmFreeTier", "-MaxRetries", "1"
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert calls[0]["ablation"] == "no_struct" and calls[0]["seed"] == 17 and calls[0]["code"] == 3
    assert calls[-1]["ablation"] == "no_struct" and calls[-1]["seed"] == 17 and calls[-1]["code"] == 0
    assert len(calls) == 10  # 3 seeds * 3 ablations + 1 retry
    assert [
        (c["seed"], c["ablation"], Path(c["output"]).name)
        for c in calls if c["attempt"] == 1
    ] == [
        (17, "no_struct", "no-struct"),
        (17, "fixed_interval", "fixed-interval"),
        (17, "no_history", "no-history"),
        (42, "no_struct", "no-struct"),
        (42, "fixed_interval", "fixed-interval"),
        (42, "no_history", "no-history"),
        (73, "no_struct", "no-struct"),
        (73, "fixed_interval", "fixed-interval"),
        (73, "no_history", "no-history"),
    ]


def test_explicit_ablation_queue_runs_selected_ablations_only(tmp_path):
    sandbox = _setup_sandbox(tmp_path, {}, with_ablations=True)
    proc, calls = _run_campaign(
        sandbox, "no_struct,no_history", "-ConfirmFreeTier", "-MaxRetries", "0"
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert [(c["pipeline"], c["model"], c["ablation"], c["seed"]) for c in calls] == [
        ("single", "gemini_hydrogen", "no_struct", 17),
        ("single", "gemini_hydrogen", "no_struct", 42),
        ("single", "gemini_hydrogen", "no_struct", 73),
        ("single", "gemini_hydrogen", "no_history", 17),
        ("single", "gemini_hydrogen", "no_history", 42),
        ("single", "gemini_hydrogen", "no_history", 73),
    ]


def test_explicit_flash_lite_low_runs_single_and_multi_without_affecting_all(tmp_path):
    sandbox = _setup_sandbox(tmp_path, {})
    proc, calls = _run_campaign(
        sandbox,
        "single,multi", "-Model", "gemini_flash_lite_low",
        "-ConfirmFreeTier", "-MaxRetries", "0",
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert [(c["pipeline"], c["model"], c["seed"], c["code"]) for c in calls] == [
        ("single", "gemini_flash_lite_low", 17, 0),
        ("single", "gemini_flash_lite_low", 42, 0),
        ("single", "gemini_flash_lite_low", 73, 0),
        ("multi", "gemini_flash_lite_low", 17, 0),
        ("multi", "gemini_flash_lite_low", 42, 0),
        ("multi", "gemini_flash_lite_low", 73, 0),
    ]


def test_fixed_dr_queue_runs_offline_in_seed_order_and_resumes_failed_seed(tmp_path):
    sandbox = _setup_sandbox(tmp_path, {"fixed_dr::42": [3, 0]})
    proc, calls = _run_campaign(sandbox, "-Pipeline", "fixed_dr")
    assert proc.returncode == 0, proc.stderr
    assert [c["seed"] for c in calls] == [17, 42, 42, 73]
    assert [c["code"] for c in calls] == [0, 3, 0, 0]
    assert all(c["pipeline"] == "fixed_dr" and not c["model"] for c in calls)
    assert all(Path(c["output"]) == sandbox / "Result" for c in calls)
