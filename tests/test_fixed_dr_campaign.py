"""Offline campaign, watcher, resume and audit checks for Fixed-DR."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import run_experiment as runner
from providers.settings import load_experiment_settings
from tools import fixed_dr, watch_campaign as watch
from tools.audit_runs import audit_directory


def test_fixed_dr_campaign_matches_main_and_confirmation_without_mutation(tmp_path):
    base = load_experiment_settings()
    before = deepcopy(base)
    profile = fixed_dr.campaign_profile(base)
    assert profile["solver"] == base["solver"]
    assert profile["repair"] == base["repair"]
    assert profile["controller"] == {**base["controller"], "review_interval": 5}
    assert list(profile["instances"]) == [*base["instances"], *fixed_dr.HELD_OUT]
    assert len(set(profile["instances"])) == 24
    confirmation = ROOT / "settings" / "confirmation.json"
    if confirmation.exists():
        held_out = load_experiment_settings(confirmation)
        assert list(held_out["instances"]) == list(fixed_dr.HELD_OUT)
        assert all(held_out[k] == base[k] for k in ("solver", "repair", "controller"))
    cells = set()
    for seed in profile["provenance"]["seeds"]:
        cmds = runner.commands(profile, pipeline="fixed_dr", seed=seed, instances=[],
                               model=None, output=tmp_path)
        assert len(cmds) == 24
        for cmd in cmds:
            output, dataset, settings, llm = runner.requested_result("fixed_dr", cmd, base)
            assert dataset.is_file() and output == tmp_path / "fixed_dr"
            assert not llm and "--model" not in cmd and "--confirm-free-tier" not in cmd
            assert settings["config"]["evaluations"] == 1800
            assert settings["controller"]["fixed_execution_budget"] == 8
            assert settings["controller"]["review_interval"] == 5
            cells.add((settings["config"]["seed"], dataset.stem))
    assert len(cells) == 72 and base == before
    with pytest.raises(ValueError):
        fixed_dr.campaign_profile(profile)


def test_fixed_dr_watcher_counts_each_cohort_once_and_shows_active(monkeypatch, tmp_path):
    base = load_experiment_settings()
    rows = list(watch.fixed_dr_rows(base, tmp_path))
    main, held = rows
    assert len(main[3]) == len(held[3]) == 36
    assert main[3].keys().isdisjoint(held[3])
    assert main[2] == held[2] == (tmp_path / "fixed_dr").resolve()
    monkeypatch.setattr(watch, "active_cells", lambda: {(held[2], 42, "bet-sum18")})
    monkeypatch.setattr(watch, "quota_lines", lambda *a: pytest.fail("offline quota read"))
    frame = watch.draw([], quotas=[], fixed_rows=rows)
    assert "0/72 run" in frame and frame.count("0/36 run") == 2
    assert "Running: bet-sum18 / seed 42" in frame
    assert "Full Campaign" not in frame


def test_fixed_dr_cli_audit_and_resume(tmp_path):
    base = load_experiment_settings()
    profile = fixed_dr.campaign_profile(base)
    profile["solver"].update(population=6, partitions=1, generations=30, evaluations=80)
    profile["controller"].update(warmup_generations=2, max_reviews=3)
    cmd, = runner.commands(profile, pipeline="fixed_dr", seed=17, instances=["wbg-fal10"],
                           model=None, output=tmp_path)
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    folder, = (tmp_path / "fixed_dr").glob("run_*")
    manifest = json.loads((folder / "run_config.json").read_bytes())
    assert manifest["settings"]["pipeline"]["name"] == "NSGA-III + Fixed-DR"
    assert "llm" not in manifest["settings"]
    assert runner.completed_output("fixed_dr", cmd, base) == (folder, True)
    row, = audit_directory(tmp_path)
    assert row["method"] == "fixed_dr" and row["passed"], row
    trace = folder / "wbg-fal10" / "controller_trace.jsonl"
    events = [json.loads(line) for line in trace.read_bytes().splitlines()]
    assert 1 <= len(events) <= 3
    assert all(e["action"]["next_review_interval"] == 5 for e in events)
    assert any(e["action"]["operator_id"] == "destroy_repair" for e in events)
    assert all(e["roles"][0]["api_requests"] == 0 for e in events)
    assert "fixed_dr" in result.stderr
    main, held = watch.fixed_dr_rows({**base, "solver": profile["solver"],
                                     "controller": profile["controller"]}, tmp_path)
    assert watch.completed_cells(*main[1:]) == {(17, "wbg-fal10")}
    assert not watch.completed_cells(*held[1:])
    wrong_seed = cmd.copy()
    wrong_seed[cmd.index("--seed") + 1] = "42"
    assert runner.completed_output("fixed_dr", wrong_seed, base) is None
    events[0]["action"]["execution_budget"] = 42
    trace.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    assert not audit_directory(tmp_path)[0]["passed"]
    trace.unlink()
    assert runner.completed_output("fixed_dr", cmd, base) is None
    assert not watch.completed_cells(*main[1:])
