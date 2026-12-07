"""Regression checks for the experiment command construction."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import run_experiment
from run_experiment import commands
from itc2019.nsga3 import Config


def test_runner_applies_instance_overrides_once_for_every_pipeline():
    profile = {"schema_version": 1, "solver": {"population": 20, "partitions": 3},
               "repair": {"near_feasible_hard": 12}, "controller": {"max_reviews": 4},
               "instances": {"X": {"population": 12, "partitions": 2, "evaluations": 1000,
                                    "repair_near_feasible_hard": 40}}}
    for method in ("baseline", "single", "multi"):
        command = commands(profile, pipeline=method, seed=17, instances=["X"], model="fake", output=None)[0]
        assert command[command.index("--population") + 1] == "12"
        assert command[command.index("--partitions") + 1] == "2"
        assert command.count("--repair-near-feasible-hard") == 1
        assert command[command.index("--repair-near-feasible-hard") + 1] == "40"


def test_runner_source_inventory_matches_solver_run_metadata(tmp_path):
    solver_main = Path(__file__).resolve().parents[1] / "main.py"
    spec = importlib.util.spec_from_file_location("solver_main_check", solver_main)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    instance = tmp_path / "instance.xml"
    instance.write_text("<problem/>", encoding="utf-8")
    args = SimpleNamespace(author="test", institution="test", country="test")
    sources = module._run_settings([instance], Config(), args)["solver_sources_sha256"]
    assert "main.py" in sources
    assert "itc2019/controller.py" in sources
    assert all((solver_main.parent / name).is_file() for name in sources)


def test_runner_reuses_only_matching_completed_cells(tmp_path, monkeypatch):
    monkeypatch.setattr(run_experiment, "ROOT", tmp_path)
    solver = tmp_path / "NSGA-III" / "main.py"
    dataset = tmp_path / "Dataset_ITC2019" / "bet-spr18.xml"
    solver.parent.mkdir()
    dataset.parent.mkdir()
    solver.write_text("# solver", encoding="utf-8")
    dataset.write_text("<problem/>", encoding="utf-8")
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    settings = run_experiment.load_experiment_settings()
    command, = commands(settings, pipeline="baseline", seed=17, instances=[dataset.stem],
                        model=None, output=tmp_path / "out")
    folder = tmp_path / "out" / "baseline" / "run_example"
    (folder / dataset.stem).mkdir(parents=True)
    (folder / dataset.stem / "choices.npz").touch()
    (folder / "summary.json").write_text(json.dumps([
        {"instance": dataset.stem, "run_id": folder.name}
    ]), encoding="utf-8")
    manifest = {
        "run_id": folder.name,
        "completion_status": "completed",
        "settings": {
            "config": {k: v for k, v in settings["solver"].items() if k != "time_limit_seconds"},
            "repair": settings["repair"],
            "time_limit_seconds": None,
            "stop_on_feasible": False,
            "instances": [{"file": dataset.name, "sha256": digest(dataset)}],
            "environment": {"python": run_experiment.platform.python_version(), **{
                pkg: run_experiment.version(pkg) for pkg in ("numpy", "pymoo", "ortools")
            }},
            "solver_sources_sha256": {"main.py": digest(solver)},
        },
    }
    manifest_path = folder / "run_config.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert run_experiment.completed_output("baseline", command, settings) == (folder, True)

    command[command.index("--seed") + 1] = "42"
    assert run_experiment.completed_output("baseline", command, settings) is None
    command[command.index("--seed") + 1] = "17"
    manifest["settings"]["solver_sources_sha256"]["main.py"] = "old-side"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert run_experiment.completed_output("baseline", command, settings) == (folder, False)

    manifest["completion_status"] = "incomplete_api_failure"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert run_experiment.completed_output("baseline", command, settings) is None


def test_serial_run_interrupt_scans_abandoned_staging(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", [
        "run_experiment.py", "--pipeline", "baseline", "--instance", "bet-spr18",
        "--workers", "1", "--output", str(tmp_path),
    ])
    scanned = []

    class FakeProcess:
        returncode = None

        def poll(self):
            return self.returncode

        def wait(self):
            raise KeyboardInterrupt

    process = FakeProcess()
    monkeypatch.setattr(run_experiment.subprocess, "Popen", lambda *args, **kwargs: process)

    def stop_worker(worker):
        worker.returncode = 130
        return 130

    monkeypatch.setattr(run_experiment, "stop_worker", stop_worker)
    monkeypatch.setattr(run_experiment, "recycle_abandoned_staging", scanned.append)
    assert run_experiment.main() == 130
    assert scanned == [tmp_path / "baseline", tmp_path / "baseline"]


def test_exit_three_appends_diagnostics_and_removes_only_failed_attempt(tmp_path):
    output = tmp_path / "hydrogen" / "single"
    attempt = output / "run_failed"
    completed = output / "run_completed"
    completed.mkdir(parents=True)
    (completed / "run_config.json").write_text('{"completion_status":"completed"}', encoding="utf-8")
    report = tmp_path / "run_failures.jsonl"
    for status, decision, http_status in (
        ("incomplete_api_failure", "api_configuration_error", 403),
        ("incomplete_invalid_decision", "invalid_json", 200),
    ):
        instance = attempt / "tiny"
        instance.mkdir(parents=True)
        manifest = {
            "run_id": attempt.name, "completion_status": status,
            "settings": {"config": {"seed": 17}, "instances": [{"file": "tiny.xml"}],
                         "llm": {"model": "test-model"}},
        }
        (attempt / "run_config.json").write_text(json.dumps(manifest), encoding="utf-8")
        (attempt / "summary.json").write_text("[]", encoding="utf-8")
        event = {"roles": [{"status": decision, "http_status": http_status}], "generation": 5,
                 "decision_status": decision, "validation": "missing_decision"}
        (instance / "controller_trace.jsonl").write_text(json.dumps(event) + "\n", encoding="utf-8")
        announcement = json.dumps({"run_id": attempt.name, "results_dir": str(attempt)})
        command = [sys.executable, "-c", f"print({announcement!r}); raise SystemExit(3)",
                   "--instance", "tiny", "--seed", "17", "--output", str(output), "--model", "test-model"]
        code = run_experiment.run_parallel([("single", command)], workers=1, log_root=tmp_path / "logs",
                                           failure_report=report)
        assert code == 3
        assert not attempt.exists()
        assert completed.is_dir()
    entries = [json.loads(line) for line in report.read_text(encoding="utf-8").splitlines()]
    assert [entry["details"][0]["roles"][0]["http_status"] for entry in entries] == [403, 200]
    assert all(entry["cell"] == "[single/tiny]" and entry["exit_code"] == 3 for entry in entries)
    assert not list((tmp_path / "logs").rglob("*.log"))
    assert all((tmp_path / entry["diagnostics"] / "controller_trace.jsonl").is_file() for entry in entries)


def test_completed_cells_match_non_llm_controllers_with_fixed_execution_budget(tmp_path, monkeypatch):
    from itc2019.controller import FIXED_EXECUTION_BUDGET
    from tools.watch_campaign import campaign_rows, completed_cells

    monkeypatch.setattr(run_experiment, "ROOT", tmp_path)
    dataset = tmp_path / "Dataset_ITC2019" / "wbg-fal10.xml"
    dataset.parent.mkdir()
    dataset.write_text("<problem/>", encoding="utf-8")
    digest = hashlib.sha256(dataset.read_bytes()).hexdigest()
    settings = run_experiment.load_experiment_settings()
    settings["provenance"]["seeds"] = [17]
    settings["instances"] = {"wbg-fal10": {}}

    for method, entry_dir in (("random", "Random Controller"), ("greedy", "Greedy Controller")):
        entry = tmp_path / entry_dir / "main.py"
        entry.parent.mkdir()
        entry.write_text("# controller", encoding="utf-8")
        monkeypatch.setitem(run_experiment.ENTRY, method, entry)
        folder = tmp_path / "Result" / method / "run_example"
        (folder / "wbg-fal10").mkdir(parents=True)
        (folder / "wbg-fal10" / "choices.npz").touch()
        (folder / "summary.json").write_text(json.dumps([
            {"instance": "wbg-fal10", "run_id": folder.name}
        ]), encoding="utf-8")
        command, = commands(settings, pipeline=method, seed=17, instances=["wbg-fal10"],
                            model=None, output=tmp_path / "Result")
        _, _, expected, _ = run_experiment.requested_result(method, command, settings)
        controller_settings = {
            **{k: v for k, v in expected["controller"].items() if k != "fixed_execution_budget"},
            "fixed_execution_budget": FIXED_EXECUTION_BUDGET,
        }
        manifest = {
            "run_id": folder.name,
            "completion_status": "completed",
            "settings": {
                "config": expected["config"],
                "repair": expected["repair"],
                "time_limit_seconds": expected["time_limit_seconds"],
                "stop_on_feasible": False,
                "controller": controller_settings,
                "instances": [{"file": dataset.name, "sha256": digest}],
                "environment": expected["environment"],
                "solver_sources_sha256": {},
                "controller_sources_sha256": {},
            },
        }
        (folder / "run_config.json").write_text(json.dumps(manifest), encoding="utf-8")
        assert run_experiment.completed_output(method, command, settings) == (folder, False)

    rows = {
        method: (output, cells, expected)
        for _, method, output, cells, expected in campaign_rows(settings, tmp_path / "Result", [])
    }
    for method in ("random", "greedy"):
        output, cells, expected = rows[method]
        assert completed_cells(method, output, cells, expected) == {(17, "wbg-fal10")}
