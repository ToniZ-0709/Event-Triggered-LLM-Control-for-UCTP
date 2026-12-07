"""Unit and integration tests for mechanism ablations."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import time

import pytest

ROOT = Path(__file__).resolve().parents[2]
for entry in (ROOT, ROOT / "NSGA-III"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import run_experiment
from itc2019.controller import ABLATIONS, ControllerSettings
from itc2019.instance import load_instance
from itc2019.nsga3 import Config, run
from providers.settings import load_experiment_settings

_SINGLE_SPEC = importlib.util.spec_from_file_location(
    "single_agent_controller_for_ablations",
    ROOT / "Single-Agent Controller" / "controller.py",
)
_SINGLE_MODULE = importlib.util.module_from_spec(_SINGLE_SPEC)
_SINGLE_SPEC.loader.exec_module(_SINGLE_MODULE)
SingleAgentController = _SINGLE_MODULE.SingleAgentController


class RecordingClient:
    """Offline fake DecisionClient capturing sent StatePackets and returning bounded actions."""

    def __init__(self, *, action_interval: int = 10, pick_operator: bool = True) -> None:
        self.packets: list[dict] = []
        self.action_interval = action_interval
        self.pick_operator = pick_operator

    def request(self, role: str, payload: dict, remaining_seconds: float | None = None):
        self.packets.append(payload)
        regions = payload.get("candidate_regions") or []
        if self.pick_operator and regions:
            target = regions[0]
            decision = {
                "solution_id": target["solution_id"],
                "region_id": target["region_id"],
                "boundary_id": target["boundary_id"],
                "operator_id": target["available_operators"][0],
                "execution_budget": 1,
                "next_review_interval": self.action_interval,
            }
        else:
            decision = {
                "solution_id": None,
                "region_id": None,
                "boundary_id": None,
                "operator_id": "no_op",
                "execution_budget": 0,
                "next_review_interval": self.action_interval,
            }
        record = {
            "role": role,
            "status": "ok",
            "api_requests": 1,
            "model_requested": "gemini-4-hydrogen",
            "model_returned": "gemini-4-hydrogen",
            "input_tokens": 100,
            "output_tokens": 10,
            "thinking_tokens": 0,
            "total_tokens": 110,
            "cached_input_tokens": 0,
            "pacing_wait_seconds": 0.0,
            "latency_seconds": 0.01,
        }
        return decision, record


def test_controller_settings_ablation_validation_and_manifest_serialization():
    assert ABLATIONS == ("no_struct", "fixed_interval", "no_history")
    baseline_ctrl = ControllerSettings(model="gemini-4-hydrogen")
    assert "ablation" not in baseline_ctrl.to_manifest_dict()

    for ablation in ABLATIONS:
        ctrl = ControllerSettings(model="gemini-4-hydrogen", ablation=ablation)
        assert ctrl.to_manifest_dict()["ablation"] == ablation

    with pytest.raises(ValueError, match="Unknown controller ablation"):
        ControllerSettings(model="gemini-4-hydrogen", ablation="single_op")

    with pytest.raises(ValueError, match="LLM controller"):
        ControllerSettings(model=None, provider="none", max_api_calls=0, ablation="no_struct")


def test_ablation_profile_matches_experiment_shared_caps():
    experiment = load_experiment_settings(ROOT / "settings" / "experiment.json")
    ablations = load_experiment_settings(ROOT / "settings" / "ablations.json")
    for section in ("solver", "repair", "controller"):
        assert ablations[section] == experiment[section]
    assert set(ablations["instances"]) == {
        "pu-cs-fal07",
        "yach-fal17",
        "muni-fsps-spr17",
        "mary-spr17",
        "pu-d5-spr17",
        "iku-spr18",
    }
    provenance = ablations["provenance"]
    assert provenance["seeds"] == [17, 42, 73]
    assert provenance["base_pipeline"] == "single"
    assert provenance["base_model"] == "gemini_hydrogen"
    assert provenance["ablations"] == ["no_struct", "fixed_interval", "no_history"]
    assert provenance["planned_runs"] == 54


def test_runner_ablation_command_and_default_backward_compatibility(tmp_path):
    ablations = load_experiment_settings(ROOT / "settings" / "ablations.json")
    experiment = load_experiment_settings(ROOT / "settings" / "experiment.json")

    base_cmd, = run_experiment.commands(
        experiment, pipeline="single", seed=17, instances=["wbg-fal10"],
        model="gemini_hydrogen", output=tmp_path,
    )
    assert "--ablation" not in base_cmd
    _, _, base_expected, _ = run_experiment.requested_result("single", base_cmd, experiment)
    assert "ablation" not in base_expected["controller"]

    for ablation in ABLATIONS:
        cmd, = run_experiment.commands(
            ablations, pipeline="single", seed=17, instances=["pu-cs-fal07"],
            model="gemini_hydrogen", output=tmp_path / "ablations" / ablation, ablation=ablation,
        )
        assert cmd[cmd.index("--ablation") + 1] == ablation
        _, _, expected, _ = run_experiment.requested_result("single", cmd, ablations)
        assert expected["controller"]["ablation"] == ablation

    with pytest.raises(ValueError, match="LLM pipelines"):
        run_experiment.commands(
            ablations, pipeline="baseline", seed=17, instances=["pu-cs-fal07"],
            model=None, output=tmp_path, ablation="no_struct",
        )
    with pytest.raises(ValueError, match="Unknown ablation"):
        run_experiment.commands(
            ablations, pipeline="single", seed=17, instances=["pu-cs-fal07"],
            model="gemini_hydrogen", output=tmp_path, ablation="fixed_budget",
        )


def test_no_struct_hides_structural_fields_and_keeps_operator_execution():
    instance = load_instance(ROOT / "Dataset_ITC2019" / "wbg-fal10.xml")
    settings = ControllerSettings(
        model="gemini-4-hydrogen",
        warmup_generations=2,
        min_review_interval=2,
        review_interval=3,
        max_reviews=3,
        ablation="no_struct",
    )
    client = RecordingClient(action_interval=3, pick_operator=True)
    controller = SingleAgentController(instance, settings, client, 17, time.perf_counter(), None)
    run(instance, Config(population=10, partitions=1, generations=8, evaluations=140, seed=17),
        callback=controller)

    assert len(client.packets) >= 2
    for packet in client.packets:
        for sol in packet["solutions"].values():
            assert "classes" not in sol
        for reg in packet["candidate_regions"]:
            assert "constraint_details" not in reg
            assert "class_ids" not in reg
            assert "boundary_class_ids" not in reg
            assert isinstance(reg["class_count"], int) and reg["class_count"] >= 1
            assert isinstance(reg["boundary_class_count"], int)
            assert "hard_contribution" in reg and "soft_contribution" in reg
            assert reg["available_operators"]
    second_outcomes = client.packets[1]["recent_outcomes"]
    assert second_outcomes
    assert all("class_ids" not in item for item in second_outcomes)
    report = controller.report()
    assert report["ablation"] == "no_struct"
    assert report["completion_status"] == "completed"
    assert report["interventions"] >= 1


def test_fixed_interval_disables_early_triggers_and_locks_interval():
    instance = load_instance(ROOT / "Dataset_ITC2019" / "wbg-fal10.xml")
    settings = ControllerSettings(
        model="gemini-4-hydrogen",
        warmup_generations=3,
        stagnation_window=1,
        min_review_interval=2,
        review_interval=4,
        max_review_interval=10,
        diversity_threshold=1.0,
        diversity_recovery_threshold=1.0,
        max_reviews=4,
        ablation="fixed_interval",
    )
    client = RecordingClient(action_interval=2, pick_operator=False)
    controller = SingleAgentController(instance, settings, client, 17, time.perf_counter(), None)
    controller.last_review = 3
    controller.next_review = 7

    assert controller._trigger({
        "generation": 5,
        "stagnant_generations": 10,
        "placement_diversity": 0.0,
    }) == []

    assert controller._trigger({
        "generation": 7,
        "stagnant_generations": 10,
        "placement_diversity": 0.0,
    }) == ["deadline"]

    run_client = RecordingClient(action_interval=2, pick_operator=False)
    controller = SingleAgentController(instance, settings, run_client, 17, time.perf_counter(), None)
    run(instance, Config(population=10, partitions=1, generations=12, evaluations=400, seed=17),
        callback=controller)

    assert [event["generation"] for event in controller.events] == [3, 7, 11]
    assert all(event["trigger"] == ["deadline"] for event in controller.events)
    assert all(packet["allowed_actions"]["review_interval"] == [4, 4] for packet in run_client.packets)
    assert all(event["action"]["next_review_interval"] == 4 for event in controller.events)
    assert controller.report()["ablation"] == "fixed_interval"
    assert controller.report()["completion_status"] == "completed"


def test_no_history_clears_packet_outcomes_while_logging_locally():
    instance = load_instance(ROOT / "Dataset_ITC2019" / "wbg-fal10.xml")
    settings = ControllerSettings(
        model="gemini-4-hydrogen",
        warmup_generations=2,
        min_review_interval=2,
        review_interval=2,
        max_reviews=3,
        ablation="no_history",
    )
    client = RecordingClient(action_interval=2, pick_operator=True)
    controller = SingleAgentController(instance, settings, client, 17, time.perf_counter(), None)
    run(instance, Config(population=10, partitions=1, generations=8, evaluations=140, seed=17),
        callback=controller)

    assert len(client.packets) >= 2
    assert len(controller.outcomes) >= 2
    assert all(packet["recent_outcomes"] == [] for packet in client.packets)
    assert controller.report()["ablation"] == "no_history"
