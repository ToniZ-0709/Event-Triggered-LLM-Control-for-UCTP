"""Check saved experiment accounting and exports; not an official ITC validator."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

if __package__:
    from . import fixed_dr
else:
    import fixed_dr


def _audit_fixed_dr(events, settings, check):
    check(settings["fixed_execution_budget"] == fixed_dr.BUDGET and
          settings["review_interval"] == fixed_dr.INTERVAL, "wrong Fixed-DR settings")
    check(len(events) <= settings["max_reviews"], "Fixed-DR review cap exceeded")
    for event in events:
        state, action = event["state"], event["action"]
        budget = min(fixed_dr.BUDGET, settings["max_operator_evaluations"])
        remaining = state["global"].get("remaining_evaluations")
        if remaining is not None:
            budget = min(budget, remaining - 1)
        region, status = fixed_dr.choose_region(state) if budget > 0 else (None, "no_budget")
        check(event["decision_status"] == status and not event.get("probe_evaluations"),
              "unexpected Fixed-DR decision or probe")
        if region is None:
            check(event["validation"] == "valid_no_op" and action["operator_id"] == "no_op"
                  and action["execution_budget"] == 0 and event["outcome"] is None
                  and all(action[k] is None for k in ("solution_id", "region_id", "boundary_id")),
                  "invalid Fixed-DR skip")
        else:
            check(event["validation"] == "valid_action" and action["operator_id"] == "destroy_repair"
                  and action["execution_budget"] == budget
                  and all(action[k] == region[k] for k in ("solution_id", "region_id", "boundary_id")),
                  "invalid Fixed-DR target, operator or budget")
            outcome = event["outcome"]
            check(outcome is not None and 0 <= outcome["evaluations"] <= budget
                  and outcome["scoring_rechecks"] in (0, 1), "Fixed-DR evaluation mismatch")


def audit_attempt(attempt: dict, folder: Path, *, expected_model: str | None = None) -> dict:
    name = attempt["instance"]
    manifest = json.loads((folder / "run_config.json").read_text(encoding="utf-8"))
    row = next(record for record in json.loads((folder / "summary.json").read_text(encoding="utf-8"))
               if record["instance"] == name)
    errors = []

    def check(condition: bool, message: str) -> None:
        if not condition:
            errors.append(message)

    for item in attempt.get("files", ()):
        path = (folder / item["path"]).resolve()
        if not path.is_relative_to(folder.resolve()):
            errors.append("manifest path outside run")
        elif not path.is_file():
            errors.append(f"missing file: {item['path']}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            errors.append(f"hash mismatch: {item['path']}")

    score = row["score"]
    check(sum(score["weighted"]) == score["total"], "weighted objectives do not sum to total")
    check(sum(score[key] for key in ("room_conflicts", "room_unavailable", "hard_distributions",
                                    "unassigned_requests")) == score["hard"], "hard accounting mismatch")
    check(row["score_engine"]["logical_requests"] == row["evaluations"], "logical scoring mismatch")
    check(row["score_engine"]["physical_calls"] + row["score_engine"]["cache_hits"] == row["evaluations"],
          "physical/cache accounting mismatch")
    breakdown = row["evaluation_breakdown"]
    check(sum(value for key, value in breakdown.items() if key != "final_verification") == row["evaluations"],
          "evaluation breakdown mismatch")
    child = folder / name
    if attempt.get("method") == "fixed_dr":
        check("controller" in row and manifest.get("completion_status") == "completed",
              "missing or incomplete Fixed-DR controller")
        cap = manifest["settings"]["config"]["evaluations"]
        check(cap is None or row["evaluations"] == cap,
              "incomplete Fixed-DR evaluation budget")
    if "controller" in row:
        events = [json.loads(line) for line in (child / "controller_trace.jsonl").read_text(encoding="utf-8").splitlines()
                  if line.strip()]
        calls = [record for event in events for record in event["roles"]]
        controller = row["controller"]
        check(len(events) == controller["reviews"], "review count mismatch")
        check(sum(record.get("api_requests", 1) for record in calls) == controller["api_calls"], "request count mismatch")
        for total_key, record_key in (("input_tokens", "input_tokens"), ("output_tokens", "output_tokens"),
                                      ("thinking_tokens", "thinking_tokens"), ("total_native_tokens", "total_tokens")):
            check(sum(record.get(record_key, 0) or 0 for record in calls) == controller[total_key], total_key + " mismatch")
        check(abs(sum(record["latency_seconds"] for record in calls) - controller["api_latency_seconds"]) < 0.01,
              "API latency mismatch")
        method = attempt["method"]
        if method in {"fixed_dr", "random", "greedy"}:
            settings = manifest["settings"]["controller"]
            check(settings["provider"] == "none" and settings["model"] is None and
                  settings["max_api_calls"] == 0 and controller["api_calls"] == 0 and
                  controller["mode"] == method, "unexpected local controller metadata")
            check(all([record["role"] for record in event["roles"]] == [method] and
                      event["roles"][0]["api_requests"] == 0 and
                      event["action"]["next_review_interval"] == settings["review_interval"]
                      for event in events), "unexpected local policy trace")
            if method == "fixed_dr":
                check(manifest["settings"]["pipeline"]["name"] == fixed_dr.PIPELINE and
                      controller["completion_status"] == "completed" and
                      all(controller[k] == 0 for k in ("input_tokens", "output_tokens",
                          "thinking_tokens", "total_native_tokens", "api_latency_seconds")),
                      "invalid Fixed-DR metadata or nonzero API usage")
                _audit_fixed_dr(events, settings, check)
            if method == "greedy":
                check(sum(event["probe_evaluations"] for event in events) ==
                      controller["probe_evaluations"], "total probe count mismatch")
                for event in events:
                    probes = event["roles"][0]["probes"]
                    budget = min(settings["fixed_execution_budget"],
                                 settings["max_operator_evaluations"])
                    remaining = event["state"]["global"].get("remaining_evaluations")
                    if remaining is not None:
                        budget = min(budget, max(0, remaining - 1))
                    used = event["probe_evaluations"]
                    check(used == sum(probe["evaluations"] for probe in probes) and
                          sum(probe["quota"] for probe in probes) <= budget and
                          all(0 <= probe["evaluations"] <= probe["quota"] for probe in probes),
                          "probe evaluation budget mismatch")
                    outcome = event["outcome"]
                    if outcome is not None:
                        check(outcome["evaluations"] == used and outcome["scoring_rechecks"] == 1,
                              "greedy injection accounting mismatch")
        else:
            allowed_sequences = (["single_agent"],) if method == "single" else (
                ["inspector"], ["inspector", "planner"])
            check(all([record["role"] for record in event["roles"]] in allowed_sequences or
                      (not event["roles"] and event.get("decision_status") in
                       {"context_limit_skipped", "deadline_after_diagnostics"}) for event in events),
                  "unexpected role sequence")
            target_model = expected_model or manifest["settings"]["controller"].get("model")
            if target_model is not None:
                check(all(record["model_requested"] == target_model for record in calls),
                      "wrong requested model")
        if manifest.get("completion_status") == "completed":
            check(not controller["api_failures"] and controller["comparison_eligible"], "completed but API ineligible")
    solution = child / "solution.xml"
    if row["feasible"]:
        check(score["hard"] == 0, "feasible export has hard violations")
        expected = json.loads((child / "expected.json").read_text(encoding="utf-8"))
        check(hashlib.sha256(solution.read_bytes()).hexdigest() == expected["solution_sha256"], "XML hash mismatch")
        check(expected["score"] == score, "expected score mismatch")
        dataset = next(item for item in manifest["settings"]["instances"]
                       if Path(item["file"]).stem == name)
        check(expected["dataset_sha256"] == dataset["sha256"], "dataset hash mismatch")
        classes = ET.parse(solution).getroot().findall("class")
        check(len(classes) == row["classes"] == len({item.attrib["id"] for item in classes}), "XML class count/IDs mismatch")
    else:
        check(not solution.exists(), "infeasible endpoint has stale solution.xml")
    return {"instance": name, "seed": attempt.get("seed"), "method": attempt["method"],
            "folder": str(folder), "passed": not errors, "errors": errors}


def _infer_method(manifest: dict, row: dict) -> str:
    pipeline = manifest["settings"].get("pipeline", {}).get("name", "")
    if pipeline == fixed_dr.PIPELINE:
        return "fixed_dr"
    if not pipeline:
        return "baseline"
    mode = row.get("controller", {}).get("mode", "")
    if mode in {"fixed_dr", "random", "greedy"}:
        return mode
    return "multi" if "Inspector-Planner" in pipeline else "single"


def audit_directory(root: Path, *, expected_model: str | None = None) -> list[dict]:
    checks = []
    for manifest_path in sorted(root.rglob("run_config.json")):
        folder = manifest_path.parent
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        rows = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        seed = manifest["settings"]["config"].get("seed")
        for row in rows:
            attempt = {"instance": row["instance"], "seed": seed, "method": _infer_method(manifest, row)}
            try:
                checks.append(audit_attempt(attempt, folder, expected_model=expected_model))
            except (KeyError, OSError, ValueError, TypeError, StopIteration, ET.ParseError) as exc:
                checks.append({"instance": row["instance"], "seed": seed,
                               "method": attempt["method"], "folder": str(folder),
                               "passed": False, "errors": [str(exc)]})
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, required=True, help="Directory containing completed run_* folders")
    parser.add_argument("--expected-model", help="Require every LLM role record to match this model name")
    parser.add_argument("--output", type=Path, help="Write a separate audit JSON; stdout only if omitted")
    args = parser.parse_args()
    runs_dir = args.runs_dir.resolve()
    if args.output and args.output.resolve().is_relative_to(runs_dir):
        parser.error("Write audit output outside the source runs directory")
    checks = audit_directory(runs_dir, expected_model=args.expected_model)
    report = {"checked_attempts": len(checks),
        "passed": bool(checks) and all(item["passed"] for item in checks),
        "failures": [item for item in checks if not item["passed"]],
        "scope": "Internal accounting, role/token traces, export hash/class IDs; not official validation."}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(1)
