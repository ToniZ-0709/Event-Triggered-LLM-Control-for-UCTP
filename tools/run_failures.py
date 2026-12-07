"""Record failed campaign cells and retain their diagnostics outside the run tree."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import time

from providers.credential_pool import _try_lock

FAILED_STATUSES = {"incomplete_api_failure", "incomplete_invalid_decision"}
ROLE_FIELDS = ("role", "provider", "status", "http_status", "http_failures", "response_status", "finish_reason",
               "provider_error_codes", "error_type", "http_requests_by_key_slot", "latency_seconds",
               "input_tokens", "output_tokens", "total_tokens")


def failed_result(job_dir, output, instance, seed, model):
    """Use the exact folder published by this worker and verify it is safe to remove."""
    for line in reversed((job_dir / "stdout.log").read_text(encoding="utf-8", errors="replace").splitlines()):
        try:
            message = json.loads(line)
        except ValueError:
            continue
        if not isinstance(message, dict) or "results_dir" not in message:
            continue
        path = Path(message["results_dir"])
        if not re.fullmatch(r"run_[a-zA-Z0-9_]+", path.name) or path.name != message.get("run_id"):
            raise ValueError("Worker reported an invalid run ID")
        if path.parent.resolve() != output.resolve() or path.resolve() != output.resolve() / path.name:
            raise ValueError("Worker result resolves outside its output folder")
        manifest = json.loads((path / "run_config.json").read_bytes())
        settings = manifest["settings"]
        if (manifest["completion_status"] not in FAILED_STATUSES or manifest["run_id"] != path.name
                or settings["config"]["seed"] != seed
                or [Path(item["file"]).stem for item in settings["instances"]] != [instance]
                or (model and settings.get("llm", {}).get("model") != model)):
            raise ValueError("Worker result does not match the failed cell")
        return path.resolve(), manifest
    return None, {}


def failure_details(trace):
    details = []
    for review, line in enumerate(trace.read_text(encoding="utf-8").splitlines(), 1):
        event = json.loads(line)
        invalid = event["validation"] not in {"valid_action", "valid_no_op"}
        roles = [{key: role[key] for key in ROLE_FIELDS if key in role} for role in event["roles"]
                 if invalid or role.get("status") != "ok" or role.get("http_failures")]
        if not roles and not invalid:
            continue
        details.append({
            "review": review, "generation": event["generation"], "decision_status": event["decision_status"],
            "validation": event["validation"], "at_utc": event.get("failure_at_utc"), "roles": roles,
        })
    return details


def append_failure(report, entry):
    for _ in range(20):
        with _try_lock(report.with_suffix(".lock")) as locked:
            if locked:
                with report.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                return
        time.sleep(0.1)
    raise OSError("Could not acquire the failure report lock")


def record_failed_job(report, job_dir, output, method, instance, seed, model, exit_code):
    job_dir = job_dir.resolve()
    output = output.resolve()
    guard_error = None
    try:
        result, manifest = failed_result(job_dir, output, instance, seed, model)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        result, manifest = None, {}
        guard_error = f"Published result was left in place ({type(exc).__name__})."
    archive_root = report.parent / "_failed_attempts"
    archive_root.mkdir(parents=True, exist_ok=True)
    archive = Path(tempfile.mkdtemp(prefix=f"{method}-{instance}-s{seed}-", dir=archive_root))
    details = []
    if result is not None:
        for name in ("run_config.json", "summary.json"):
            shutil.copyfile(result / name, archive / name)
        trace = result / instance / "controller_trace.jsonl"
        if trace.is_file():
            shutil.copyfile(trace, archive / trace.name)
            details = failure_details(trace)
    for name in ("stdout.log", "stderr.log"):
        shutil.copyfile(job_dir / name, archive / name)

    append_failure(report, {
        "cell": f"[{method}/{instance}]", "pipeline": method, "instance": instance, "seed": seed,
        "model": model, "exit_code": exit_code, "run_id": manifest.get("run_id"),
        "status": manifest.get("completion_status", "worker_exit"),
        "failed_at_utc": manifest.get("completed_at_utc") or datetime.now(timezone.utc).isoformat(),
        "diagnostics": archive.relative_to(report.parent).as_posix(),
        "details": details,
        **({"cleanup_issue": guard_error} if guard_error else {}),
    })
    if result is not None:
        shutil.rmtree(result)
    # Remove only the logs this worker opened; sibling logs remain intact.
    for name in ("stdout.log", "stderr.log"):
        (job_dir / name).unlink()
    job_dir.rmdir()
    if guard_error:
        raise ValueError(guard_error)
    return archive
