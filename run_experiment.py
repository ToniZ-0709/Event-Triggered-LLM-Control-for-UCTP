"""Run ITC 2019 experiment jobs with an isolated solver budget and logs."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
from typing import BinaryIO

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from providers.settings import (
    DEFAULT_SETTINGS_PATH,
    THINKING_LEVEL_OPTIONS,
    load_experiment_settings,
    resolve_model_profile,
    resolve_thinking_level,
)
from providers.credential_pool import _try_lock
from tools import fixed_dr
from tools.run_failures import record_failed_job
from tools.interrupted_runs import INTERRUPT_CODES, recycle_abandoned_staging, recycle_directory, stop_worker

ENTRY = {"baseline": ROOT / "NSGA-III/main.py",
         "random": ROOT / "Random Controller/main.py",
         "fixed_dr": ROOT / "Fixed-DR Controller/main.py",
         "greedy": ROOT / "Greedy Controller/main.py",
         "single": ROOT / "Single-Agent Controller/main.py",
         "multi": ROOT / "Multi-Agent Controller/main.py"}
LLM_PIPELINES = {"single", "multi"}
ABLATIONS = ("no_struct", "fixed_interval", "no_history")
SOLVER_ONLY_KEYS = {"seed"}
LLM_SETTING_KEYS = {
    "model_profile",
    "model",
    "provider",
    "thinking_level",
    "free_tier_only",
    "min_request_interval_seconds",
    "max_input_characters",
    "api_timeout_seconds",
    "max_output_tokens",
}
CONTROLLER_SHARED_SKIP = {"recent_outcomes"}
API_CONTROLLER_FLAGS = {"api_timeout_seconds", "max_output_tokens", "max_api_calls", "thinking_level"}


def commands(profile: dict, *, pipeline: str, seed: int,
             instances: list[str], model: str | None, output: Path | None,
             confirm_free_tier: bool = False,
             thinking_level: str | None = None,
             model_profile: dict | None = None,
             ablation: str | None = None) -> list[list[str]]:
    if profile.get("schema_version") != 1:
        raise ValueError("Unsupported experiment profile schema")
    if ablation is not None:
        if ablation not in ABLATIONS:
            raise ValueError(f"Unknown ablation: {ablation!r}")
        if pipeline not in LLM_PIPELINES:
            raise ValueError("--ablation is only supported for LLM pipelines (single, multi)")
    selected = dict.fromkeys(instances or profile["instances"])
    result = []
    for instance in selected:
        if instance not in profile["instances"]:
            raise ValueError(f"Instance not configured in profile: {instance}")
        command = [sys.executable, str(ENTRY[pipeline]), "--instance", instance, "--seed", str(seed)]
        local = profile["instances"][instance]
        solver_and_limits = {key: value for key, value in local.items()
                             if not key.startswith("repair_") and key not in SOLVER_ONLY_KEYS}
        base_solver = {key: value for key, value in profile["solver"].items()
                       if key not in SOLVER_ONLY_KEYS}
        for key, value in {**base_solver, **solver_and_limits}.items():
            if value is not None:
                command.extend(("--" + key.replace("_", "-"), str(value)))
        local_repair = {key.removeprefix("repair_"): value for key, value in local.items()
                        if key.startswith("repair_")}
        for key, value in {**profile.get("repair", {}), **local_repair}.items():
            command.extend(("--repair-" + key.replace("_", "-"), str(value)))
        llm = profile.get("llm", {})
        controller = dict(profile["controller"])
        if pipeline == "fixed_dr":
            controller["review_interval"] = fixed_dr.INTERVAL
        if pipeline != "baseline":
            if pipeline in LLM_PIPELINES:
                controller["max_api_calls"] = controller["max_reviews"] * (2 if pipeline == "multi" else 1)
                for shared_key in ("api_timeout_seconds", "max_output_tokens"):
                    if shared_key not in controller and shared_key in llm:
                        controller[shared_key] = llm[shared_key]
            for key, value in controller.items():
                if key in CONTROLLER_SHARED_SKIP:
                    continue
                if pipeline not in LLM_PIPELINES and key in API_CONTROLLER_FLAGS:
                    continue
                command.extend(("--" + key.replace("_", "-"), str(value)))
        if pipeline in LLM_PIPELINES:
            try:
                resolved = model_profile or resolve_model_profile(model, experiment_settings=profile)
                provider = resolved["provider"]
                model_arg = resolved["model"]
                default_thinking = resolved.get("thinking_level")
            except ValueError:
                if model is None:
                    raise
                provider = llm.get("provider", "gemini")
                model_arg = model
                default_thinking = llm.get("thinking_level")
            command.extend(("--provider", provider, "--model", model_arg))
            chosen_thinking = thinking_level or (
                (default_thinking or controller.get("thinking_level"))
                if provider == "gemini"
                else default_thinking
            )
            if chosen_thinking:
                command.extend(("--thinking-level", chosen_thinking))
            command.extend(("--api-min-interval-seconds",
                            str(llm.get("min_request_interval_seconds", 10.0))))
            command.extend(("--api-max-input-characters",
                            str(llm.get("max_input_characters", 60000))))
            if ablation is not None:
                command.extend(("--ablation", ablation))
            if confirm_free_tier:
                command.append("--confirm-free-tier")
        if output:
            command.extend(("--output", str(output.resolve() / pipeline)))
        result.append(command)
    return result


def show_progress(log: BinaryIO, label: str, *, finished: bool) -> None:
    while True:
        start = log.tell()
        line = log.readline()
        if not line:
            return
        if not finished and not line.endswith(b"\n"):
            log.seek(start)
            return
        text = line.decode("utf-8", errors="replace").rstrip("\r\n")
        print(f"[{label}] {text}", file=sys.stderr, flush=True)


@lru_cache(maxsize=None)
def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sources_match(root: Path, hashes: dict, required: str) -> bool:
    if required not in {name.replace("\\", "/") for name in hashes}:
        return False
    for name, digest in hashes.items():
        source = (root / name.replace("\\", "/")).resolve()
        if not source.is_relative_to(root) or not source.is_file() or _file_sha256(source) != digest:
            return False
    return True


def _requested_settings(method: str, flags: dict, defaults: dict,
                        *, model_profile: dict | None = None) -> dict | None:
    """Decode the options emitted by commands(), including the worker's defaults."""
    remaining = dict(flags)
    remaining.pop("--output", None)
    remaining.pop("--instance")

    def read_group(group: dict, prefix: str = "") -> dict:
        values = {}
        for key, default in group.items():
            option = "--" + prefix + key.replace("_", "-")
            values[key] = json.loads(remaining.pop(option)) if option in remaining else default
        return values

    solver = read_group(defaults["solver"])
    time_limit = solver.pop("time_limit_seconds")
    settings = {
        "config": solver, "repair": read_group(defaults["repair"], "repair-"),
        "time_limit_seconds": time_limit, "stop_on_feasible": False,
    }
    if method != "baseline":
        controller = {**defaults["controller"], "api_timeout_seconds": 60.0, "max_output_tokens": 4096}
        if method in LLM_PIPELINES:
            llm = defaults.get("llm", {})
            controller = {**controller, "api_timeout_seconds": llm.get("api_timeout_seconds", 60.0),
                          "max_output_tokens": llm.get("max_output_tokens", 4096), "max_api_calls": 100}
            model_id = remaining.pop("--model")
            model = model_profile or resolve_model_profile(model_id, experiment_settings=defaults)
            provider = remaining.pop("--provider")
            level = remaining.pop("--thinking-level", model.get("thinking_level"))
            expected_llm = read_group({
                "min_interval_seconds": llm.get("min_request_interval_seconds", 10.0),
                "max_input_characters": llm.get("max_input_characters", 60_000),
            }, "api-")
            settings["llm"] = {
                "provider": provider, "model": model["model"], "free_tier_only": model["free_tier_only"],
                "min_request_interval_seconds": expected_llm["min_interval_seconds"],
                "max_input_characters": expected_llm["max_input_characters"],
            }
            if level is not None:
                settings["llm"]["thinking_level"] = level
            if provider == "gemini":
                settings["llm"]["quota"] = {key: model["quota"].get(key) for key in (
                    "daily_requests", "minute_requests", "minute_input_tokens")}
            ablation = remaining.pop("--ablation", None)
            if ablation is not None and ablation not in ABLATIONS:
                return None
            controller = {**read_group(controller), "model": model["model"], "provider": provider}
            if ablation is not None:
                controller["ablation"] = ablation
        else:
            controller = {
                **read_group(controller),
                "model": None,
                "provider": "none",
                "max_api_calls": 0,
                "fixed_execution_budget": fixed_dr.BUDGET if method == "fixed_dr" else 10,
            }
        settings["controller"] = controller
    return settings if not remaining else None


@lru_cache(maxsize=2)
def _result_environment(uses_llm: bool) -> dict:
    packages = ("numpy", "pymoo", "ortools", "httpx") if uses_llm else ("numpy", "pymoo", "ortools")
    return {"python": platform.python_version(), **{pkg: version(pkg) for pkg in packages}}


def requested_result(method: str, command: list[str], defaults: dict,
                     *, model_profile: dict | None = None) -> tuple[Path, Path, dict, dict] | None:
    """Get the output path and settings that identify the requested cell."""
    raw_options = [item for item in command[2:] if item != "--confirm-free-tier"]
    try:
        flags = dict(zip(raw_options[::2], raw_options[1::2], strict=True))
        output = Path(flags.get("--output", ENTRY[method].parent / "results_itc2019"))
        expected = _requested_settings(method, flags, defaults, model_profile=model_profile)
        if expected is None:
            return None
        expected_llm = expected.pop("llm", {})
        instance = flags["--instance"]
        filename = instance if instance.endswith(".xml") else instance + ".xml"
        if Path(filename).name != filename:
            return None
        dataset = ROOT / "Dataset_ITC2019" / filename
        expected["instances"] = [{"file": filename, "sha256": _file_sha256(dataset)}]
        expected["environment"] = _result_environment(method in LLM_PIPELINES)
    except (OSError, ValueError, KeyError, ImportError):
        return None
    return output, dataset, expected, expected_llm


def matches_result(method: str, folder: Path, previous: dict, dataset: Path,
                   expected: dict, expected_llm: dict) -> bool:
    """Check the published artifacts and settings used by campaign resume."""
    if previous["run_id"] != folder.name or previous["completion_status"] != "completed":
        return False
    settings = previous["settings"]
    if any(settings.get(key) != value for key, value in expected.items()):
        return False
    llm = settings.get("llm", {})
    if not isinstance(llm, dict) or any(llm.get(key) != value for key, value in expected_llm.items()):
        return False
    if method == "baseline" and "controller" in settings:
        return False
    row, = json.loads((folder / "summary.json").read_bytes())
    if row["run_id"] != folder.name or row["instance"] != dataset.stem:
        return False
    if not (folder / dataset.stem / "choices.npz").is_file():
        return False
    controller = row.get("controller", {})
    if method == "fixed_dr":
        return (settings.get("pipeline", {}).get("name") == fixed_dr.PIPELINE
                and isinstance(controller, dict) and controller.get("mode") == method
                and controller.get("completion_status") == "completed"
                and controller.get("api_calls") == 0
                and controller.get("comparison_eligible") is True
                and (expected["config"]["evaluations"] is None
                     or row.get("evaluations") == expected["config"]["evaluations"])
                and (folder / dataset.stem / "controller_trace.jsonl").is_file())
    return method not in LLM_PIPELINES or (
        isinstance(controller, dict) and controller.get("comparison_eligible") is True)


def completed_output(method: str, command: list[str], defaults: dict) -> tuple[Path, bool] | None:
    """Find a published result for this cell and indicate whether the sources still match."""
    requested = requested_result(method, command, defaults)
    if requested is None:
        return None
    output, dataset, expected, expected_llm = requested
    older_result = None
    for manifest in sorted(output.glob("run_*/run_config.json")):
        folder = manifest.parent
        try:
            previous = json.loads(manifest.read_bytes())
            if not matches_result(method, folder, previous, dataset, expected, expected_llm):
                continue
            settings = previous["settings"]
            solver_matches = _sources_match(ROOT / "NSGA-III", settings["solver_sources_sha256"], "main.py")
            controller_matches = method == "baseline" or _sources_match(
                ROOT, settings["controller_sources_sha256"], ENTRY[method].relative_to(ROOT).as_posix())
            if solver_matches and controller_matches:
                return folder, True
            if older_result is None:
                older_result = folder, False
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return older_result


@dataclass
class RunningJob:
    method: str
    instance: str
    args: list[str]
    directory: Path
    log: BinaryIO | None

    def option(self, flag: str, default=None):
        return self.args[self.args.index(flag) + 1] if flag in self.args else default

    @property
    def label(self):
        return f"{self.method}/{self.instance}"

    def recycle_interrupted(self, log_dir: Path):
        output = Path(self.option("--output", ENTRY[self.method].parent / "results_itc2019"))
        recycle_abandoned_staging(output)
        recycle_directory(self.directory, log_dir)


def run_parallel(work: list[tuple[str, list[str]]], *, workers: int, log_root: Path,
                 live: bool = False, failure_report: Path | None = None) -> int:
    """Fill worker slots while allowing at most one active LLM job in this batch."""
    log_root.mkdir(parents=True, exist_ok=True)
    log_dir = Path(tempfile.mkdtemp(prefix="batch-", dir=log_root.resolve()))
    print(f"Worker logs: {log_dir}", flush=True)
    pending = list(enumerate(work, 1))
    running: dict[subprocess.Popen, RunningJob] = {}
    report = (failure_report or log_root.parent / "run_failures.jsonl").resolve()
    child_env = {**os.environ, "PYTHONIOENCODING": "utf-8"} if live else None
    failure = 0
    try:
        while running or (pending and not failure):
            for process, job in list(running.items()):
                code = process.poll()
                if job.log is not None:
                    show_progress(job.log, job.label, finished=code is not None)
                if code is not None:
                    del running[process]
                    if job.log is not None:
                        job.log.close()
                    if code in INTERRUPT_CODES:
                        job.recycle_interrupted(log_dir)
                    elif code and code != 3:
                        output = Path(job.option("--output", ENTRY[job.method].parent / "results_itc2019"))
                        recycle_abandoned_staging(output)
                    if code == 3:
                        try:
                            archive = record_failed_job(
                                report, job.directory,
                                Path(job.option("--output", ENTRY[job.method].parent / "results_itc2019")),
                                job.method, Path(job.instance).stem, int(job.option("--seed")),
                                job.option("--model"), code,
                            )
                            print(f"[diagnostics] [{job.label}] {report} ({archive.name})", flush=True)
                        except (OSError, ValueError, KeyError, TypeError) as exc:
                            print(f"[cleanup error] [{job.label}] {exc}", file=sys.stderr, flush=True)
                    print(f"[exit {code}] {job.label}", flush=True)
                    if code and not failure:
                        failure = code

            while not failure and len(running) < workers:
                api_busy = any(job.method in LLM_PIPELINES for job in running.values())
                # Give a waiting LLM job the next free slot so offline jobs
                # can overlap its API waits.
                index = None if api_busy else next(
                    (i for i, (_, (method, _)) in enumerate(pending) if method in LLM_PIPELINES),
                    None)
                if index is None:
                    index = next((i for i, (_, (method, _)) in enumerate(pending)
                                  if method not in LLM_PIPELINES), None)
                if index is None:
                    break
                ordinal, (method, command) = pending.pop(index)
                instance = command[command.index("--instance") + 1]
                label = f"{method}/{instance}"
                job_dir = log_dir / f"{ordinal:03d}-{method}"
                job_dir.mkdir()
                progress_log = job_dir / "stderr.log"
                with (job_dir / "stdout.log").open("wb") as stdout, progress_log.open("wb") as stderr:
                    log = progress_log.open("rb") if live else None
                    try:
                        process = subprocess.Popen(command, cwd=ROOT, env=child_env,
                                                   stdout=stdout, stderr=stderr)
                    except BaseException:
                        if log is not None:
                            log.close()
                        raise
                    running[process] = RunningJob(method, instance, command, job_dir, log)
                print(f"[start] {label} -> {progress_log}", flush=True)
            if running:
                time.sleep(0.1)
    except KeyboardInterrupt:
        for process, job in list(running.items()):
            was_running = process.poll() is None
            try:
                code = stop_worker(process) if was_running else process.returncode
            except (OSError, subprocess.SubprocessError) as exc:
                print(f"[cleanup deferred] [{job.label}] {type(exc).__name__}", file=sys.stderr, flush=True)
                continue
            del running[process]
            if job.log is not None:
                job.log.close()
            if code in INTERRUPT_CODES or (was_running and code not in (0, 3)):
                job.recycle_interrupted(log_dir)
        if log_dir.exists() and not any(log_dir.iterdir()):
            recycle_directory(log_dir, log_dir.parent)
        return 130
    finally:
        for process, job in list(running.items()):
            if process.poll() is None:
                try:
                    stop_worker(process)
                except (OSError, subprocess.SubprocessError) as exc:
                    print(f"[cleanup deferred] [{job.label}] {type(exc).__name__}",
                          file=sys.stderr, flush=True)
            if job.log is not None:
                job.log.close()
    if failure in INTERRUPT_CODES and log_dir.exists() and not any(log_dir.iterdir()):
        recycle_directory(log_dir, log_dir.parent)
    return failure


def run_serial(method: str, command: list[str]) -> int:
    """Run a console-attached job while reclaiming its abandoned staging on interruption."""
    print(subprocess.list2cmdline(command), flush=True)
    process = subprocess.Popen(command, cwd=ROOT)
    output = Path(command[command.index("--output") + 1]) if "--output" in command else (
        ENTRY[method].parent / "results_itc2019")
    try:
        code = process.wait()
    except KeyboardInterrupt:
        try:
            stop_worker(process)
        except (OSError, subprocess.SubprocessError) as exc:
            print(f"[cleanup deferred] [{method}] {type(exc).__name__}", file=sys.stderr, flush=True)
        if process.poll() is not None:
            recycle_abandoned_staging(output)
        return 130
    if code in INTERRUPT_CODES or (code and code != 3):
        recycle_abandoned_staging(output)
    return code


def main() -> int:
    defaults = load_experiment_settings()
    default_seed = int(defaults.get("solver", {}).get("seed", 17))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=DEFAULT_SETTINGS_PATH)
    parser.add_argument("--pipeline", choices=ENTRY, action="append",
                        help="Pipeline to run (repeatable, default: baseline)")
    parser.add_argument("--fixed-dr-campaign", action="store_true",
                        help="Extend the main set with the 12 confirmation instances for Fixed-DR")
    parser.add_argument("--workers", type=int, default=1,
                        help="Maximum simultaneous jobs (default: 1, at most one LLM job)")
    parser.add_argument("--live", action="store_true",
                        help="Show each job's progress in this terminal as well as its log")
    parser.add_argument("--seed", type=int, default=default_seed)
    parser.add_argument("--instance", action="append", default=[])
    parser.add_argument("--model", help="Model profile name, model ID, or profile JSON path")
    parser.add_argument("--thinking-level", choices=THINKING_LEVEL_OPTIONS)
    parser.add_argument("--ablation", choices=ABLATIONS, default=None,
                        help="Optional mechanism ablation mode (single/multi only)")
    parser.add_argument("--confirm-free-tier", action="store_true",
                        help="Pass only after checking the API credentials are on Free Tier")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--failure-report", type=Path, help="Append worker failures to this JSONL file")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--rerun", action="store_true", help="Run matching completed cells again")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    try:
        profile = load_experiment_settings(args.profile)
        requested_model = args.model or os.environ.get("LLM_MODEL") or os.environ.get("GEMINI_MODEL")
        pipelines = list(dict.fromkeys(args.pipeline or ["baseline"]))
        if args.fixed_dr_campaign:
            if pipelines != ["fixed_dr"]:
                parser.error("--fixed-dr-campaign requires --pipeline fixed_dr alone")
            profile = fixed_dr.campaign_profile(profile)
        resolved_model = (
            resolve_model_profile(requested_model, experiment_settings=profile)
            if any(method in LLM_PIPELINES for method in pipelines)
            else None
        )
        requested_thinking = (
            args.thinking_level
            or os.environ.get("LLM_THINKING_LEVEL")
            or (
                os.environ.get("GEMINI_THINKING_LEVEL")
                if resolved_model is not None and resolved_model.get("provider") == "gemini"
                else None
            )
            or None
        )
        if resolved_model is not None:
            requested_thinking = resolve_thinking_level(resolved_model, requested_thinking)
        work = [
            (method, command)
            for method in pipelines
            for command in commands(profile, pipeline=method, seed=args.seed,
                                    instances=args.instance,
                                    model=requested_model,
                                    output=args.output, confirm_free_tier=args.confirm_free_tier,
                                    thinking_level=requested_thinking,
                                    ablation=args.ablation)
        ]
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    try:
        output = args.output or ROOT / "ExperimentResult"
        if not args.dry_run:
            output.mkdir(parents=True, exist_ok=True)
        lock = nullcontext(True) if args.dry_run else _try_lock(output / ".experiment.lock")
        with lock as locked:
            if not locked:
                parser.exit(2, f"An experiment already owns this output directory: {output}\n")
            if not args.dry_run:
                for method in pipelines:
                    recycle_abandoned_staging(
                        output / method if args.output else ENTRY[method].parent / "results_itc2019")
            if not args.rerun:
                pending = []
                for method, command in work:
                    previous = completed_output(method, command, defaults)
                    if previous is None:
                        pending.append((method, command))
                    else:
                        folder, sources_match = previous
                        instance = command[command.index("--instance") + 1]
                        note = "" if sources_match else " (recorded source hashes differ)"
                        print(f"[skip completed] {method}/{instance} -> {folder}{note}", flush=True)
                work = pending
            if not work:
                print("All requested cells are complete.", flush=True)
            if work and not args.dry_run and (
                args.workers > 1 or args.live or args.failure_report or any(method in LLM_PIPELINES for method, _ in work)
            ):
                report_option = {"failure_report": args.failure_report} if args.failure_report else {}
                return run_parallel(work, workers=args.workers, log_root=output / "logs", live=args.live,
                                    **report_option)
            for method, command in work:
                if args.dry_run:
                    print(subprocess.list2cmdline(command), flush=True)
                else:
                    result = run_serial(method, command)
                    if result:
                        return result
    except KeyboardInterrupt:
        return 130
    except OSError as exc:
        parser.exit(1, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
