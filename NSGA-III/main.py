"""Run the ITC 2019 NSGA-III baseline on selected independent XML instances."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version as package_version
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import tempfile
import time
import uuid
import xml.etree.ElementTree as ET
import numpy as np
import pymoo

from itc2019.controller import ABLATIONS, BaselineMonitor, ControllerSettings, FIXED_EXECUTION_BUDGET
from itc2019.instance import Instance, load_instance
from itc2019.nsga3 import Config, evaluation_count, reference_directions, run
from itc2019.scoring import Score, evaluate, validate_sectioning
from itc2019.repair_policy import RepairSettings

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from providers.settings import THINKING_LEVEL_OPTIONS, load_experiment_settings, resolve_model_profile  # noqa: E402
from tools.interrupted_runs import recycle_directory  # noqa: E402


DEFAULT_DATASET = _REPO_ROOT / "Dataset_ITC2019"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run_settings(paths: list[Path], config: Config, args: argparse.Namespace) -> dict:
    source_root = Path(__file__).resolve().parent
    sources = ("main.py", "itc2019/instance.py", "itc2019/nsga3.py", "itc2019/scoring.py",
               "itc2019/controller.py", "itc2019/regions.py", "itc2019/operators.py",
               "itc2019/room_search.py", "itc2019/neighborhood.py", "itc2019/repair_policy.py",
               "itc2019/construction.py", "itc2019/sectioning.py")
    return {
        "instances": [{"file": path.name, "sha256": _sha256(path)}
                      for path in sorted(paths, key=lambda path: path.name)],
        "config": asdict(config),
        "repair": asdict(RepairSettings()),
        "solution_metadata": {"author": args.author, "institution": args.institution,
                              "country": args.country},
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "pymoo": pymoo.__version__, "ortools": package_version("ortools")},
        "solver_sources_sha256": {name: _sha256(source_root / name) for name in sources},
    }


def _run_id(settings: dict, config: Config) -> str:
    canonical = json.dumps(settings, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    fingerprint = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return (f"run_n{len(settings['instances'])}_p{config.population}_g{config.generations}"
            f"_r{config.partitions}_s{config.seed}_{fingerprint}")


def _check_existing_run(folder: Path, run_id: str, settings: dict) -> bool:
    if folder.is_symlink():
        raise FileExistsError(f"Refusing to replace a symlink: {folder}")
    if not folder.exists():
        return False
    manifest = folder / "run_config.json"
    if not folder.is_dir() or not manifest.is_file():
        raise FileExistsError(f"Existing output has no run_config.json; refusing to replace: {folder}")
    previous = json.loads(manifest.read_text(encoding="utf-8"))
    if previous.get("run_id") != run_id or previous.get("settings") != settings:
        raise FileExistsError(f"Existing output belongs to different settings: {folder}")
    return True


def _publish_run(staging: Path, folder: Path, run_id: str, settings: dict) -> bool:
    replacing = _check_existing_run(folder, run_id, settings)
    backup = folder.parent / f".{run_id}.previous-{uuid.uuid4().hex}" if replacing else None
    if backup is not None:
        folder.rename(backup)
    try:
        staging.rename(folder)
    except BaseException:
        if backup is not None:
            backup.rename(folder)
        raise
    if backup is not None:
        shutil.rmtree(backup)
    return replacing


def _paths(args: argparse.Namespace) -> list[Path]:
    if args.all and (args.instance or args.manifest):
        raise ValueError("Use --all or --instance/--manifest, not both")
    names: list[str] = list(args.instance)
    if args.manifest:
        names.extend(line.strip() for line in args.manifest.read_text(encoding="utf-8").splitlines()
                     if line.strip() and not line.lstrip().startswith("#"))
    if args.all:
        paths = sorted(args.dataset.glob("*.xml"))
    else:
        paths = []
        for name in dict.fromkeys(names):
            if Path(name).name != name:
                raise ValueError(f"Instance name must be a filename, not a path: {name}")
            path = args.dataset / (name if name.endswith(".xml") else name + ".xml")
            if not path.is_file():
                raise FileNotFoundError(path)
            paths.append(path)
    if not paths:
        raise ValueError("Select --instance NAME, --manifest FILE, or --all")
    return paths


def _write_solution(path: Path, instance: Instance, choices, score: Score,
                    assignments: dict[int, list[str]] | None, runtime: float,
                    author: str, institution: str, country: str,
                    technique: str = "NSGA-III") -> None:
    if score.hard != 0 or assignments is None:
        raise ValueError("Only a fully feasible, sectioned solution can be exported")
    root = ET.Element("solution", name=instance.name, runtime=f"{runtime:.3f}",
                      cores="1", technique=technique, author=author,
                      institution=institution, country=country)
    n = len(instance.classes)
    for index, cls in enumerate(instance.classes):
        chosen = cls.times[int(choices[index])]
        attributes = {"id": cls.id, "days": chosen.days, "start": str(chosen.start),
                      "weeks": chosen.weeks}
        if not cls.no_room:
            attributes["room"] = cls.room_options[int(choices[n + index])][0]
        element = ET.SubElement(root, "class", attributes)
        for student_id in sorted(assignments.get(index, [])):
            ET.SubElement(element, "student", id=student_id)
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def main(*, controller_factory=None, pipeline_root: Path | None = None,
         pipeline_name: str | None = None,
         controller_sources: tuple[Path, ...] = ()) -> None:
    pipeline_root = pipeline_root or Path(__file__).resolve().parent
    uses_llm = controller_factory is not None and getattr(controller_factory, "requires_llm", True)
    exp_settings = load_experiment_settings()
    solver_defaults = exp_settings.get("solver", {})
    repair_defaults = {**asdict(RepairSettings()), **exp_settings.get("repair", {})}
    ctrl_defaults = exp_settings.get("controller", {})
    llm_defaults = exp_settings.get("llm", {})

    parser = argparse.ArgumentParser(description=(
        f"Run the ITC 2019 {pipeline_name} pipeline" if pipeline_name else __doc__))
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--instance", action="append", default=[], help="XML stem or filename; repeatable")
    parser.add_argument("--manifest", type=Path, help="Text file with one XML stem or filename per line")
    parser.add_argument("--all", action="store_true", help="Run every XML file in --dataset")
    parser.add_argument("--inspect", action="store_true", help="Parse and summarize instances without optimizing")
    parser.add_argument("--output", type=Path, default=pipeline_root / "results_itc2019")
    parser.add_argument("--population", type=int, default=solver_defaults.get("population", 20))
    parser.add_argument("--generations", type=int, default=solver_defaults.get("generations", 200))
    parser.add_argument("--partitions", type=int, default=solver_defaults.get("partitions", 3))
    parser.add_argument("--seed", type=int, default=solver_defaults.get("seed", 17))
    parser.add_argument("--evaluations", type=int, default=solver_defaults.get("evaluations"),
                        help="Cap full search evaluations, including routine repair")
    parser.add_argument("--mutation-rate", type=float, default=solver_defaults.get("mutation_rate", 0.35))
    parser.add_argument("--mutation-fraction", type=float, default=solver_defaults.get("mutation_fraction", 0.01))
    parser.add_argument("--crossover-rate", type=float, default=solver_defaults.get("crossover_rate", 0.7))
    parser.add_argument("--initial-repair-steps", type=int, default=solver_defaults.get("initial_repair_steps", 12))
    parser.add_argument("--initial-pair-trials", type=int, default=solver_defaults.get("initial_pair_trials", 3))
    parser.add_argument("--inner-partitions", type=int, default=solver_defaults.get("inner_partitions"),
                        help="Add an inner reference-direction layer")
    parser.add_argument("--inner-scale", type=float, default=solver_defaults.get("inner_scale", 0.5))
    parser.add_argument("--offspring-repair-steps", type=int, default=solver_defaults.get("offspring_repair_steps", 8),
                        help="Hard-repair rounds for each generated offspring")
    parser.add_argument("--offspring-pair-trials", type=int, default=solver_defaults.get("offspring_pair_trials", 2),
                        help="Bounded joint-move attempts per offspring")
    parser.add_argument("--time-limit-seconds", type=float, default=solver_defaults.get("time_limit_seconds"),
                        help="Per-instance wall-clock limit for solver and controller")
    parser.add_argument("--stop-on-feasible", action="store_true",
                        help="Stop after a generation contains a candidate with zero hard violations")
    parser.add_argument("--quiet", action="store_true",
                        help="Suppress live progress output on stderr")
    parser.add_argument("--progress-interval", type=int, default=1,
                        help="Emit live generation progress every N generations (0 for reviews/repairs only)")
    parser.add_argument("--progress-log", type=Path,
                        help="Optional additional file path for appending live progress lines")
    parser.add_argument("--author", default=pipeline_name or "NSGA-III baseline")
    parser.add_argument("--institution", default="Ho Chi Minh City University of Technology")
    parser.add_argument("--country", default="Vietnam")
    for name, default in repair_defaults.items():
        parser.add_argument("--repair-" + name.replace("_", "-"), type=type(default), default=default,
                            help=f"Shared repair setting {name} (default: {default})")
    if controller_factory is not None:
        interval = getattr(controller_factory, "fixed_review_interval", None)
        parser.add_argument("--review-interval", type=int, choices=(interval,) if interval else None,
                            default=interval or ctrl_defaults.get("review_interval", 10),
                            help="Default controller review interval in generations")
    if uses_llm:
        parser.add_argument("--provider", help="Optional expected provider filter matching the selected model")
        parser.add_argument("--model", default=None,
                            help="Model profile name, model ID, or profile JSON path (default from settings/experiment.json)")
        parser.add_argument("--thinking-level", choices=THINKING_LEVEL_OPTIONS, default=None,
                            help="Reasoning effort override when supported by the selected model")
        parser.add_argument("--confirm-free-tier", action="store_true",
                            help="Confirm in provider console that credentials are on the Free Tier")
        parser.add_argument("--api-min-interval-seconds", type=float,
                            default=llm_defaults.get("min_request_interval_seconds", 10.0),
                            help="Pace API request starts; actual project quota must still be checked")
        parser.add_argument("--api-max-input-characters", type=int,
                            default=llm_defaults.get("max_input_characters", 60000))
        parser.add_argument("--api-timeout-seconds", type=float,
                            default=llm_defaults.get("api_timeout_seconds", 60.0))
        parser.add_argument("--max-output-tokens", type=int,
                            default=llm_defaults.get("max_output_tokens", 4096),
                            help="Model output token budget (including thinking tokens if used)")
        parser.add_argument("--max-api-calls", type=int, default=100)
        parser.add_argument("--ablation", choices=ABLATIONS, default=None,
                            help="Optional Stage 3 mechanism ablation mode")
    if controller_factory is not None:
        parser.add_argument("--warmup-generations", type=int, default=ctrl_defaults.get("warmup_generations", 5))
        parser.add_argument("--stagnation-window", type=int, default=ctrl_defaults.get("stagnation_window", 5))
        parser.add_argument("--min-review-interval", type=int, default=ctrl_defaults.get("min_review_interval", 3))
        parser.add_argument("--max-review-interval", type=int, default=ctrl_defaults.get("max_review_interval", 20))
        parser.add_argument("--diversity-threshold", type=float, default=ctrl_defaults.get("diversity_threshold", 0.20),
                            help="Trigger when timetable placement diversity falls below this fraction")
        parser.add_argument("--diversity-recovery-threshold", type=float,
                            default=ctrl_defaults.get("diversity_recovery_threshold", 0.30))
        parser.add_argument("--max-regions", type=int, default=ctrl_defaults.get("max_regions", 6))
        parser.add_argument("--region-size", type=int, default=ctrl_defaults.get("region_size", 5))
        parser.add_argument("--max-operator-evaluations", type=int,
                            default=ctrl_defaults.get("max_operator_evaluations", 24))
        parser.add_argument("--max-reviews", type=int, default=ctrl_defaults.get("max_reviews", 12),
                            help="Maximum number of review opportunities per instance")
    args = parser.parse_args()
    if args.time_limit_seconds is not None and args.time_limit_seconds <= 0:
        parser.error("--time-limit-seconds must be positive")
    if args.progress_interval < 0:
        parser.error("--progress-interval must be non-negative")
    paths = _paths(args)
    try:
        config = Config(args.population, args.generations, args.partitions, args.seed,
                        mutation_rate=args.mutation_rate, crossover_rate=args.crossover_rate,
                        offspring_repair_steps=args.offspring_repair_steps,
                        offspring_pair_trials=args.offspring_pair_trials,
                        initial_repair_steps=args.initial_repair_steps,
                        initial_pair_trials=args.initial_pair_trials,
                        mutation_fraction=args.mutation_fraction,
                        inner_partitions=args.inner_partitions, inner_scale=args.inner_scale,
                        evaluations=args.evaluations)
        if config.population < len(reference_directions(config)):
            raise ValueError("Population is smaller than the selected reference-direction set")
        repair_settings = RepairSettings(**{
            name: getattr(args, "repair_" + name) for name in asdict(RepairSettings())})
    except ValueError as exc:
        parser.error(str(exc))
    if args.inspect:
        for path in paths:
            instance = load_instance(path)
            print(json.dumps({"instance": instance.name, "path": str(path),
                              "classes": len(instance.classes), "rooms": len(instance.rooms),
                              "courses": len(instance.courses), "students": len(instance.students),
                              "distributions": len(instance.distributions)}))
        return

    controller_settings = None
    client = None
    if controller_factory is not None:
        try:
            model_profile = None
            if uses_llm:
                model_profile = resolve_model_profile(args.model, experiment_settings=exp_settings)
                if args.provider and args.provider != model_profile["provider"]:
                    raise ValueError(
                        f"--provider={args.provider!r} does not match selected model profile "
                        f"provider {model_profile['provider']!r}"
                    )
                model_profile = {
                    **model_profile,
                    "min_request_interval_seconds": args.api_min_interval_seconds,
                    "max_input_characters": args.api_max_input_characters,
                }
            controller_settings = ControllerSettings(
                model=model_profile["model"] if uses_llm else None,
                provider=model_profile["provider"] if uses_llm else "none",
                review_interval=args.review_interval,
                warmup_generations=args.warmup_generations,
                stagnation_window=args.stagnation_window,
                min_review_interval=args.min_review_interval,
                max_review_interval=args.max_review_interval,
                diversity_threshold=args.diversity_threshold,
                diversity_recovery_threshold=args.diversity_recovery_threshold,
                max_regions=args.max_regions,
                region_size=args.region_size,
                max_operator_evaluations=args.max_operator_evaluations,
                recent_outcomes=ctrl_defaults.get("recent_outcomes", 5),
                api_timeout_seconds=args.api_timeout_seconds if uses_llm else 60.0,
                max_output_tokens=args.max_output_tokens if uses_llm else ctrl_defaults.get("max_output_tokens", 4096),
                max_api_calls=args.max_api_calls if uses_llm else 0,
                max_reviews=args.max_reviews,
                ablation=args.ablation if uses_llm else None,
            )
            if uses_llm:
                from itc2019.llm import create_decision_client
                chosen_thinking = (
                    args.thinking_level
                    or os.environ.get("LLM_THINKING_LEVEL")
                    or (os.environ.get("GEMINI_THINKING_LEVEL") if model_profile["provider"] == "gemini" else None)
                    or None
                )
                client = create_decision_client(
                    model_profile,
                    thinking_level=chosen_thinking,
                    free_tier_confirmed=args.confirm_free_tier,
                    timeout_seconds=args.api_timeout_seconds,
                    max_output_tokens=args.max_output_tokens,
                )
        except (ValueError, RuntimeError) as exc:
            parser.error(str(exc))
    settings = _run_settings(paths, config, args)
    settings["repair"] = asdict(repair_settings)
    settings["time_limit_seconds"] = args.time_limit_seconds
    settings["stop_on_feasible"] = args.stop_on_feasible
    if controller_factory is not None:
        settings["pipeline"] = {"name": pipeline_name, "status": "active"}
        settings["controller"] = controller_settings.to_manifest_dict()
        if uses_llm:
            settings["llm"] = client.metadata()
            settings["environment"]["httpx"] = package_version("httpx")
        else:
            settings["controller"]["fixed_execution_budget"] = getattr(
                controller_factory, "fixed_execution_budget", FIXED_EXECUTION_BUDGET)
        settings["controller_sources_sha256"] = {
            str(source.resolve().relative_to(pipeline_root.parent.resolve())): _sha256(source)
            for source in controller_sources
        }
    run_id = _run_id(settings, config)
    args.output.mkdir(parents=True, exist_ok=True)
    run_folder = args.output.resolve() / run_id
    _check_existing_run(run_folder, run_id, settings)
    staging = Path(tempfile.mkdtemp(prefix=f".{run_id}.tmp-p{os.getpid()}-", dir=run_folder.parent))
    completion_status = "completed"
    interrupted = False
    try:
        summaries = []
        for path in paths:
            instance = load_instance(path)
            summary = {"instance": instance.name, "path": str(path), "classes": len(instance.classes),
                       "rooms": len(instance.rooms), "courses": len(instance.courses),
                       "students": len(instance.students), "distributions": len(instance.distributions)}
            started = time.perf_counter()
            folder = staging / instance.name
            folder.mkdir(parents=True, exist_ok=True)
            log_paths = [folder / "run.log"]
            if args.progress_log is not None:
                log_paths.append(args.progress_log)
            monitor = (controller_factory(instance, controller_settings, client,
                                          config.seed, started, args.time_limit_seconds,
                                          repair_settings=repair_settings)
                       if controller_factory is not None else
                       BaselineMonitor(instance, started, args.time_limit_seconds, config.seed,
                                       repair_settings))
            monitor.configure_progress(
                stream=None if args.quiet else sys.stderr,
                log_paths=log_paths,
                interval=args.progress_interval,
                max_generations=config.generations,
            )
            budget_text = "none" if config.evaluations is None else str(config.evaluations)
            monitor._emit_progress(
                f"[start] pipeline={pipeline_name or 'NSGA-III'} instance={instance.name} "
                f"seed={config.seed} budget={budget_text} gens={config.generations} "
                f"log={folder / 'run.log'}")
            choices, score, result = run(instance, config, callback=monitor,
                                         time_limit_seconds=args.time_limit_seconds,
                                         stop_on_feasible=args.stop_on_feasible)
            runtime = time.perf_counter() - started
            monitor._emit_progress(
                f"[done] instance={instance.name} best={score.hard}/{score.total} "
                f"evals={evaluation_count(result.algorithm)} feasible={score.hard == 0} "
                f"runtime={runtime:.2f}s")
            n = len(instance.classes)
            checked_score, assignments = evaluate(instance, choices[:n], choices[n:], keep_assignments=True)
            if checked_score != score:
                raise RuntimeError(f"Inconsistent final scoring on {instance.name}")
            report = monitor.report()
            monitor_keys = ("generations_recorded", "time_limit_seconds",
                            "elapsed_seconds", "best_observed_hard",
                            "best_observed_internal_total", "room_chain_scoring_calls",
                             "room_repair_backoff_skips",
                             "room_chain_events", "coordinated_repair_scoring_calls",
                             "coordinated_repair_events", "room_plateau_scoring_calls",
                             "room_plateau_events")
            summary.update({"runtime_seconds": runtime, "evaluations": evaluation_count(result.algorithm),
                            "evaluation_breakdown": {
                                "objective_and_monitor": int(result.algorithm.evaluator.n_eval),
                                "routine_repair": result.algorithm.problem.repair_scoring_calls,
                                "final_verification": 2,
                            },
                            "score_engine": result.algorithm.problem.engine.report(),
                            "sectioning_fallback": {k: {name: value for name, value in row.items() if name != "plan"}
                                                     for k, row in instance.sectioning_cache.items()},
                            "stage_timing": {
                                "seconds": {key: round(value, 3) for key, value in
                                            result.algorithm.problem.stage_seconds.items()},
                                "candidates": result.algorithm.problem.stage_candidates,
                            },
                            "feasible": score.hard == 0, "score": asdict(score), "config": asdict(config),
                            "stop_on_feasible": args.stop_on_feasible,
                            "selection_policy": "best_observed_lexicographic_hard_then_total",
                            "validation": {"internal_feasible": score.hard == 0,
                                           "official_status": "not_run"},
                            "run_id": run_id, "monitor": {
                                key: report[key] for key in monitor_keys}})
            if controller_factory is not None:
                summary["controller"] = {key: value for key, value in report.items()
                                         if key not in monitor_keys}
            (folder / "result.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            (folder / "anytime_trace.jsonl").write_text(
                "".join(json.dumps(event, ensure_ascii=False) + "\n"
                        for event in monitor.anytime_events), encoding="utf-8")
            if controller_factory is not None:
                (folder / "controller_trace.jsonl").write_text(
                    "".join(json.dumps(event, ensure_ascii=False) + "\n" for event in monitor.events),
                    encoding="utf-8")
            np.savez_compressed(folder / "choices.npz", time_indices=choices[:n], room_indices=choices[n:])
            if score.hard == 0:
                validate_sectioning(instance, assignments or {})
                _write_solution(folder / "solution.xml", instance, choices, score, assignments,
                                runtime, args.author, args.institution, args.country,
                                pipeline_name or "NSGA-III")
                (folder / "expected.json").write_text(json.dumps({
                    "instance": instance.name, "classes": len(instance.classes),
                    "score": asdict(score), "solution_sha256": _sha256(folder / "solution.xml"),
                    "dataset_sha256": _sha256(path), "weights": instance.weights,
                    "official_status": "not_run", "source": "solver_export",
                }, indent=2) + "\n", encoding="utf-8")
            print(json.dumps({"instance": instance.name, "hard": score.hard,
                              "weighted_total": score.total, "runtime_seconds": round(runtime, 2),
                              "solution_xml": score.hard == 0}))
            summaries.append(summary)
            if uses_llm:
                status = summary["controller"]["completion_status"]
                if status.startswith("incomplete_"):
                    completion_status = status
                    break

        (staging / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
        (staging / "run_config.json").write_text(json.dumps({
            "run_id": run_id, "settings": settings,
            "dataset_directory": str(args.dataset.resolve()),
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "completion_status": completion_status,
        }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        replaced = _publish_run(staging, run_folder, run_id, settings)
    except KeyboardInterrupt:
        interrupted = True
        raise SystemExit(130) from None
    finally:
        try:
            if client is not None:
                client.close()
        finally:
            if staging.exists():
                if interrupted:
                    recycle_directory(staging, run_folder.parent)
                else:
                    shutil.rmtree(staging)
    print(json.dumps({"run_id": run_id, "results_dir": str(run_folder),
                      "overwrote_existing": replaced}))
    if completion_status != "completed":
        print(f"Worker stopped with {completion_status}.", flush=True)
        raise SystemExit(3)


if __name__ == "__main__":
    main()
