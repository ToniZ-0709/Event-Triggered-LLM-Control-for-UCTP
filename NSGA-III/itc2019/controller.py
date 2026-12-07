"""Shared review gate, action validation and monitoring for all ITC 2019 pipelines."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from pymoo.core.callback import Callback
from pymoo.core.population import Population

from .instance import Instance
from .nsga3 import _joint_improve_hard, _room_chain_repair, evaluation_count
from .operators import OPERATORS, OperatorProbe, apply_operator, inject_operator_candidate
from .neighborhood import adaptive_room_repair, distribution_neighborhood_repair
from .repair_policy import FailureBackoff, RepairSettings
from .regions import RegionBuilder, RegionCandidate, population_metrics
from .room_search import room_plateau_repair
from .scoring import evaluate, overlaps


_COORDINATED_INTERVAL = 5
_COORDINATED_PAIR_TRIALS = 8
_COORDINATED_ROUNDS = 3
FIXED_EXECUTION_BUDGET = 10
ABLATIONS = ("no_struct", "fixed_interval", "no_history")


@dataclass(frozen=True, slots=True)
class ControllerSettings:
    model: str | None
    review_interval: int = 10
    warmup_generations: int = 5
    stagnation_window: int = 5
    min_review_interval: int = 3
    max_review_interval: int = 20
    diversity_threshold: float = 0.20
    diversity_recovery_threshold: float = 0.30
    max_regions: int = 6
    region_size: int = 5
    max_operator_evaluations: int = 24
    recent_outcomes: int = 5
    api_timeout_seconds: float = 60.0
    max_output_tokens: int = 4096
    max_api_calls: int = 100
    max_reviews: int = 12
    provider: str = "gemini"
    ablation: str | None = None

    def __post_init__(self) -> None:
        if self.provider == "none":
            if self.model is not None or self.max_api_calls != 0:
                raise ValueError("Local controllers require no model and a zero API call limit")
        elif self.provider and isinstance(self.provider, str):
            if not self.model or self.max_api_calls < 1:
                raise ValueError("API controllers require a model and a positive API call limit")
        else:
            raise ValueError("Unknown controller provider")
        if self.ablation is not None:
            if self.ablation not in ABLATIONS:
                raise ValueError(f"Unknown controller ablation: {self.ablation!r}")
            if self.provider == "none":
                raise ValueError("Ablations require an LLM controller")
        positive = (self.review_interval, self.warmup_generations,
                    self.stagnation_window, self.min_review_interval,
                    self.max_review_interval, self.max_regions, self.region_size,
                    self.max_operator_evaluations, self.recent_outcomes,
                    self.max_output_tokens, self.max_reviews)
        if any(value < 1 for value in positive) or self.api_timeout_seconds <= 0:
            raise ValueError("Controller settings must be positive")
        if not self.min_review_interval <= self.review_interval <= self.max_review_interval:
            raise ValueError("Review interval must lie within min/max interval")
        if not 0 <= self.diversity_threshold <= 1:
            raise ValueError("Diversity threshold must lie in [0,1]")
        if not self.diversity_threshold <= self.diversity_recovery_threshold <= 1:
            raise ValueError("Diversity recovery must be at least the trigger threshold")

    def to_manifest_dict(self) -> dict[str, Any]:
        """Serialize controller settings, omitting default null ablation for Stage 2 manifest compatibility."""
        data = asdict(self)
        if data.get("ablation") is None:
            data.pop("ablation", None)
        return data


@dataclass(frozen=True, slots=True)
class ActionPlan:
    solution_id: str | None
    region_id: str | None
    boundary_id: str | None
    operator_id: str
    execution_budget: int
    next_review_interval: int


@dataclass(frozen=True, slots=True)
class ReviewDecision:
    plan: ActionPlan | None
    roles: list[dict]
    status: str
    probe: OperatorProbe | None = None
    probe_evaluations: int | None = None


def _progress_signal(quality: tuple[int, int]) -> tuple[str, int]:
    return ("hard", quality[0]) if quality[0] > 0 else ("feasible_total", quality[1])


def _format_quality(quality: tuple[int, int] | None) -> str:
    if quality is None:
        return "-/-"
    return f"{quality[0]}/{quality[1]}"


def _format_role_summary(record: dict) -> str:
    role = str(record.get("role") or "llm")
    status = str(record.get("status") or "unknown")
    if role == "random":
        return (f"random[pairs={record.get('valid_pairs', 0)} "
                f"chosen={record.get('chosen_index')}]")
    if role == "greedy":
        probes = record.get("probes") or []
        if not probes:
            return f"greedy[{status}]"
        probe_summary = ",".join(
            f"{item.get('operator_id')}:{item.get('evaluations', 0)}/{item.get('quota', 0)}"
            for item in probes)
        return f"greedy[region={record.get('region_id')} probes={probe_summary}]"
    parts = [status]
    tokens = record.get("total_tokens")
    if tokens is not None:
        parts.append(f"tok={tokens}")
    pacing = record.get("pacing_wait_seconds")
    if isinstance(pacing, (int, float)) and pacing > 0:
        parts.append(f"wait={pacing:.1f}s")
    latency = record.get("latency_seconds")
    if isinstance(latency, (int, float)) and latency > 0:
        parts.append(f"t={latency:.2f}s")
    return f"{role}[{' '.join(parts)}]"


def _format_repair_line(monitor: "BaselineMonitor", generation: int) -> str | None:
    sources = (("coordinated", monitor.coordinated_repair_events),
               ("room_plateau", monitor.room_plateau_events),
               ("room_chain", monitor.room_chain_events))
    items = []
    for label, events in sources:
        for event in events:
            if event.get("generation") != generation:
                continue
            status = event.get("status", "unknown")
            calls = event.get("scoring_calls", 0)
            src = event.get("source_hard")
            cand = event.get("candidate_hard")
            hard_delta = f" {src}->{cand}" if src is not None and cand is not None else ""
            items.append(f"{label}={status}{hard_delta}(calls={calls})")
    if not items:
        return None
    gen_tag = (f"{generation}/{monitor._max_generations}"
               if monitor._max_generations else str(generation))
    return f"  [repair @ gen {gen_tag}] " + " | ".join(items)


class BaselineMonitor(Callback):
    """Measure the same internal anytime signal across pipelines."""

    def __init__(self, instance: Instance, started: float,
                 time_limit_seconds: float | None, seed: int = 42,
                 repair_settings: RepairSettings | None = None) -> None:
        super().__init__()
        self.instance = instance
        self.started = started
        self.deadline = None if time_limit_seconds is None else started + time_limit_seconds
        self.repair_settings = repair_settings or RepairSettings()
        self.repair_backoff = FailureBackoff(self.repair_settings.failure_cooldown,
                                             self.repair_settings.max_failure_cooldown)
        self.room_repair_backoff_skips = 0
        self.seed = seed
        self.anytime_events: list[dict[str, Any]] = []
        self.best_choices: np.ndarray | None = None
        self.best_quality: tuple[int, int] | None = None
        self.room_chain_events: list[dict[str, Any]] = []
        self.room_chain_scoring_calls = 0
        self._last_room_chain_generation = -2
        self.coordinated_repair_events: list[dict[str, Any]] = []
        self.coordinated_repair_scoring_calls = 0
        self._coordinated_sources: set[str] = set()
        seed_bytes = hashlib.sha256(f"{instance.name}:{seed}:coordinated-repair".encode()).digest()
        self._coordinated_rng = np.random.default_rng(int.from_bytes(seed_bytes[:8], "big"))
        self.room_plateau_events: list[dict[str, Any]] = []
        self.room_plateau_scoring_calls = 0
        self._room_plateau_sources: set[str] = set()
        seed_bytes = hashlib.sha256(f"{instance.name}:{seed}:room-plateau".encode()).digest()
        self._room_plateau_rng = np.random.default_rng(int.from_bytes(seed_bytes[:8], "big"))
        self._progress_stream = None
        self._progress_logs: tuple[Path, ...] = ()
        self._progress_interval = 0
        self._max_generations: int | None = None
        self._last_logged_review_gen = -1
        self._last_logged_repair_gen = -1

    def configure_progress(self, *, stream=None,
                           log_paths: tuple[Path | str, ...] | list[Path | str] = (),
                           interval: int = 1,
                           max_generations: int | None = None) -> None:
        if interval < 0:
            raise ValueError("Progress interval must be non-negative")
        self._progress_stream = stream
        self._progress_logs = tuple(Path(path) for path in log_paths if path is not None)
        self._progress_interval = interval
        self._max_generations = max_generations

    def _emit_progress(self, *lines: str) -> None:
        filtered = [line for line in lines if line]
        if not filtered or (self._progress_stream is None and not self._progress_logs):
            return
        text = "\n".join(filtered) + "\n"
        if self._progress_stream is not None:
            self._progress_stream.write(text)
            flush = getattr(self._progress_stream, "flush", None)
            if callable(flush):
                flush()
        for path in self._progress_logs:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(text)

    def _format_generation_progress(self, metrics: dict) -> str:
        gen = metrics["generation"]
        gen_tag = f"{gen}/{self._max_generations}" if self._max_generations else str(gen)
        budget = metrics.get("evaluation_budget")
        eval_tag = (f"{metrics['evaluations']}/{budget}" if budget is not None
                    else str(metrics["evaluations"]))
        best_tag = _format_quality((metrics["best_observed_hard"],
                                    metrics["best_observed_internal_total"]))
        return (f"[gen {gen_tag}] eval={eval_tag} best={best_tag} "
                f"div={metrics['placement_diversity']:.2f} t={metrics['elapsed_seconds']:.1f}s")

    def remaining(self) -> float | None:
        return None if self.deadline is None else self.deadline - time.perf_counter()

    def remaining_evaluations(self, algorithm) -> int | None:
        limit = getattr(algorithm.problem, "evaluation_budget", None)
        return None if limit is None else max(0, limit - evaluation_count(algorithm))

    def _repair_budget_available(self, algorithm) -> bool:
        remaining = self.remaining_evaluations(algorithm)
        return remaining is None or remaining >= 8

    def _sync_incumbent(self, algorithm) -> tuple[int, int]:
        archive = algorithm.problem.incumbent
        if self.best_choices is not None:
            archive.observe(self.best_choices, self.best_quality)
        for individual in algorithm.pop:
            archive.observe(individual.X, (np.asarray(individual.G).reshape(-1)[0],
                                            np.asarray(individual.F).sum()))
        self.best_quality = archive.quality
        self.best_choices = archive.choices.copy()
        return self.best_quality

    def _maybe_coordinated_repair(self, algorithm) -> None:
        """Intensify the best incumbent around linked required constraints."""
        if not self._repair_budget_available(algorithm):
            return
        generation = int(algorithm.n_gen)
        if (generation < _COORDINATED_INTERVAL or
                generation % _COORDINATED_INTERVAL != 0 or
                (self.remaining() is not None and self.remaining() <= 10)):
            return
        hard = np.asarray(algorithm.pop.get("G"), dtype=float).reshape(-1)
        totals = np.asarray(algorithm.pop.get("F"), dtype=float).sum(axis=1)
        best_index = min(range(len(algorithm.pop)), key=lambda i: (hard[i], totals[i], i))
        source = np.asarray(algorithm.pop[best_index].X, dtype=np.int32).copy()
        if (self.best_choices is not None and self.best_quality is not None and
                self.best_quality < (int(hard[best_index]), int(totals[best_index]))):
            source = self.best_choices.copy()
        if self.best_quality is not None and self.best_quality[0] == 0:
            return
        source_key = hashlib.sha256(source.tobytes()).hexdigest()
        if source_key in self._coordinated_sources:
            return
        self._coordinated_sources.add(source_key)
        n = len(self.instance.classes)
        source_score = algorithm.problem.score_state(source)
        calls = [1]
        if (source_score.hard == 0 or source_score.hard_distributions == 0 or
                source_score.hard_distributions < source_score.room_conflicts):
            algorithm.evaluator.n_eval += calls[0]
            self.coordinated_repair_scoring_calls += calls[0]
            return
        started = time.perf_counter()
        repair_deadline = started + 5.0
        if self.deadline is not None:
            repair_deadline = min(repair_deadline, self.deadline - 3.0)
        working = source.copy()
        rounds = 0
        remaining_calls = self.remaining_evaluations(algorithm)
        candidate, group_stats = distribution_neighborhood_repair(
            self.instance, source, deadline=repair_deadline, seed=self.seed + generation,
            max_classes=self.repair_settings.neighborhood_classes,
            max_options=self.repair_settings.neighborhood_options, source_score=source_score,
            max_full_scoring_calls=min(4, remaining_calls - 2) if remaining_calls is not None else 4,
            score_fn=algorithm.problem.score_state)
        calls[0] += group_stats["full_scoring_calls"]
        if candidate is not None:
            working, rounds = candidate, 1
        for _ in range(0 if candidate is not None else _COORDINATED_ROUNDS):
            if time.perf_counter() >= repair_deadline:
                break
            if not _joint_improve_hard(self.instance, working, self._coordinated_rng,
                                       _COORDINATED_PAIR_TRIALS, calls,
                                       deadline=repair_deadline, score_fn=algorithm.problem.score_state,
                                       max_full_scoring_calls=algorithm.problem.remaining_scores(reserve=1)):
                break
            rounds += 1
        algorithm.evaluator.n_eval += calls[0]
        self.coordinated_repair_scoring_calls += calls[0]
        event = {"generation": generation, "source_hard": source_score.hard,
                 "source_hard_distributions": source_score.hard_distributions,
                 "source_room_conflicts": source_score.room_conflicts,
                 "rounds": rounds, "scoring_calls": calls[0], "neighborhood": group_stats,
                 "elapsed_seconds": round(time.perf_counter() - started, 3),
                 "status": "time_budget_exhausted" if time.perf_counter() >= repair_deadline
                 else "no_improvement"}
        if rounds:
            trial_pop = Population.new("X", working.reshape(1, -1))
            algorithm.evaluator.eval(algorithm.problem, trial_pop, algorithm=algorithm)
            candidate_hard = int(np.asarray(trial_pop.get("G")).reshape(-1)[0])
            event["candidate_hard"] = candidate_hard
            if candidate_hard < source_score.hard:
                candidate_quality = (candidate_hard, int(np.asarray(trial_pop.get("F")).sum()))
                if self.best_quality is None or candidate_quality < self.best_quality:
                    self.best_quality, self.best_choices = candidate_quality, working.copy()
                population_size = len(algorithm.pop)
                algorithm.pop = algorithm.survival.do(
                    algorithm.problem, Population.merge(algorithm.pop, trial_pop),
                    n_survive=population_size, random_state=algorithm.random_state)
                algorithm._set_optimum()
                selected = any(individual is trial_pop[0] for individual in algorithm.pop)
                event["status"] = "selected" if selected else "rejected_by_selection"
            else:
                event["status"] = "scoring_mismatch"
        self.coordinated_repair_events.append(event)

    def _maybe_room_plateau_repair(self, algorithm) -> None:
        """Search bounded neutral moves around room clashes or blocked rooms."""
        if not self._repair_budget_available(algorithm):
            return
        generation = int(algorithm.n_gen)
        if (generation < 5 or generation % 5 != 0 or
                (self.remaining() is not None and self.remaining() <= 10)):
            return
        hard = np.asarray(algorithm.pop.get("G"), dtype=float).reshape(-1)
        totals = np.asarray(algorithm.pop.get("F"), dtype=float).sum(axis=1)
        best_index = min(range(len(algorithm.pop)), key=lambda i: (hard[i], totals[i], i))
        source = np.asarray(algorithm.pop[best_index].X, dtype=np.int32).copy()
        if (self.best_choices is not None and self.best_quality is not None and
                self.best_quality < (int(hard[best_index]), int(totals[best_index]))):
            source = self.best_choices.copy()
        if (hard[best_index] == 0 or
                self.best_quality is not None and self.best_quality[0] == 0):
            return
        source_key = hashlib.sha256(source.tobytes()).hexdigest()
        if source_key in self._room_plateau_sources:
            return
        self._room_plateau_sources.add(source_key)
        started = time.perf_counter()
        n = len(self.instance.classes)
        source_score = algorithm.problem.score_state(source)
        self.room_plateau_scoring_calls += 1
        algorithm.evaluator.n_eval += 1
        if (source_score.room_conflicts + source_score.room_unavailable < 4 or
                source_score.hard <= self.repair_settings.near_feasible_hard):
            return
        repair_deadline = (None if self.deadline is None else
                           min(started + 5.0, self.deadline - 3.0))
        candidate, stats = room_plateau_repair(
            self.instance, source, self._room_plateau_rng,
            deadline=repair_deadline, source_score=source_score,
            max_full_scoring_calls=min(16, (self.remaining_evaluations(algorithm) or 18) - 2),
            score_fn=algorithm.problem.score_state)
        self.room_plateau_scoring_calls += stats["full_scoring_calls"]
        algorithm.evaluator.n_eval += stats["full_scoring_calls"]
        event = {"generation": generation, "source_hard": source_score.hard,
                 "source_room_conflicts": source_score.room_conflicts,
                 "source_room_unavailable": source_score.room_unavailable,
                 "source_hard_distributions": source_score.hard_distributions,
                 "search_steps": stats["steps"], "restarts": stats["restarts"],
                 "scoring_calls": 1 + stats["full_scoring_calls"],
                 "elapsed_seconds": round(time.perf_counter() - started, 3),
                 "status": "no_improvement"}
        if candidate is not None:
            trial_pop = Population.new("X", candidate.reshape(1, -1))
            algorithm.evaluator.eval(algorithm.problem, trial_pop, algorithm=algorithm)
            candidate_hard = int(np.asarray(trial_pop.get("G")).reshape(-1)[0])
            event["candidate_hard"] = candidate_hard
            if candidate_hard < source_score.hard:
                candidate_quality = (candidate_hard, int(np.asarray(trial_pop.get("F")).sum()))
                if self.best_quality is None or candidate_quality < self.best_quality:
                    self.best_quality, self.best_choices = candidate_quality, candidate.copy()
                population_size = len(algorithm.pop)
                algorithm.pop = algorithm.survival.do(
                    algorithm.problem, Population.merge(algorithm.pop, trial_pop),
                    n_survive=population_size, random_state=algorithm.random_state)
                algorithm._set_optimum()
                selected = any(individual is trial_pop[0] for individual in algorithm.pop)
                event["status"] = "selected" if selected else "rejected_by_selection"
            else:
                event["status"] = "scoring_mismatch"
        self.room_plateau_events.append(event)

    def _maybe_room_chain_repair(self, algorithm) -> None:
        """Release blocking classes, then use a small beam fallback with cooldown."""
        if not self._repair_budget_available(algorithm):
            return
        settings = self.repair_settings
        generation = int(algorithm.n_gen)
        if (generation < settings.interval or
                generation - self._last_room_chain_generation < settings.interval or
                (self.remaining() is not None and self.remaining() <= 0.5)):
            return
        hard = np.asarray(algorithm.pop.get("G"), dtype=float).reshape(-1)
        totals = np.asarray(algorithm.pop.get("F"), dtype=float).sum(axis=1)
        best_index = min(range(len(algorithm.pop)), key=lambda i: (hard[i], totals[i], i))
        source = np.asarray(algorithm.pop[best_index].X, dtype=np.int32).copy()
        source_hard = int(hard[best_index])
        if self.best_choices is not None and self.best_quality is not None and (
                self.best_quality < (int(hard[best_index]), int(totals[best_index]))):
            source = self.best_choices.copy()
            source_hard = self.best_quality[0]
        n = len(self.instance.classes)
        selected_times = [cls.times[int(source[index])]
                          for index, cls in enumerate(self.instance.classes)]
        selected_rooms = [None if cls.no_room else
                          cls.room_options[int(source[n + index])][0]
                          for index, cls in enumerate(self.instance.classes)]
        signatures = []
        room_conflicts = 0
        by_room: dict[str, list[int]] = defaultdict(list)
        for right, room_id in enumerate(selected_rooms):
            if room_id is None:
                continue
            if any(overlaps(selected_times[right], block)
                   for block in self.instance.rooms[room_id].unavailable):
                signatures.append(("unavailable", right))
            for left in by_room[room_id]:
                if overlaps(selected_times[left], selected_times[right]):
                    signatures.append(("room", left, right))
                    room_conflicts += 1
            by_room[room_id].append(right)
        if not signatures or source_hard > settings.near_feasible_hard:
            return
        source_key = hashlib.sha256(repr((source_hard, sorted(signatures))).encode()).hexdigest()
        if not self.repair_backoff.ready(source_key, generation):
            self.room_repair_backoff_skips += 1
            return
        self._last_room_chain_generation = generation
        search_started = time.perf_counter()
        local_deadline = search_started + settings.neighborhood_seconds
        if self.deadline is not None:
            local_deadline = min(local_deadline, self.deadline - 0.1)
        candidate, stats = adaptive_room_repair(
            self.instance, source, deadline=local_deadline, seed=self.seed,
            max_classes=settings.neighborhood_classes,
            max_options=settings.neighborhood_options,
            deterministic_limit=settings.neighborhood_deterministic_limit,
            score_fn=algorithm.problem.score_state)
        calls = stats["full_scoring_calls"]
        fallback_calls = 0
        remaining = self.remaining_evaluations(algorithm)
        fallback_budget = settings.fallback_evaluations if remaining is None else min(
            settings.fallback_evaluations, remaining - calls - 1)
        if candidate is None and fallback_budget >= 2:
            fallback_deadline = time.perf_counter() + settings.fallback_seconds
            if self.deadline is not None:
                fallback_deadline = min(fallback_deadline, self.deadline - 0.1)
            candidate, fallback_calls = _room_chain_repair(
                self.instance, source, max_evaluations=fallback_budget,
                max_depth=6, beam_width=12, max_placements_per_class=24,
                hard_slack=2, deadline=fallback_deadline, score_fn=algorithm.problem.score_state)
            calls += fallback_calls
        self.room_chain_scoring_calls += calls
        algorithm.evaluator.n_eval += calls
        event = {"generation": generation, "source_hard": source_hard,
                 "source_room_conflicts": room_conflicts,
                 "scoring_calls": calls,
                 "elapsed_seconds": round(time.perf_counter() - search_started, 3),
                 "neighborhood": stats, "fallback_scoring_calls": fallback_calls,
                 "status": "no_improvement"}
        if candidate is not None:
            trial_pop = Population.new("X", candidate.reshape(1, -1))
            algorithm.evaluator.eval(algorithm.problem, trial_pop, algorithm=algorithm)
            candidate_hard = int(np.asarray(trial_pop.get("G")).reshape(-1)[0])
            event["candidate_hard"] = candidate_hard
            if candidate_hard < source_hard:
                candidate_quality = (candidate_hard, int(np.asarray(trial_pop.get("F")).sum()))
                if self.best_quality is None or candidate_quality < self.best_quality:
                    self.best_quality, self.best_choices = candidate_quality, candidate.copy()
                population_size = len(algorithm.pop)
                algorithm.pop = algorithm.survival.do(
                    algorithm.problem, Population.merge(algorithm.pop, trial_pop),
                    n_survive=population_size, random_state=algorithm.random_state)
                algorithm._set_optimum()
                selected = any(individual is trial_pop[0] for individual in algorithm.pop)
                event["status"] = "selected" if selected else "rejected_by_selection"
            else:
                event["status"] = "scoring_mismatch"
        event["retry_after_generations"] = self.repair_backoff.record(
            source_key, generation, event["status"] in ("selected", "rejected_by_selection"))
        self.room_chain_events.append(event)

    def notify(self, algorithm, *, room_chain_checked: bool = False,
               room_plateau_checked: bool = False,
               coordinated_checked: bool = False) -> None:
        self._sync_incumbent(algorithm)
        if not coordinated_checked:
            self._maybe_coordinated_repair(algorithm)
        if not room_plateau_checked:
            self._maybe_room_plateau_repair(algorithm)
        if not room_chain_checked:
            self._maybe_room_chain_repair(algorithm)
        self._sync_incumbent(algorithm)
        metrics = population_metrics(
            algorithm, time.perf_counter() - self.started, self.remaining())
        metrics["stage_seconds_cumulative"] = {
            name: round(seconds, 3)
            for name, seconds in algorithm.problem.stage_seconds.items()
        }
        metrics["stage_candidates_cumulative"] = dict(algorithm.problem.stage_candidates)
        hard = np.asarray(algorithm.pop.get("G"), dtype=float).reshape(-1)
        totals = np.asarray(algorithm.pop.get("F"), dtype=float).sum(axis=1)
        best_index = min(range(len(algorithm.pop)), key=lambda i: (hard[i], totals[i], i))
        quality = (int(hard[best_index]), int(totals[best_index]))
        if self.best_quality is None or quality < self.best_quality:
            self.best_quality = quality
            self.best_choices = np.asarray(algorithm.pop[best_index].X, dtype=np.int32).copy()
        metrics["best_observed_hard"] = self.best_quality[0]
        metrics["best_observed_internal_total"] = self.best_quality[1]
        self.anytime_events.append(metrics)
        generation = metrics["generation"]
        repair_line = None
        if self._last_logged_repair_gen != generation:
            repair_line = _format_repair_line(self, generation)
            if repair_line is not None:
                self._emit_progress(repair_line)
                self._last_logged_repair_gen = generation
        should_log_gen = self._progress_interval > 0 and (
            generation <= 1 or
            generation % self._progress_interval == 0 or
            generation == self._max_generations or
            generation == self._last_logged_review_gen or
            repair_line is not None)
        if should_log_gen:
            self._emit_progress(self._format_generation_progress(metrics))
        if self.deadline is not None and time.perf_counter() >= self.deadline:
            algorithm.termination.terminate()
            algorithm.termination.update(algorithm)

    def report(self) -> dict[str, Any]:
        return {"generations_recorded": len(self.anytime_events),
                "time_limit_seconds": None if self.deadline is None else
                round(self.deadline - self.started, 3),
                "elapsed_seconds": round(time.perf_counter() - self.started, 3),
                "best_observed_hard": None if self.best_quality is None else self.best_quality[0],
                "best_observed_internal_total": None if self.best_quality is None else self.best_quality[1],
                "coordinated_repair_scoring_calls": self.coordinated_repair_scoring_calls,
                "coordinated_repair_events": self.coordinated_repair_events,
                "room_plateau_scoring_calls": self.room_plateau_scoring_calls,
                "room_plateau_events": self.room_plateau_events,
                "room_chain_scoring_calls": self.room_chain_scoring_calls,
                "room_repair_backoff_skips": self.room_repair_backoff_skips,
                "room_chain_events": self.room_chain_events}


class ControllerCallback(BaselineMonitor):
    """One reviewed intervention at a time; the solver owns every state change."""

    mode = "unspecified"
    requires_llm = True

    def __init__(self, instance: Instance, settings: ControllerSettings, client,
                 seed: int, started: float, time_limit_seconds: float | None,
                 repair_settings: RepairSettings | None = None) -> None:
        super().__init__(instance, started, time_limit_seconds, seed, repair_settings)
        self.settings = settings
        self.client = client
        self.region_builder = RegionBuilder(instance)
        seed_bytes = hashlib.sha256(f"{instance.name}:{seed}:operators".encode()).digest()
        self.rng = np.random.default_rng(int.from_bytes(seed_bytes[:8], "big"))
        self.next_review = settings.warmup_generations
        self.last_review = -settings.min_review_interval
        self.events: list[dict[str, Any]] = []
        self.outcomes: list[dict[str, Any]] = []
        self.progress_history: list[tuple[str, int]] = []
        self.last_progress_generation = 0
        self._stagnation_event_handled = False
        self._low_diversity_event_handled = False
        self.current_operator_limit = settings.max_operator_evaluations
        self.budget_skipped_reviews = 0
        self.best_observed: tuple[int, int] | None = None
        self.api_calls = self.input_tokens = self.output_tokens = 0
        self.api_latency_seconds = 0.0
        self.api_disabled = False
        self.api_disabled_reason: str | None = None
        self.api_failures: Counter = Counter()
        self.decision_failure: str | None = None
        self.thinking_tokens = self.total_native_tokens = self.cached_input_tokens = 0
        self.api_pacing_wait_seconds = 0.0
        self.models_returned: set[str] = set()
        self.interventions = self.selected_interventions = 0
        self.operator_scoring_rechecks = 0

    def decide(self, packet: dict) -> tuple[ActionPlan | None, list[dict], str]:
        raise NotImplementedError

    def _review(self, algorithm, packet: dict, regions: list[RegionCandidate]) -> ReviewDecision:
        return ReviewDecision(*self.decide(packet))

    def _format_generation_progress(self, metrics: dict) -> str:
        gen = metrics["generation"]
        gen_tag = f"{gen}/{self._max_generations}" if self._max_generations else str(gen)
        budget = metrics.get("evaluation_budget")
        eval_tag = (f"{metrics['evaluations']}/{budget}" if budget is not None
                    else str(metrics["evaluations"]))
        best_tag = _format_quality((metrics["best_observed_hard"],
                                    metrics["best_observed_internal_total"]))
        stag = gen - self.last_progress_generation
        return (f"[gen {gen_tag}] eval={eval_tag} best={best_tag} "
                f"div={metrics['placement_diversity']:.2f} stag={stag} t={metrics['elapsed_seconds']:.1f}s")

    def _fallback(self) -> ActionPlan:
        return ActionPlan(None, None, None, "no_op", 0, self.settings.review_interval)

    def _validate(self, plan: ActionPlan | None,
                  regions: list[RegionCandidate]) -> tuple[ActionPlan, RegionCandidate | None, str]:
        if plan is None:
            return self._fallback(), None, "missing_decision"
        s = self.settings
        if type(plan.next_review_interval) is not int or not (
                s.min_review_interval <= plan.next_review_interval <= s.max_review_interval):
            return self._fallback(), None, "invalid_review_interval"
        if plan.operator_id == "no_op":
            if (plan.solution_id is not None or plan.region_id is not None or
                    plan.boundary_id is not None or type(plan.execution_budget) is not int or
                    plan.execution_budget != 0):
                return self._fallback(), None, "invalid_no_op"
            effective_plan = (
                ActionPlan(plan.solution_id, plan.region_id, plan.boundary_id,
                           plan.operator_id, plan.execution_budget, s.review_interval)
                if s.ablation == "fixed_interval" else plan
            )
            return effective_plan, None, "valid_no_op"
        if plan.operator_id not in OPERATORS:
            return self._fallback(), None, "unknown_operator"
        if type(plan.execution_budget) is not int or not (
                1 <= plan.execution_budget <= self.current_operator_limit):
            return self._fallback(), None, "invalid_operator_budget"
        for region in regions:
            if (plan.solution_id, plan.region_id, plan.boundary_id) == (
                    region.solution_id, region.region_id, region.boundary_id):
                if plan.operator_id not in region.available_operators:
                    return self._fallback(), None, "operator_unavailable_in_region"
                effective_plan = (
                    ActionPlan(plan.solution_id, plan.region_id, plan.boundary_id,
                               plan.operator_id, plan.execution_budget, s.review_interval)
                    if s.ablation == "fixed_interval" else plan
                )
                return effective_plan, region, "valid_action"
        return self._fallback(), None, "unknown_region_or_boundary"

    def _trigger(self, metrics: dict) -> list[str]:
        generation = metrics["generation"]
        if metrics["stagnant_generations"] < self.settings.stagnation_window:
            self._stagnation_event_handled = False
        if metrics["placement_diversity"] > self.settings.diversity_recovery_threshold:
            self._low_diversity_event_handled = False
        if generation < self.settings.warmup_generations or (
                generation - self.last_review < self.settings.min_review_interval):
            return []
        reasons = []
        if generation >= self.next_review:
            reasons.append("deadline")
        if self.settings.ablation == "fixed_interval":
            return reasons
        if (metrics["stagnant_generations"] >= self.settings.stagnation_window and
                not self._stagnation_event_handled):
            reasons.append("stagnation")
        if (metrics["placement_diversity"] <= self.settings.diversity_threshold and
                not self._low_diversity_event_handled):
            reasons.append("low_diversity")
        return reasons

    def _public_solutions(self, regions: list[RegionCandidate]) -> dict[str, dict[str, Any]]:
        include_classes = self.settings.ablation != "no_struct"
        solutions: dict[str, dict[str, Any]] = {}
        for region in regions:
            sid = region.solution_id
            if sid not in solutions:
                entry: dict[str, Any] = {}
                if region.solution_hard is not None:
                    entry["hard"] = region.solution_hard
                if region.solution_total is not None:
                    entry["total"] = region.solution_total
                if region.unlocalized_penalties:
                    entry["unlocalized_penalties"] = region.unlocalized_penalties
                if include_classes:
                    entry["classes"] = {}
                solutions[sid] = entry
            if include_classes:
                classes = solutions[sid]["classes"]
                for summary in region.class_summaries:
                    class_id = summary["class_id"]
                    if class_id not in classes:
                        classes[class_id] = {k: v for k, v in summary.items() if k != "class_id"}
        if include_classes:
            for entry in solutions.values():
                if not entry["classes"]:
                    entry.pop("classes")
        return {sid: entry for sid, entry in solutions.items() if entry}

    def _public_region(self, region: RegionCandidate) -> dict[str, Any]:
        if self.settings.ablation != "no_struct":
            return region.public()
        return {
            "solution_id": region.solution_id,
            "region_id": region.region_id,
            "boundary_id": region.boundary_id,
            "class_count": len(region.class_ids),
            "boundary_class_count": len(region.boundary_class_ids),
            "hard_contribution": region.hard_contribution,
            "soft_contribution": region.soft_contribution,
            "available_operators": region.available_operators,
        }

    def _public_outcome(self, row: dict[str, Any]) -> dict[str, Any]:
        result: dict[str, Any] = {
            "generation": row["generation"],
            "operator_id": row["operator_id"],
            "validation": row["validation"],
        }
        for key in ("region_id", "boundary_id", "outcome",
                    "source_hard", "source_total", "best_trial_hard", "best_trial_total",
                    "best_hard_change"):
            if row[key] is not None:
                result[key] = row[key]
        if row["class_ids"] and self.settings.ablation != "no_struct":
            result["class_ids"] = row["class_ids"]
        for key in ("attempts", "evaluations", "best_internal_total_change"):
            if row[key]:
                result[key] = row[key]
        return result

    def _packet(self, metrics: dict, regions: list[RegionCandidate]) -> dict:
        s = self.settings
        solutions = self._public_solutions(regions)
        global_state: dict[str, Any] = {"generation": metrics["generation"]}
        if metrics.get("remaining_seconds") is not None:
            global_state["remaining_seconds"] = metrics["remaining_seconds"]
        if metrics.get("evaluation_budget") is not None:
            global_state["evaluation_budget"] = metrics["evaluation_budget"]
            global_state["remaining_evaluations"] = metrics["remaining_evaluations"]
        else:
            global_state["evaluations"] = metrics["evaluations"]
        global_state["population_size"] = metrics["population_size"]
        global_state["feasible_count"] = metrics["feasible_count"]
        if metrics["feasible_count"] > 0:
            global_state["feasible_nondominated_count"] = metrics["feasible_nondominated_count"]
        global_state["decision_diversity"] = metrics["decision_diversity"]
        global_state["placement_diversity"] = metrics["placement_diversity"]
        if metrics.get("reference_direction_coverage") is not None:
            global_state["reference_direction_coverage"] = metrics["reference_direction_coverage"]
        global_state["objective_distribution"] = metrics["objective_distribution"]
        global_state["incumbent_hard"] = metrics["incumbent_hard"]
        global_state["incumbent_internal_total"] = metrics["incumbent_internal_total"]
        best_in_solutions = any(
            entry.get("hard") == metrics["best_hard"] and entry.get("total") == metrics["best_internal_total"]
            for entry in solutions.values()
        )
        if not best_in_solutions:
            global_state["best_hard"] = metrics["best_hard"]
            global_state["best_internal_total"] = metrics["best_internal_total"]
        global_state["stagnant_generations"] = metrics["stagnant_generations"]
        global_state["reviews_used"] = len(self.events)
        global_state["max_reviews"] = s.max_reviews
        recent = ([] if s.ablation == "no_history" else
                  [self._public_outcome(row) for row in self.outcomes[-s.recent_outcomes:]])
        review_interval_range = ([s.review_interval, s.review_interval]
                                 if s.ablation == "fixed_interval"
                                 else [s.min_review_interval, s.max_review_interval])
        return {
            "instance": self.instance.name,
            "global": global_state,
            "solutions": solutions,
            "candidate_regions": [self._public_region(region) for region in regions],
            "recent_outcomes": recent,
            "allowed_actions": {
                "execution_budget": [1, self.current_operator_limit],
                "review_interval": review_interval_range,
            },
        }

    def _account_calls(self, role_records: list[dict]) -> None:
        for record in role_records:
            self.api_calls += record.get("api_requests", 1)
            if isinstance(record.get("model_returned"), str):
                self.models_returned.add(record["model_returned"])
            self.input_tokens += record.get("input_tokens") or 0
            self.output_tokens += record.get("output_tokens") or 0
            self.thinking_tokens += record.get("thinking_tokens") or 0
            self.total_native_tokens += record.get("total_tokens") or 0
            self.cached_input_tokens += record.get("cached_input_tokens") or 0
            self.api_pacing_wait_seconds += record.get("pacing_wait_seconds") or 0.0
            self.api_latency_seconds += record.get("latency_seconds") or 0.0
            status = record.get("status", "")
            if status.startswith("api_") and status != "api_deadline_skipped":
                self.api_failures[status] += 1
                self.api_disabled = True
                self.api_disabled_reason = status

    def notify(self, algorithm) -> None:
        self._sync_incumbent(algorithm)
        self._maybe_coordinated_repair(algorithm)
        self._maybe_room_plateau_repair(algorithm)
        self._maybe_room_chain_repair(algorithm)
        metrics = population_metrics(algorithm, time.perf_counter() - self.started,
                                     self.remaining())
        self.best_observed = self._sync_incumbent(algorithm)
        metrics["incumbent_hard"], metrics["incumbent_internal_total"] = self.best_observed
        progress_signal = _progress_signal(self.best_observed)
        if not self.progress_history or progress_signal != self.progress_history[-1]:
            self.last_progress_generation = metrics["generation"]
        self.progress_history.append(progress_signal)
        metrics["stagnant_generations"] = metrics["generation"] - self.last_progress_generation
        reasons = self._trigger(metrics)
        available = metrics.get("remaining_evaluations")
        if reasons and available is not None and available < 4:
            self.budget_skipped_reviews += 1
            reasons = []
        api_ready = not self.requires_llm or (
            not self.api_disabled and self.api_calls < self.settings.max_api_calls)
        if reasons and api_ready and (self.remaining() is None or self.remaining() > 0.1) and (
                len(self.events) < self.settings.max_reviews):
            self._stagnation_event_handled |= "stagnation" in reasons
            self._low_diversity_event_handled |= "low_diversity" in reasons
            prior_scoring_calls = self.region_builder.scoring_calls
            regions = self.region_builder.build(
                algorithm, self.settings.max_regions, self.settings.region_size)
            region_calls = self.region_builder.scoring_calls - prior_scoring_calls
            algorithm.evaluator.n_eval += region_calls
            metrics["evaluations"] += region_calls
            remaining_evaluations = metrics.get("remaining_evaluations")
            self.current_operator_limit = self.settings.max_operator_evaluations
            if remaining_evaluations is not None:
                remaining_evaluations -= region_calls
                self.current_operator_limit = min(self.current_operator_limit, remaining_evaluations - 1)
                metrics["remaining_evaluations"] = max(0, remaining_evaluations)
            packet = self._packet(metrics, regions)
            review_number = len(self.events) + 1
            budget = metrics.get("evaluation_budget")
            eval_tag = (f"{metrics['evaluations']}/{budget}" if budget is not None
                        else str(metrics["evaluations"]))
            self._emit_progress(
                f"[review #{review_number} @ gen {metrics['generation']} | {self.mode} | "
                f"trigger={','.join(reasons)} | eval={eval_tag} "
                f"best={_format_quality(self.best_observed)}]")
            review = self._review(algorithm, packet, regions)
            plan, region, validation = self._validate(review.plan, regions)
            if self.requires_llm:
                self._account_calls(review.roles)
                if not self.api_disabled and validation not in {"valid_action", "valid_no_op"}:
                    deadline_skipped = any(record.get("status") == "api_deadline_skipped" for record in review.roles)
                    if validation != "missing_decision":
                        self.decision_failure = validation
                    elif not deadline_skipped:
                        self.decision_failure = (review.status if review.status not in {"ok", "decision_received"}
                                                 else validation)
                if self.api_disabled or self.decision_failure:
                    algorithm.termination.force_termination = True
            outcome = None
            if region is not None and plan.operator_id != "no_op":
                self.interventions += 1
                if review.probe is not None:
                    outcome = inject_operator_candidate(algorithm, review.probe)
                else:
                    outcome = apply_operator(
                        algorithm, self.instance, region, plan.operator_id,
                        plan.execution_budget, self.rng, self.deadline)
                self.selected_interventions += int(outcome.selected)
                self.operator_scoring_rechecks += outcome.scoring_rechecks
                algorithm.evaluator.n_eval += outcome.scoring_rechecks
            after = population_metrics(algorithm, time.perf_counter() - self.started,
                                       self.remaining())
            self.best_observed = self._sync_incumbent(algorithm)
            after_progress = _progress_signal(self.best_observed)
            if after_progress != self.progress_history[-1]:
                self.last_progress_generation = metrics["generation"]
                self._stagnation_event_handled = False
            self.progress_history[-1] = after_progress
            event = {
                "generation": metrics["generation"], "trigger": reasons,
                "state": packet, "roles": review.roles,
                "decision_status": review.status, "validation": validation,
                "action": asdict(plan),
                "outcome": None if outcome is None else asdict(outcome),
                "population_after": {"best_hard": after["best_hard"],
                                     "best_internal_total": after["best_internal_total"]},
                "incumbent_after": {"hard": self.best_observed[0], "internal_total": self.best_observed[1]},
            }
            if review.probe_evaluations is not None:
                event["probe_evaluations"] = review.probe_evaluations
            if self.api_disabled or self.decision_failure:
                event["failure_at_utc"] = datetime.now(timezone.utc).isoformat()
            self.events.append(event)
            target = f"region={plan.region_id} " if plan.region_id is not None else ""
            roles_text = (" ".join(_format_role_summary(role) for role in review.roles)
                          if review.roles else "no_role_record")
            decision_line = (
                f"  decision: {target}op={plan.operator_id} budget={plan.execution_budget} "
                f"next_when={plan.next_review_interval} status={review.status}/{validation} | "
                f"{roles_text}")
            outcome_line = None
            if outcome is not None:
                before_quality = (metrics["incumbent_hard"], metrics["incumbent_internal_total"])
                after_tag = _format_quality(self.best_observed)
                delta_tag = (f"{_format_quality(before_quality)}->{after_tag}"
                             if self.best_observed != before_quality else after_tag)
                outcome_line = (f"  outcome: {outcome.status} best={delta_tag} "
                                f"evals={outcome.evaluations} rechecks={outcome.scoring_rechecks}")
            elif review.probe_evaluations:
                outcome_line = (f"  outcome: {review.status} probe_evals={review.probe_evaluations} "
                                f"best={_format_quality(self.best_observed)}")
            self._emit_progress(decision_line, *( (outcome_line,) if outcome_line else () ))
            self._last_logged_review_gen = metrics["generation"]
            hard_change = self.best_observed[0] - metrics["incumbent_hard"]
            report_hard_change = hard_change != 0 or (outcome is not None and metrics["incumbent_hard"] > 0)
            self.outcomes.append({"generation": metrics["generation"],
                                  "region_id": plan.region_id,
                                  "boundary_id": region.boundary_id if region is not None else None,
                                  "class_ids": region.class_ids if region is not None else (),
                                  "operator_id": plan.operator_id,
                                  "validation": validation,
                                  "outcome": None if outcome is None else outcome.status,
                                  "attempts": 0 if outcome is None else outcome.attempts,
                                  "evaluations": (review.probe_evaluations or 0)
                                  if outcome is None else outcome.evaluations,
                                  "elapsed_seconds": 0 if outcome is None else
                                  round(outcome.elapsed_seconds, 3),
                                  "source_hard": None if outcome is None else outcome.source_hard,
                                  "source_total": None if outcome is None else outcome.source_total,
                                  "best_trial_hard": None if outcome is None else outcome.best_trial_hard,
                                  "best_trial_total": None if outcome is None else outcome.best_trial_total,
                                  "best_hard_change": hard_change if report_hard_change else None,
                                  "best_internal_total_change": (
                                      self.best_observed[1] - metrics["incumbent_internal_total"])})
            self.last_review = metrics["generation"]
            self.next_review = metrics["generation"] + plan.next_review_interval
        super().notify(algorithm, room_chain_checked=True, room_plateau_checked=True,
                       coordinated_checked=True)

    def report(self) -> dict[str, Any]:
        base = super().report()
        intentional_no_op = sum(
            event["validation"] == "valid_no_op" and (
                not self.requires_llm or
                event["decision_status"] in {"decision_received", "inspector_no_target"})
            for event in self.events)
        no_op = sum(event["action"]["operator_id"] == "no_op" for event in self.events)
        base.update({"mode": self.mode,
                     "status": ("api_disabled" if self.api_disabled else
                                "invalid_decision" if self.decision_failure else "active"),
                     "completion_status": ("incomplete_api_failure" if self.api_failures else
                                           "incomplete_invalid_decision" if self.decision_failure else
                                           "no_api_calls" if self.requires_llm and self.api_calls == 0
                                           else "completed"),
                     "comparison_eligible": not self.api_failures and self.decision_failure is None and (
                         not self.requires_llm or self.api_calls > 0),
                     "provider": self.settings.provider,
                     "model": self.settings.model,
                     "models_returned": sorted(self.models_returned),
                     "reviews": len(self.events),
                     "budget_skipped_reviews": self.budget_skipped_reviews,
                     "no_op": no_op,
                     "model_no_op": intentional_no_op if self.requires_llm else 0,
                     "fallback_no_op": no_op - intentional_no_op,
                     "api_calls": self.api_calls,
                     "input_tokens": self.input_tokens,
                     "output_tokens": self.output_tokens,
                     "thinking_tokens": self.thinking_tokens,
                     "total_native_tokens": self.total_native_tokens,
                     "cached_input_tokens": self.cached_input_tokens,
                     "api_failures": dict(self.api_failures),
                     "decision_failure": self.decision_failure,
                     "api_disabled_reason": self.api_disabled_reason,
                     "api_pacing_wait_seconds": round(self.api_pacing_wait_seconds, 3),
                     "api_latency_seconds": round(self.api_latency_seconds, 3),
                     "api_disabled_after_configuration_error": (
                         self.api_disabled_reason == "api_configuration_error"),
                     "interventions": self.interventions,
                     "selected_interventions": self.selected_interventions})
        base["region_scoring_calls"] = self.region_builder.scoring_calls
        base["operator_scoring_rechecks"] = self.operator_scoring_rechecks
        if self.settings.ablation is not None:
            base["ablation"] = self.settings.ablation
        if not self.requires_llm:
            base["policy_no_op"] = intentional_no_op
        return base
