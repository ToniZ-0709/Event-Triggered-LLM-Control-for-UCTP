"""Read-only PowerShell campaign dashboard."""

import argparse
from datetime import datetime, timezone
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import fixed_dr
from run_experiment import LLM_PIPELINES, commands, matches_result, requested_result
from providers.cloudflare_pool import USAGE_PATH as CLOUDFLARE_USAGE_PATH, read_accounts
from providers.credential_pool import ENV_PATH
from providers.gemini_pool import (FLASH_LITE, HYDROGEN, HYDROGEN_LEGACY_USAGE, PACIFIC,
                                   legacy_hydrogen_requests, read_gemini_keys)
from providers.settings import load_experiment_settings, resolve_model_profile

HYDROGEN_USAGE_PATH = ROOT / "tmp" / "gemini" / HYDROGEN / "usage.json"
FLASH_LITE_USAGE_PATH = ROOT / "tmp" / "gemini" / FLASH_LITE / "usage.json"
DEFAULT_CLOUDFLARE_REQS_PER_ACCOUNT = 36.0

MODEL_LABELS = {
    "gemini_flash_lite": "Flash Lite High",
    "gemini_flash_lite_low": "Flash Lite Low",
    "gemini_hydrogen": "Hydrogen",
    "cloudflare_llama": "Llama",
    "cloudflare_mistral": "Mistral",
}

ABLATION_SPECS = {
    "no_struct": ("Ablation / No-Struct", "no-struct"),
    "fixed_interval": ("Ablation / Fixed-Interval", "fixed-interval"),
    "no_history": ("Ablation / No-History", "no-history"),
}


def cell_matcher(profile, method, output, model_profile, thinking, ablation=None):
    @lru_cache(maxsize=None)
    def expected(seed, instance):
        command, = commands(profile, pipeline=method, seed=seed, instances=[instance],
                            model=None, output=output, thinking_level=thinking,
                            model_profile=model_profile, ablation=ablation)
        return requested_result(method, command, profile, model_profile=model_profile)
    return expected


def campaign_rows(profile, output, variants):
    cells = {(seed, Path(instance).stem): instance
             for seed in profile["provenance"]["seeds"] for instance in profile["instances"]}
    model_profiles = {model: resolve_model_profile(model, experiment_settings=profile) for model, _, _ in variants}
    for method in profile["provenance"]["pipeline_order"]:
        options = variants if method in LLM_PIPELINES else [(None, "", None)]
        for model, directory, thinking in options:
            variant_root = output / directory
            label = method.capitalize()
            if model:
                label += f" / {MODEL_LABELS.get(model, directory)}"
            expected = cell_matcher(profile, method, variant_root, model_profiles.get(model), thinking)
            yield label, method, (variant_root / method).resolve(), cells, expected


def fixed_dr_rows(base, output):
    profile = fixed_dr.campaign_profile(base)
    expected = cell_matcher(profile, "fixed_dr", output, None, None)
    for label, instances in (("Main", base["instances"]), ("Held-out", fixed_dr.HELD_OUT)):
        cells = {(seed, name): name for seed in profile["provenance"]["seeds"] for name in instances}
        yield f"Fixed-DR / {label}", "fixed_dr", (output / "fixed_dr").resolve(), cells, expected


def ablation_campaign_rows(ablations_profile, output):
    """Build ablation reference row and ablation progress rows."""
    provenance = ablations_profile["provenance"]
    seeds = provenance["seeds"]
    method = provenance.get("base_pipeline", "single")
    model = provenance.get("base_model", "gemini_hydrogen")
    ref_dir = provenance.get("reference_output", "hydrogen")
    ablation_root = provenance.get("ablation_root", "stage3")
    ablations = provenance.get("ablations", list(ABLATION_SPECS))
    cells = {(seed, Path(instance).stem): instance
             for seed in seeds for instance in ablations_profile["instances"]}
    model_profile = resolve_model_profile(model, experiment_settings=ablations_profile)
    thinking = model_profile.get("thinking_level")
    ref_root = output / ref_dir
    ref_row = (
        "Ablation / Full Ref",
        method,
        (ref_root / method).resolve(),
        cells,
        cell_matcher(ablations_profile, method, ref_root, model_profile, thinking, ablation=None),
    )
    ablation_rows = []
    for ablation in ablations:
        label, slug = ABLATION_SPECS.get(ablation, (f"Ablation / {ablation}", ablation.replace("_", "-")))
        variant_root = output / ablation_root / slug
        expected = cell_matcher(ablations_profile, method, variant_root, model_profile, thinking, ablation=ablation)
        ablation_rows.append((label, method, (variant_root / method).resolve(), cells, expected))
    return ref_row, ablation_rows


def completed_cells(method, output, cells, expected):
    completed = set()
    for manifest in output.glob("run_*/run_config.json"):
        try:
            previous = json.loads(manifest.read_bytes())
            if previous["completion_status"] != "completed":
                continue
            settings = previous["settings"]
            key = settings["config"]["seed"], Path(settings["instances"][0]["file"]).stem
            if key not in cells or key in completed:
                continue
            request = expected(key[0], cells[key])
            if request is not None:
                _, dataset, expected_settings, expected_llm = request
                if matches_result(method, manifest.parent, previous, dataset, expected_settings, expected_llm):
                    completed.add(key)
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            # An invalid or concurrently replaced artifact cannot count as complete.
            continue
    return completed


def active_cells():
    if os.name != "nt":
        return None
    query = ("Get-CimInstance Win32_Process -Filter \"Name = 'python.exe' OR Name = 'pythonw.exe'\" "
             "| ForEach-Object { $_.CommandLine }")
    try:
        running = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", query],
            capture_output=True, text=True, errors="replace", timeout=4,
            creationflags=subprocess.CREATE_NO_WINDOW, check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    jobs = set()
    for line in running.stdout.splitlines():
        options = {key: quoted or unquoted for key, quoted, unquoted in re.findall(
            r'\s--(output|seed|instance)\s+(?:"([^"]+)"|(\S+))', line)}
        if not {"output", "seed", "instance"} <= options.keys():
            continue
        try:
            jobs.add((Path(options["output"]).resolve(), int(options["seed"]), Path(options["instance"]).stem))
        except (OSError, ValueError):
            continue
    return jobs


def _read_usage(path):
    if path is None or not path.is_file():
        return {}
    try:
        data = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _render_bar(label, filled, suffix, width=14):
    clamped = max(0, min(width, filled))
    bar = "█" * clamped + "░" * (width - clamped)
    return f"{label:<24}  {bar}  {suffix}"


def _format_bar(label, ratio, suffix):
    width = 14
    clamped = max(0.0, min(1.0, float(ratio)))
    filled = int(width * clamped + 1e-9)
    if clamped < 1.0 and filled == width:
        filled = width - 1
    return _render_bar(label, filled, suffix, width=width)


def _gemini_daily_limit(profile, model_profile_name, fallback):
    try:
        if profile is not None:
            resolved = resolve_model_profile(model_profile_name, experiment_settings=profile)
            limit = (resolved or {}).get("quota", {}).get("daily_requests")
            if isinstance(limit, int) and limit > 0:
                return limit
        path = ROOT / "settings" / "models" / f"{model_profile_name}.json"
        if path.is_file():
            limit = json.loads(path.read_bytes()).get("quota", {}).get("daily_requests")
            if isinstance(limit, int) and limit > 0:
                return limit
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return fallback


def _gemini_quota_line(label, model_profile_name, usage_path, profile=None, *,
                       now=None, env_path=None, legacy_path=None, fallback_limit=20):
    """Return formatted daily quota usage bar for a Gemini model (Pacific day)."""
    resolved_env = ENV_PATH if env_path is None else env_path
    state = _read_usage(usage_path)
    credentials = None
    try:
        credentials = read_gemini_keys(resolved_env)
        account_count = len(credentials)
    except (OSError, ValueError, RuntimeError):
        account_count = int(state.get("credential_count") or 0)
    daily_limit = _gemini_daily_limit(profile, model_profile_name, fallback_limit)
    capacity = account_count * daily_limit
    if capacity <= 0:
        return _format_bar(label, 0.0, "n/a")

    current = datetime.now(timezone.utc) if now is None else now
    day = current.astimezone(PACIFIC).date().isoformat()
    today = (state.get("days") or {}).get(day) or {}
    accounts = today.get("accounts") or {}
    prior = {}
    if credentials is not None and legacy_path is not None:
        try:
            prior = legacy_hydrogen_requests(legacy_path, daily_limit, credentials, day)
        except (OSError, ValueError, KeyError, TypeError):
            prior = {}

    used = 0
    for slot in range(1, account_count + 1):
        key = str(slot)
        entry = accounts.get(key) or {}
        req = int(entry.get("http_requests", 0) or 0) + int(prior.get(key, 0) or 0)
        if entry.get("daily_exhausted") or entry.get("free_tier_unavailable"):
            req = max(req, daily_limit)
        used += min(req, daily_limit)
    ratio = used / capacity
    return _format_bar(label, ratio, f"{ratio * 100:5.1f}% ({used}/{capacity} req)")


def hydrogen_quota_line(profile=None, *, now=None, env_path=None,
                        usage_path=None, legacy_path=HYDROGEN_LEGACY_USAGE):
    """Return formatted daily quota usage bar for Gemini Hydrogen (Pacific day)."""
    return _gemini_quota_line(
        "Quota / Hydrogen", "gemini_hydrogen",
        HYDROGEN_USAGE_PATH if usage_path is None else usage_path,
        profile=profile, now=now, env_path=env_path, legacy_path=legacy_path, fallback_limit=20,
    )


def flash_lite_quota_line(profile=None, *, now=None, env_path=None, usage_path=None):
    """Return formatted daily quota usage bar for Gemini Flash Lite (Pacific day)."""
    return _gemini_quota_line(
        "Quota / Flash Lite", "gemini_flash_lite",
        FLASH_LITE_USAGE_PATH if usage_path is None else usage_path,
        profile=profile, now=now, env_path=env_path, legacy_path=None, fallback_limit=500,
    )


def _estimate_cloudflare_reqs_per_account(days, preferred_day):
    for day_key in [preferred_day, *sorted((k for k in days if k != preferred_day), reverse=True)]:
        accounts = (days.get(day_key) or {}).get("accounts") or {}
        samples = [
            int(entry.get("http_ok") or entry.get("http_requests") or 0)
            for entry in accounts.values()
            if isinstance(entry, dict) and entry.get("daily_exhausted")
            and int(entry.get("http_ok") or entry.get("http_requests") or 0) > 0
        ]
        if samples:
            return sum(samples) / len(samples)
    return DEFAULT_CLOUDFLARE_REQS_PER_ACCOUNT


def cloudflare_quota_line(*, now=None, env_path=None, usage_path=None):
    """Return approximate daily quota usage bar for Cloudflare accounts (UTC day)."""
    resolved_env = ENV_PATH if env_path is None else env_path
    state = _read_usage(CLOUDFLARE_USAGE_PATH if usage_path is None else usage_path)
    try:
        account_count = len(read_accounts(resolved_env))
    except (OSError, ValueError, RuntimeError):
        account_count = int(state.get("credential_count") or 0)
    if account_count <= 0:
        return _format_bar("Quota / Cloudflare", 0.0, "n/a")

    current = datetime.now(timezone.utc) if now is None else now
    day = current.astimezone(timezone.utc).date().isoformat()
    days = state.get("days") or {}
    accounts = (days.get(day) or {}).get("accounts") or {}
    est_reqs = _estimate_cloudflare_reqs_per_account(days, day)

    used_units = 0.0
    for slot in range(1, account_count + 1):
        entry = accounts.get(str(slot)) or {}
        if entry.get("daily_exhausted"):
            used_units += 1.0
        else:
            ok_reqs = int(entry.get("http_ok", 0) or 0)
            if ok_reqs > 0:
                used_units += min(0.95, ok_reqs / est_reqs)
    ratio = used_units / account_count
    return _format_bar("Quota / Cloudflare", ratio, f"{ratio * 100:5.1f}% (~{used_units:.1f}/{account_count} acc)")


def _call_success_line(label, tz, usage_path, *, now=None):
    """Return formatted daily HTTP call success rate bar (http_ok / completed calls)."""
    state = _read_usage(usage_path)
    current = datetime.now(timezone.utc) if now is None else now
    day = current.astimezone(tz).date().isoformat()
    accounts = ((state.get("days") or {}).get(day) or {}).get("accounts") or {}
    ok = sum(int(entry.get("http_ok", 0) or 0) for entry in accounts.values() if isinstance(entry, dict))
    errors = sum(int(entry.get("http_errors", 0) or 0) for entry in accounts.values() if isinstance(entry, dict))
    total = ok + errors
    ratio = ok / total if total > 0 else 0.0
    return _format_bar(label, ratio, f"{ratio * 100:5.1f}% ({ok}/{total} call)")


def hydrogen_success_line(*, now=None, usage_path=None):
    """Return daily HTTP call success rate bar for Gemini Hydrogen (Pacific day)."""
    return _call_success_line(
        "Success / Hydrogen", PACIFIC, HYDROGEN_USAGE_PATH if usage_path is None else usage_path, now=now
    )


def flash_lite_success_line(*, now=None, usage_path=None):
    """Return daily HTTP call success rate bar for Gemini Flash Lite (Pacific day)."""
    return _call_success_line(
        "Success / Flash Lite", PACIFIC, FLASH_LITE_USAGE_PATH if usage_path is None else usage_path, now=now
    )


def cloudflare_success_line(*, now=None, usage_path=None):
    """Return daily HTTP call success rate bar for Cloudflare (UTC day)."""
    return _call_success_line(
        "Success / Cloudflare", timezone.utc, CLOUDFLARE_USAGE_PATH if usage_path is None else usage_path, now=now
    )


def quota_lines(profile=None, **kwargs):
    success_kwargs = {"now": kwargs["now"]} if "now" in kwargs else {}
    return [
        hydrogen_quota_line(profile, **kwargs),
        flash_lite_quota_line(profile, **kwargs),
        cloudflare_quota_line(**kwargs),
        hydrogen_success_line(**success_kwargs),
        flash_lite_success_line(**success_kwargs),
        cloudflare_success_line(**success_kwargs),
    ]


def progress_line(label, done, total, running=()):
    width = 14
    filled = width * done // total if total else 0
    line = _render_bar(label, filled, f"{done}/{total} run", width=width)
    if running:
        line += " | Running: " + ", ".join(running)
    return line


def _render_row(row, active):
    label, method, output, cells, expected = row
    count = len(completed_cells(method, output, cells, expected))
    running = [f"{instance} / seed {seed}" for seed, instance in cells
               if active is not None and (output, seed, instance) in active]
    return count, len(cells), progress_line(label, count, len(cells), running)


def draw(rows, quotas=None, *, fixed_rows=None, ablation_rows=None, ablation_ref=None):
    active = active_cells()
    sections = []
    if rows or (fixed_rows is None and ablation_rows is None):
        lines = []
        done = total = 0
        for row in rows:
            count, cell_total, rendered = _render_row(row, active)
            lines.append(rendered)
            done += count
            total += cell_total
        sections.append(progress_line("Full Campaign", done, total))
        sections.extend(["", *lines])
    if ablation_rows is not None:
        ab_lines = []
        ab_done = ab_total = 0
        if ablation_ref is not None:
            ab_lines.append(_render_row(ablation_ref, active)[2])
        for row in ablation_rows:
            count, cell_total, rendered = _render_row(row, active)
            ab_lines.append(rendered)
            ab_done += count
            ab_total += cell_total
        if sections:
            sections.append("")
            sections.append(progress_line("Mechanism Ablations", ab_done, ab_total))
            sections.extend(ab_lines)
        else:
            sections.append(progress_line("Mechanism Ablations", ab_done, ab_total))
            sections.extend(["", *ab_lines])
    if fixed_rows:
        rendered = [_render_row(row, active) for row in fixed_rows]
        if sections:
            sections.append("")
        sections.append(progress_line("Fixed-DR", sum(r[0] for r in rendered), sum(r[1] for r in rendered)))
        sections.extend(r[2] for r in rendered)
    quota_section = quota_lines() if quotas is None else list(quotas)
    if quota_section:
        sections.extend(["", *quota_section])
    if active is None:
        sections.extend(["", "Cannot read the worker status."])
    return "\n".join(sections)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed-dr-profile", type=Path, help="Main profile for the 72 offline cells")
    parser.add_argument("--profile", type=Path, default=None)
    parser.add_argument("--ablations-profile", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", action="append", default=[], metavar="MODEL=DIRECTORY[=THINKING]")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if not any((args.fixed_dr_profile, args.profile, args.ablations_profile)):
        parser.error("Specify --fixed-dr-profile, --profile and/or --ablations-profile")
    if args.profile is not None and not args.variant:
        parser.error("Specify --variant when using --profile")
    variants = []
    for value in args.variant:
        parts = value.split("=", 2)
        if len(parts) < 2 or not all(parts):
            parser.error(f"Invalid campaign variant: {value!r}")
        variants.append((parts[0], parts[1], parts[2] if len(parts) == 3 else None))
    profile = load_experiment_settings(args.profile) if args.profile is not None else None
    ablations_profile = (
        load_experiment_settings(args.ablations_profile) if args.ablations_profile is not None else None
    )
    fixed_rows = (list(fixed_dr_rows(load_experiment_settings(args.fixed_dr_profile), args.output))
                  if args.fixed_dr_profile else None)
    rows = list(campaign_rows(profile, args.output, variants)) if profile is not None else []
    ablation_ref, ablation_rows = (
        ablation_campaign_rows(ablations_profile, args.output)
        if ablations_profile is not None
        else (None, None)
    )
    try:
        while True:
            hydrogen_profile = ablations_profile
            if profile is not None:
                quotas = quota_lines(profile)
            elif hydrogen_profile is not None:
                quotas = [hydrogen_quota_line(hydrogen_profile), hydrogen_success_line()]
            else:
                quotas = []
            frame = draw(
                rows, quotas=quotas, fixed_rows=fixed_rows,
                ablation_rows=ablation_rows, ablation_ref=ablation_ref,
            )
            if not args.once and sys.stdout.isatty():
                if os.name == "nt":
                    os.system("cls")
                else:
                    print("\x1b[H\x1b[2J", end="")
            print(frame, flush=True)
            if args.once:
                return 0
            time.sleep(5)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
