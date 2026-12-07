"""Batch runner for official ITC 2019 validation across completed Result runs."""

from __future__ import annotations

import argparse
import getpass
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.validate_itc2019 import compare_response, expected_for, save, sha, submit, sync_official_status


def _clean_token(value: str | None) -> str:
    if not value:
        return ""
    cleaned = value.strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ("'", '"'):
        cleaned = cleaned[1:-1].strip()
    return cleaned


def load_itc2019_token(env_path: Path | None = None, *, prompt: bool = True) -> str:
    """Resolve ITC2019_TOKEN from environment, .env, or an interactive hidden prompt."""
    token = _clean_token(os.environ.get("ITC2019_TOKEN"))
    if not token:
        candidate = ROOT / ".env" if env_path is None else env_path
        if candidate.is_file():
            for line in candidate.read_text(encoding="utf-8-sig", errors="replace").splitlines():
                key, sep, raw = line.partition("#")[0].partition("=")
                if sep and key.strip() == "ITC2019_TOKEN":
                    token = _clean_token(raw)
                    if token:
                        break
    if not token and prompt and sys.stdin.isatty():
        token = _clean_token(getpass.getpass("Paste ITC2019_TOKEN (input hidden): "))
    if token:
        os.environ["ITC2019_TOKEN"] = token
    return token


def _is_already_passed(receipt_path: Path, expected: dict) -> bool:
    if not receipt_path.is_file():
        return False
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (
        isinstance(receipt, dict)
        and receipt.get("official_status") == "passed"
        and receipt.get("instance") == expected.get("instance")
        and receipt.get("solution_sha256") == expected.get("solution_sha256")
    )


def _completed_run_dirs(result_root: Path):
    for cfg_path in sorted(result_root.rglob("run_config.json")):
        rel_parts = cfg_path.relative_to(result_root).parts
        if any(part == "_failed_attempts" or part.startswith(".") for part in rel_parts):
            continue
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if cfg.get("completion_status") == "completed":
            yield cfg_path.parent


def sync_existing_receipts(result_root: Path, *, path_filter: str | None = None) -> tuple[int, int]:
    """Propagate existing official_validation.json statuses into result/expected/summary files."""
    needle = path_filter.lower() if path_filter else None
    synced_instances = 0
    updated_files = 0
    for run_dir in _completed_run_dirs(result_root):
        for receipt_path in sorted(run_dir.glob("*/official_validation.json")):
            if needle and needle not in str(receipt_path.relative_to(result_root)).lower():
                continue
            try:
                receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            changed = sync_official_status(receipt_path.parent, receipt)
            if changed:
                synced_instances += 1
                updated_files += changed
    return synced_instances, updated_files


def discover_targets(
    result_root: Path,
    *,
    force: bool = False,
    path_filter: str | None = None,
) -> tuple[list[tuple[Path, Path, Path, dict]], int]:
    """Return (pending_targets, skipped_already_passed_count) under result_root."""
    pending: list[tuple[Path, Path, Path, dict]] = []
    skipped = 0
    needle = path_filter.lower() if path_filter else None

    for run_dir in _completed_run_dirs(result_root):
        for expected_path in sorted(run_dir.glob("*/expected.json")):
            solution_path = expected_path.parent / "solution.xml"
            if not solution_path.is_file():
                continue
            if needle and needle not in str(solution_path.relative_to(result_root)).lower():
                continue
            try:
                raw_expected = json.loads(expected_path.read_text(encoding="utf-8"))
                if raw_expected.get("score", {}).get("hard") != 0:
                    continue
                expected = expected_for(solution_path, expected_path)
            except (OSError, ValueError):
                continue
            receipt_path = solution_path.parent / "official_validation.json"
            if not force and _is_already_passed(receipt_path, expected):
                skipped += 1
                continue
            pending.append((solution_path, expected_path, receipt_path, expected))
    return pending, skipped


def run_batch(
    result_root: Path,
    *,
    timeout: float = 45.0,
    delay: float = 0.5,
    force: bool = False,
    limit: int | None = None,
    dry_run: bool = False,
    path_filter: str | None = None,
    sleep=time.sleep,
) -> dict[str, int | bool]:
    pending, skipped = discover_targets(result_root, force=force, path_filter=path_filter)
    selected = pending[:limit] if limit is not None else pending
    if dry_run:
        for idx, (solution, _, _, expected) in enumerate(selected, 1):
            rel = solution.relative_to(result_root)
            print(f"[dry-run {idx}/{len(selected)}] {rel} (internal={expected['score']['total']})")
        print(
            f"[summary] pending={len(selected)} (of {len(pending)}), "
            f"skipped_passed={skipped}, dry_run=True"
        )
        return {"pending": len(selected), "passed": 0, "failed": 0, "skipped": skipped, "auth_required": False}

    if skipped > 0:
        sync_existing_receipts(result_root, path_filter=path_filter)

    passed = failed = 0
    auth_required = False
    for idx, (solution, _, receipt_path, expected) in enumerate(selected, 1):
        rel = solution.relative_to(result_root)
        report = submit(solution, timeout=timeout)
        if report.get("official_status") == "auth_required":
            auth_required = True
            print(f"[{idx}/{len(selected)}] {rel} -> auth_required (invalid or expired ITC2019_TOKEN); stopping.")
            break
        if report.get("official_status") == "response_received":
            report.update(compare_response(report["response"], expected))
        report.update(
            solution_sha256=sha(solution),
            instance=expected["instance"],
            internal_expected=expected["score"],
        )
        save(receipt_path, report)
        sync_official_status(solution.parent, report)
        status = report["official_status"]
        official_total = report.get("official_total")
        internal_total = expected["score"]["total"]
        print(f"[{idx}/{len(selected)}] {rel} -> {status} (official={official_total}, internal={internal_total})")
        if status == "passed":
            passed += 1
        else:
            failed += 1
        if delay > 0 and idx < len(selected):
            sleep(delay)

    print(
        f"[summary] checked={passed + failed}/{len(selected)}, passed={passed}, "
        f"failed={failed}, skipped_passed={skipped}, auth_required={auth_required}"
    )
    return {
        "pending": len(selected),
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
        "auth_required": auth_required,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-root", type=Path, default=ROOT / "Result",
                        help="Result root folder to scan (default: Result)")
    parser.add_argument("--filter", dest="path_filter", default=None,
                        help="Optional substring filter on solution relative path")
    parser.add_argument("--limit", type=int, default=None,
                        help="Maximum number of solutions to submit in this invocation")
    parser.add_argument("--delay", type=float, default=0.5,
                        help="Delay in seconds between submissions (default: 0.5)")
    parser.add_argument("--timeout", type=float, default=45.0,
                        help="Per-request timeout in (0, 120] seconds (default: 45)")
    parser.add_argument("--force", action="store_true",
                        help="Re-validate solutions that already have passed official_validation.json")
    parser.add_argument("--dry-run", action="store_true",
                        help="Preview solutions to validate without reading tokens or calling the network")
    parser.add_argument("--sync", action="store_true",
                        help="Sync existing official_validation.json statuses into result/expected/summary files without network calls")
    args = parser.parse_args(argv)

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.delay < 0:
        parser.error("--delay must be non-negative")
    if not 0 < args.timeout <= 120:
        parser.error("--timeout must lie in (0, 120]")
    if args.sync and (args.dry_run or args.force or args.limit is not None):
        parser.error("--sync cannot be combined with --dry-run, --force, or --limit")

    result_root = args.result_root.resolve()
    if not result_root.is_dir():
        parser.error(f"Result directory not found: {result_root}")

    if args.sync:
        synced_instances, updated_files = sync_existing_receipts(result_root, path_filter=args.path_filter)
        print(f"[sync] synced_instances={synced_instances}, updated_files={updated_files}")
        return 0

    if not args.dry_run:
        token = load_itc2019_token()
        if not token:
            print(
                "Missing ITC2019_TOKEN. Set $env:ITC2019_TOKEN (or add ITC2019_TOKEN=... to .env) and re-run.",
                file=sys.stderr,
            )
            return 2

    summary = run_batch(
        result_root,
        timeout=args.timeout,
        delay=args.delay,
        force=args.force,
        limit=args.limit,
        dry_run=args.dry_run,
        path_filter=args.path_filter,
    )
    if args.dry_run:
        return 0
    return 3 if summary["auth_required"] or summary["failed"] > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
