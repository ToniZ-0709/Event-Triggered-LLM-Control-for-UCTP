"""Check local LLM setup (Gemini and Cloudflare); only --live sends one bounded API call."""

from __future__ import annotations

import argparse
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from providers.settings import (  # noqa: E402
    THINKING_LEVEL_OPTIONS,
    create_decision_client,
    load_experiment_settings,
    resolve_model_profile,
    resolve_thinking_level,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Send one controller request without running the solver")
    parser.add_argument("--confirm-free-tier", action="store_true")
    parser.add_argument("--model", default=None, help="Model profile name, model ID, or profile JSON path")
    parser.add_argument("--thinking-level", choices=THINKING_LEVEL_OPTIONS, default=None)
    parser.add_argument("--timeout-seconds", type=float, default=None)
    parser.add_argument("--trace", type=Path, help="Replay the StatePacket from the first review in a controller trace")
    parser.add_argument("--show-response", action="store_true", help="Include the Cloudflare response before JSON validation")
    args = parser.parse_args()

    exp_settings = load_experiment_settings()
    try:
        profile = resolve_model_profile(args.model, experiment_settings=exp_settings)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    try:
        http_client_version = version("httpx")
    except PackageNotFoundError:
        http_client_version = None

    provider = profile["provider"]
    if args.trace and not args.live:
        parser.error("--trace requires --live")
    if args.show_response and (not args.live or provider != "cloudflare"):
        parser.error("--show-response requires a live Cloudflare preflight")
    explicit_thinking = (
        args.thinking_level
        or os.environ.get("LLM_THINKING_LEVEL")
        or (os.environ.get("GEMINI_THINKING_LEVEL") if provider == "gemini" else None)
    )
    try:
        chosen_thinking = resolve_thinking_level(profile, explicit_thinking)
    except ValueError as exc:
        parser.error(str(exc))
    timeout = float(args.timeout_seconds if args.timeout_seconds is not None
                    else profile.get("api_timeout_seconds", 60.0))
    free_tier_confirmed = (
        args.confirm_free_tier
        or os.environ.get(f"{provider.upper()}_FREE_TIER_CONFIRMED") == "1"
    )
    credentials_configured = False
    credential_slots = 0
    credential_error = None
    creds = []
    try:
        if provider == "gemini":
            from providers import gemini_pool
            creds = gemini_pool.read_gemini_keys(gemini_pool.ENV_PATH)
        elif provider == "cloudflare":
            from providers import cloudflare_pool
            creds = cloudflare_pool.read_accounts(cloudflare_pool.ENV_PATH)
        else:
            creds = []
        credentials_configured = bool(creds)
        credential_slots = len(creds)
    except (OSError, ValueError, RuntimeError) as exc:
        credential_error = type(exc).__name__

    report = {
        "model_profile": profile["profile_name"],
        "provider": provider,
        "model": profile["model"],
        "thinking_level": chosen_thinking,
        "timeout_seconds": timeout,
        "max_output_tokens": profile.get("max_output_tokens", 4096),
        "httpx": http_client_version,
        "credentials_configured": credentials_configured,
        "credential_slots": credential_slots,
        **({"credential_error": credential_error} if credential_error else {}),
        "free_tier_confirmation": free_tier_confirmed,
        "billing_checked_programmatically": False,
        "network_requests": 0,
    }
    if not args.live:
        report["status"] = "offline_check_only"
        print(json.dumps(report, indent=2))
        return

    packet = {
        "instance": "connection-check-no-real-data",
        "global": {"generation": 5},
        "solutions": {},
        "candidate_regions": [],
        "recent_outcomes": [],
        "allowed_actions": {"execution_budget": [1, 1], "review_interval": [3, 20]},
    }
    if args.trace:
        try:
            with args.trace.open(encoding="utf-8") as trace:
                review = json.loads(next((line for line in trace if line.strip()), ""))
            packet = review["state"]
            if not isinstance(packet, dict):
                raise ValueError("The trace does not contain a StatePacket.")
        except (OSError, KeyError, TypeError, ValueError) as exc:
            parser.error(f"Could not load the first review from {args.trace}: {type(exc).__name__}")
        report["trace"] = str(args.trace)

    try:
        client = create_decision_client(
            profile,
            thinking_level=chosen_thinking,
            free_tier_confirmed=args.confirm_free_tier,
            timeout_seconds=timeout,
            max_output_tokens=profile.get("max_output_tokens", 4096),
        )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))

    try:
        if args.show_response:
            from providers.credential_pool import response_object

            report["raw_response"] = None

            def capture_response(response) -> None:
                if not response.is_success:
                    return
                response.read()
                result = client.response_result(response_object(response))
                if result is None:
                    return
                raw = client.raw_answer(result)
                if raw is None:
                    return
                if isinstance(raw, str):
                    try:
                        json.loads(raw)
                    except json.JSONDecodeError as exc:
                        report["json_decode_error"] = {"message": exc.msg, "line": exc.lineno, "column": exc.colno}
                response_text = raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False)
                for cred in creds:
                    response_text = response_text.replace(cred.token, "[REDACTED]")
                    response_text = response_text.replace(cred.account_id, "[REDACTED]")
                report["raw_response"] = response_text

            client.client.event_hooks["response"].append(capture_response)

        decision, record = client.request(
            "single_agent",
            packet,
            timeout,
        )
        if record.get("response_normalization") and "json_decode_error" in report:
            report["raw_json_decode_error"] = report.pop("json_decode_error")
        report.update(
            status=record["status"],
            network_requests=record["api_requests"],
            decision=decision,
            record=record,
        )
        print(json.dumps(report, indent=2))
        if record["status"] != "ok" or (not args.trace and decision["operator_id"] != "no_op"):
            raise SystemExit(3)
    finally:
        client.close()


if __name__ == "__main__":
    main()
