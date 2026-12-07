"""Tests for campaign progress and quota bars in tools/watch_campaign.py."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT, ROOT / "NSGA-III"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from providers.gemini_pool import pool_digest
from tools import watch_campaign


def _write_env(tmp_path: Path, gemini_count: int = 0, cloudflare_count: int = 0) -> Path:
    lines = [f"GEMINI_API_KEY_{i:03d}=gem-key-{i:03d}" for i in range(1, gemini_count + 1)]
    for i in range(1, cloudflare_count + 1):
        lines.append(f"CLOUDFLARE_ACCOUNT_ID_{i:03d}={i:032x}")
        lines.append(f"CLOUDFLARE_API_TOKEN_{i:03d}=cf-token-{i:03d}")
    env_path = tmp_path / ".env"
    env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return env_path


def test_hydrogen_quota_counts_requests_exhaustion_and_legacy(tmp_path):
    env_path = _write_env(tmp_path, gemini_count=4)
    now = datetime(2026, 11, 23, 20, 0, tzinfo=timezone.utc)  # 2026-11-23 Pacific
    usage_path = tmp_path / "hydrogen_usage.json"
    usage_path.write_text(json.dumps({
        "days": {
            "2026-11-23": {
                "accounts": {
                    "1": {"http_requests": 5},
                    "2": {"http_requests": 10, "daily_exhausted": True},
                }
            }
        }
    }), encoding="utf-8")
    keys = [f"gem-key-{i:03d}" for i in range(1, 5)]
    legacy_path = tmp_path / "legacy.json"
    legacy_path.write_text(json.dumps({
        "key_count": 4,
        "key_order_sha256": pool_digest(keys),
        "days": {
            "2026-11-23": {
                "1": {"http_requests": 5},
                "3": {"legacy_sdk_calls": 10},
            }
        },
    }), encoding="utf-8")

    # Slot 1: 5+5=10, Slot 2: exhausted -> 20, Slot 3: 10, Slot 4: 0 => 40/80 = 50.0%
    line = watch_campaign.hydrogen_quota_line(
        now=now, env_path=env_path, usage_path=usage_path, legacy_path=legacy_path
    )
    assert "Quota / Hydrogen" in line
    assert "50.0% (40/80 req)" in line
    assert "███████░░░░░░░" in line


def test_hydrogen_quota_resets_on_new_pacific_day(tmp_path):
    env_path = _write_env(tmp_path, gemini_count=2)
    usage_path = tmp_path / "hydrogen_usage.json"
    usage_path.write_text(json.dumps({
        "days": {"2026-11-23": {"accounts": {"1": {"http_requests": 20}}}}
    }), encoding="utf-8")
    # 2026-11-24 08:30 UTC is 2026-11-24 00:30 PST (new Pacific day)
    now = datetime(2026, 11, 24, 8, 30, tzinfo=timezone.utc)
    line = watch_campaign.hydrogen_quota_line(
        now=now, env_path=env_path, usage_path=usage_path, legacy_path=None
    )
    assert "0.0% (0/40 req)" in line


def test_cloudflare_quota_approximates_partial_and_exhausted_slots(tmp_path):
    env_path = _write_env(tmp_path, cloudflare_count=4)
    usage_path = tmp_path / "cf_usage.json"
    usage_path.write_text(json.dumps({
        "days": {
            "2026-11-23": {
                "accounts": {
                    "1": {"http_requests": 40, "http_ok": 39, "daily_exhausted": True},
                    "2": {"http_requests": 33, "http_ok": 33, "daily_exhausted": True},
                    "3": {"http_requests": 18, "http_ok": 18},
                }
            }
        }
    }), encoding="utf-8")
    now = datetime(2026, 11, 23, 15, 0, tzinfo=timezone.utc)
    # Avg exhausted ok = (39 + 33) / 2 = 36 -> Slot 3 = 18/36 = 0.5 -> Total = 2.5/4 = 62.5%
    line = watch_campaign.cloudflare_quota_line(now=now, env_path=env_path, usage_path=usage_path)
    assert "Quota / Cloudflare" in line
    assert "62.5% (~2.5/4 acc)" in line


def test_draw_includes_full_campaign_and_quota_bars(monkeypatch):
    monkeypatch.setattr(watch_campaign, "active_cells", lambda: set())
    quotas = [
        "Quota / Hydrogen          ░░░░░░░░░░░░░░    4.2% (50/1200 req)",
        "Quota / Cloudflare        ████████░░░░░░   59.4% (~4.8/8 acc)",
    ]
    frame = watch_campaign.draw([], quotas=quotas)
    assert frame.startswith("Full Campaign             ░░░░░░░░░░░░░░  0/0 run")
    assert quotas[0] in frame
    assert quotas[1] in frame


def test_call_success_lines_compute_ok_over_completed_calls_and_handle_empty_day(tmp_path):
    h_usage = tmp_path / "hydrogen_usage.json"
    h_usage.write_text(json.dumps({
        "days": {
            "2026-11-24": {
                "accounts": {
                    "1": {"http_requests": 16, "http_ok": 5, "http_errors": 10},
                    "2": {"http_requests": 20, "http_ok": 0, "http_errors": 20},
                }
            }
        }
    }), encoding="utf-8")
    cf_usage = tmp_path / "cf_usage.json"
    cf_usage.write_text(json.dumps({
        "days": {
            "2026-11-24": {
                "accounts": {
                    "1": {"http_requests": 57, "http_ok": 56, "http_errors": 1},
                    "2": {"http_requests": 53, "http_ok": 52, "http_errors": 1},
                    "3": {"http_requests": 57, "http_ok": 56, "http_errors": 1},
                    "4": {"http_requests": 5, "http_ok": 0, "http_errors": 5},
                }
            }
        }
    }), encoding="utf-8")
    now = datetime(2026, 11, 24, 11, 0, tzinfo=timezone.utc)  # 2026-11-24 in both UTC and Pacific

    h_line = watch_campaign.hydrogen_success_line(now=now, usage_path=h_usage)
    assert "Success / Hydrogen" in h_line
    assert "14.3% (5/35 call)" in h_line

    cf_line = watch_campaign.cloudflare_success_line(now=now, usage_path=cf_usage)
    assert "Success / Cloudflare" in cf_line
    assert "95.3% (164/172 call)" in cf_line

    f_usage = tmp_path / "flash_usage.json"
    f_usage.write_text(json.dumps({
        "days": {
            "2026-11-24": {
                "accounts": {
                    "1": {"http_requests": 200, "http_ok": 180, "http_errors": 20},
                }
            }
        }
    }), encoding="utf-8")
    f_line = watch_campaign.flash_lite_success_line(now=now, usage_path=f_usage)
    assert "Success / Flash Lite" in f_line
    assert "90.0% (180/200 call)" in f_line

    next_day = datetime(2026, 11, 25, 9, 0, tzinfo=timezone.utc)
    empty_h = watch_campaign.hydrogen_success_line(now=next_day, usage_path=h_usage)
    empty_f = watch_campaign.flash_lite_success_line(now=next_day, usage_path=f_usage)
    empty_cf = watch_campaign.cloudflare_success_line(now=next_day, usage_path=cf_usage)
    assert "0.0% (0/0 call)" in empty_h
    assert "0.0% (0/0 call)" in empty_f
    assert "0.0% (0/0 call)" in empty_cf


def test_flash_lite_quota_uses_500_limit_and_pacific_day(tmp_path):
    env_path = _write_env(tmp_path, gemini_count=2)
    f_usage = tmp_path / "flash_usage.json"
    f_usage.write_text(json.dumps({
        "days": {
            "2026-11-24": {
                "accounts": {
                    "1": {"http_requests": 100},
                    "2": {"http_requests": 25, "daily_exhausted": True},
                }
            }
        }
    }), encoding="utf-8")
    now = datetime(2026, 11, 24, 12, 0, tzinfo=timezone.utc)
    # Slot 1: 100, Slot 2: exhausted -> 500 => 600/1000 = 60.0%
    line = watch_campaign.flash_lite_quota_line(now=now, env_path=env_path, usage_path=f_usage)
    assert "Quota / Flash Lite" in line
    assert "60.0% (600/1000 req)" in line


def test_quota_lines_include_both_quota_and_success_bars(monkeypatch, tmp_path):
    env_path = _write_env(tmp_path, gemini_count=1, cloudflare_count=1)
    h_usage = tmp_path / "h.json"
    f_usage = tmp_path / "f.json"
    cf_usage = tmp_path / "cf.json"
    now = datetime(2026, 11, 24, 12, 0, tzinfo=timezone.utc)
    h_usage.write_text(json.dumps({"days": {"2026-11-24": {"accounts": {"1": {"http_requests": 4, "http_ok": 3, "http_errors": 1}}}}}), encoding="utf-8")
    f_usage.write_text(json.dumps({"days": {"2026-11-24": {"accounts": {"1": {"http_requests": 50, "http_ok": 45, "http_errors": 5}}}}}), encoding="utf-8")
    cf_usage.write_text(json.dumps({"days": {"2026-11-24": {"accounts": {"1": {"http_requests": 10, "http_ok": 9, "http_errors": 1}}}}}), encoding="utf-8")

    monkeypatch.setattr(watch_campaign, "ENV_PATH", env_path)
    monkeypatch.setattr(watch_campaign, "HYDROGEN_USAGE_PATH", h_usage)
    monkeypatch.setattr(watch_campaign, "FLASH_LITE_USAGE_PATH", f_usage)
    monkeypatch.setattr(watch_campaign, "CLOUDFLARE_USAGE_PATH", cf_usage)
    monkeypatch.setattr(watch_campaign, "HYDROGEN_LEGACY_USAGE", None)

    lines = watch_campaign.quota_lines(now=now)
    assert len(lines) == 6
    assert "Quota / Hydrogen" in lines[0] and "20.0% (4/20 req)" in lines[0]
    assert "Quota / Flash Lite" in lines[1] and "10.0% (50/500 req)" in lines[1]
    assert lines[2].startswith("Quota / Cloudflare")
    assert "Success / Hydrogen" in lines[3] and "75.0% (3/4 call)" in lines[3]
    assert "Success / Flash Lite" in lines[4] and "90.0% (45/50 call)" in lines[4]
    assert "Success / Cloudflare" in lines[5] and "90.0% (9/10 call)" in lines[5]


def test_ablation_campaign_rows_and_draw_modes(monkeypatch, tmp_path):
    monkeypatch.setattr(watch_campaign, "active_cells", lambda: set())
    ablations_profile = json.loads((ROOT / "settings" / "ablations.json").read_text(encoding="utf-8"))
    ref_row, ablation_rows = watch_campaign.ablation_campaign_rows(ablations_profile, tmp_path)

    assert ref_row[0] == "Ablation / Full Ref"
    assert ref_row[2] == (tmp_path / "hydrogen" / "single").resolve()
    assert len(ref_row[3]) == 18
    assert [(row[0], row[2].parent.name, row[2].name, len(row[3])) for row in ablation_rows] == [
        ("Ablation / No-Struct", "no-struct", "single", 18),
        ("Ablation / Fixed-Interval", "fixed-interval", "single", 18),
        ("Ablation / No-History", "no-history", "single", 18),
    ]
    _, _, _, _, expected_ablation = ablation_rows[0]
    req = expected_ablation(17, "pu-cs-fal07")
    assert req is not None and req[2]["controller"]["ablation"] == "no_struct"
    _, _, _, _, expected_ref = ref_row
    ref_req = expected_ref(17, "pu-cs-fal07")
    assert ref_req is not None and "ablation" not in ref_req[2]["controller"]

    quotas = ["Quota / Hydrogen          ░░░░░░░░░░░░░░    0.0% (0/80 req)"]
    combined = watch_campaign.draw([ref_row], quotas=quotas, ablation_rows=ablation_rows, ablation_ref=ref_row)
    assert "Full Campaign             ░░░░░░░░░░░░░░  0/18 run" in combined
    assert "Mechanism Ablations       ░░░░░░░░░░░░░░  0/54 run" in combined
    assert "Ablation / Full Ref       ░░░░░░░░░░░░░░  0/18 run" in combined
    assert "Ablation / No-Struct      ░░░░░░░░░░░░░░  0/18 run" in combined
    assert "Ablation / Fixed-Interval  ░░░░░░░░░░░░░░  0/18 run" in combined
    assert "Ablation / No-History     ░░░░░░░░░░░░░░  0/18 run" in combined

    focused = watch_campaign.draw([], quotas=quotas, ablation_rows=ablation_rows, ablation_ref=ref_row)
    assert focused.startswith("Mechanism Ablations       ░░░░░░░░░░░░░░  0/54 run")
    assert "Full Campaign" not in focused
