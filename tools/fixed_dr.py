"""Offline Fixed-DR campaign definition and deterministic decision rule."""

from __future__ import annotations

BUDGET = 8
INTERVAL = 5
PIPELINE = "NSGA-III + Fixed-DR"
# Frozen extension of the main set. The two cohorts share the same solver and repair settings.
HELD_OUT = (
    "bet-sum18", "lums-spr18", "muni-fi-spr17", "muni-fsps-spr17c", "tg-spr18",
    "pu-llr-spr07", "mary-fal18", "bet-fal17", "agh-ggos-spr17", "agh-fis-spr17",
    "muni-fspsx-fal17", "iku-fal17",
)


def campaign_profile(base: dict) -> dict:
    """Build the 72-cell diagnostic without changing the main campaign."""
    main = base["instances"]
    seeds = base["provenance"]["seeds"]
    if len(main) != 12 or set(main).intersection(HELD_OUT) or seeds != [17, 42, 73]:
        raise ValueError("Fixed-DR requires 12 disjoint main instances and seeds 17, 42, 73")
    return {
        **base, "name": "fixed_dr",
        "instances": {**main, **{name: {} for name in HELD_OUT}},
        "controller": {**base["controller"], "review_interval": INTERVAL},
        "provenance": {"seeds": seeds, "pipeline_order": ["fixed_dr"], "planned_runs": 72},
    }


def choose_region(state: dict) -> tuple[dict | None, str]:
    """Match Greedy's source and penalty ordering before checking DR availability."""
    solutions = state["solutions"]
    eligible = [r for r in state["candidate_regions"] if r["available_operators"]]
    if not eligible:
        return None, "no_legal_action"
    penalized = [r for r in eligible if r["hard_contribution"] or r["soft_contribution"]
                 or solutions[r["solution_id"]].get("unlocalized_penalties")]
    if not penalized:
        return None, "no_region_penalty"

    def rank(region):
        source = solutions[region["solution_id"]]
        return (source["hard"], source["total"], -region["hard_contribution"],
                -region["soft_contribution"], region["region_id"])

    region = min(penalized, key=rank)
    if "destroy_repair" not in region["available_operators"]:
        return None, "destroy_repair_unavailable"
    return region, "policy_decision"
