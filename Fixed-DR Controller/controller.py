"""Choose the Greedy region and spend up to eight evaluations on destroy-repair."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT, ROOT / "NSGA-III"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from itc2019.controller import ActionPlan, ControllerCallback
from tools.fixed_dr import BUDGET, INTERVAL, PIPELINE, choose_region


class FixedDRController(ControllerCallback):
    mode = "fixed_dr"
    requires_llm = False
    pipeline_name = PIPELINE
    fixed_execution_budget = BUDGET
    fixed_review_interval = INTERVAL

    def decide(self, packet: dict) -> tuple[ActionPlan, list[dict], str]:
        budget = min(BUDGET, self.current_operator_limit)
        region, status = choose_region(packet) if budget > 0 else (None, "no_budget")
        role = {"role": self.mode, "policy": self.mode, "api_requests": 0,
                "latency_seconds": 0.0, "status": status}
        if region is None:
            plan = ActionPlan(None, None, None, "no_op", 0, INTERVAL)
        else:
            plan = ActionPlan(region["solution_id"], region["region_id"], region["boundary_id"],
                              "destroy_repair", budget, INTERVAL)
        return plan, [role], status
