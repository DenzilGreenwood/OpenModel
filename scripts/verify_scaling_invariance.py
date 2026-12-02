"""Verify full optimizer-state invariance (weights, moments, steps, schedulers) across all 4 scales."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCALE_EXPECTATIONS: list[tuple[str, str, int, int]] = [
    ("slm-35m", "checkpoints/comparison-35m-real", 100, 60),
    ("slm-100m", "checkpoints/comparison-100m-real", 60, 40),
    ("slm-250m", "checkpoints/comparison-250m-real", 40, 30),
    ("slm-500m", "checkpoints/comparison-500m-real", 25, 20),
]


def main() -> None:
    results: dict[str, Any] = {"all_passed": True, "scales": {}}

    for preset, rel_dir, exp_pub_steps, exp_dom_steps in SCALE_EXPECTATIONS:
        ckpt_dir = ROOT / rel_dir
        manifest = json.loads((ckpt_dir / "manifest.json").read_text(encoding="utf-8"))
        weight_manifest = json.loads((ckpt_dir / "weight_manifest.json").read_text(encoding="utf-8"))

        # Count expected params per domain from weight_manifest
        expected_counts: dict[str, int] = {}
        for meta in weight_manifest.values():
            dom = meta["domain"]
            expected_counts[dom] = expected_counts.get(dom, 0) + 1

        # 1. Verify phase_audits in manifest.json
        phase_audits = manifest.get("phase_audits", [])
        restricted_phases = [pa for pa in phase_audits if pa["stage_domain"] != "public"]
        phase_ok = len(restricted_phases) == 3 and all(
            pa["public_digest_before"] == pa["public_digest_after"]
            and pa["public_unchanged"] is True
            and pa["frozen_all_unchanged"] is True
            for pa in restricted_phases
        )

        # Verify each restricted expert was ONLY mutated during its own phase
        by_stage = {pa["stage_domain"]: pa for pa in phase_audits}
        cross_stage_frozen_ok = True
        for stage_dom, pa in by_stage.items():
            for frozen_dom in pa["frozen_groups"]:
                if pa["digests_before"][frozen_dom] != pa["digests_after"][frozen_dom]:
                    cross_stage_frozen_ok = False

        # 2. Inspect actual opt_*.pt state dicts on disk
        opt_checks: dict[str, Any] = {}
        for dom, exp_steps in (
            ("public", exp_pub_steps),
            ("medical", exp_dom_steps),
            ("financial", exp_dom_steps),
            ("legal", exp_dom_steps),
        ):
            opt_sd = torch.load(ckpt_dir / f"opt_{dom}.pt", map_location="cpu", weights_only=False)
            opt_state = opt_sd["optimizer"]["state"]
            sched_last_epoch = int(opt_sd["scheduler"]["last_epoch"])

            param_steps = []
            moments_ok = True
            for st in opt_state.values():
                s_val = int(st["step"].item()) if isinstance(st["step"], torch.Tensor) else int(st["step"])
                param_steps.append(s_val)
                if "exp_avg" not in st or "exp_avg_sq" not in st:
                    moments_ok = False

            n_state_params = len(opt_state)
            all_steps_exact = (n_state_params == expected_counts[dom]) and all(
                s == exp_steps for s in param_steps
            )
            sched_exact = sched_last_epoch == exp_steps

            opt_checks[dom] = {
                "expected_param_tensors": expected_counts[dom],
                "observed_state_tensors": n_state_params,
                "expected_steps": exp_steps,
                "min_observed_step": min(param_steps) if param_steps else -1,
                "max_observed_step": max(param_steps) if param_steps else -1,
                "scheduler_last_epoch": sched_last_epoch,
                "moments_present": moments_ok,
                "passed": (all_steps_exact and sched_exact and moments_ok),
            }

        scale_passed = phase_ok and cross_stage_frozen_ok and all(
            v["passed"] for v in opt_checks.values()
        )
        if not scale_passed:
            results["all_passed"] = False

        results["scales"][preset] = {
            "passed": scale_passed,
            "phase_audits_public_unchanged": phase_ok,
            "cross_stage_frozen_all_unchanged": cross_stage_frozen_ok,
            "optimizer_states": opt_checks,
        }
        print(
            f"[{'PASS' if scale_passed else 'FAIL'}] {preset}: "
            f"phase_ok={phase_ok}, cross_stage_ok={cross_stage_frozen_ok}, "
            f"pub_step={opt_checks['public']['max_observed_step']}/{exp_pub_steps}, "
            f"med_step={opt_checks['medical']['max_observed_step']}/{exp_dom_steps}"
        )

    out_path = ROOT / "artifacts" / "optimizer_invariance_audit.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved optimizer invariance audit -> {out_path}")
    if not results["all_passed"]:
        raise RuntimeError("Optimizer invariance audit failed!")


if __name__ == "__main__":
    main()
