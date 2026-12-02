"""Run slm-35m head-to-head real HF comparison across 3 independent seeds and aggregate stats."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SEEDS = [42, 137, 2026]


def _mean_std(vals: list[float]) -> dict[str, float]:
    n = len(vals)
    mu = sum(vals) / n
    var = sum((x - mu) ** 2 for x in vals) / max(1, n - 1)
    return {"mean": mu, "std": math.sqrt(var), "min": min(vals), "max": max(vals)}


def main() -> None:
    per_seed: dict[str, Any] = {}
    for seed in SEEDS:
        out_dir = f"checkpoints/multi-seed-35m-s{seed}"
        print(f"\n=== Running Seed {seed} -> {out_dir} ===")
        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "compare_real_models.py"),
                "--preset",
                "slm-35m",
                "--source",
                "hf",
                "--cache-dir",
                "data_cache",
                "--cache-max-docs",
                "2500",
                "--public-steps",
                "100",
                "--expert-steps",
                "60",
                "--eval-batches",
                "4",
                "--batch-size",
                "8",
                "--seq-len",
                "512",
                "--audit-every",
                "50",
                "--seed",
                str(seed),
                "--device",
                "cuda",
                "--output-dir",
                out_dir,
            ],
            cwd=str(ROOT),
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Seed {seed} failed with code {proc.returncode}")
        per_seed[str(seed)] = json.loads(
            (ROOT / out_dir / "comparison_report.json").read_text(encoding="utf-8")
        )

    reps = list(per_seed.values())
    agg = {
        "seeds": SEEDS,
        "preset": "slm-35m",
        "baseline_tok_per_sec": _mean_std([r["baseline"]["timing"]["train_tok_per_sec"] for r in reps]),
        "governed_tok_per_sec": _mean_std([r["governed"]["timing"]["train_tok_per_sec"] for r in reps]),
        "overhead_pct": _mean_std([r["overhead"]["train_time_overhead_pct"] for r in reps]),
        "baseline_public_val_loss_drift": _mean_std([r["baseline"]["public_val_loss_drift"] for r in reps]),
        "governed_public_val_loss_drift": _mean_std([r["governed"]["public_val_loss_drift"] for r in reps]),
        "baseline_public_weight_max_diff": _mean_std([r["canary_contrast"]["baseline"]["public_weight_max_diff"] for r in reps]),
        "governed_public_weight_max_diff": _mean_std([r["canary_contrast"]["governed"]["public_weight_max_diff"] for r in reps]),
        "baseline_public_canary_logit_diff": _mean_std([r["canary_contrast"]["baseline"]["public_canary_logit_diff"] for r in reps]),
        "governed_public_canary_logit_diff": _mean_std([r["canary_contrast"]["governed"]["public_canary_logit_diff"] for r in reps]),
        "baseline_public_canary_prob_after": _mean_std([r["canary_contrast"]["baseline"]["public_prob_after"] for r in reps]),
        "governed_public_canary_prob_after": _mean_std([r["canary_contrast"]["governed"]["public_prob_after"] for r in reps]),
        "governed_medical_ppl_with_expert": _mean_std([r["governed"]["eval_after_experts"]["medical_with_expert"]["val_ppl"] for r in reps]),
        "governed_medical_ppl_public_only": _mean_std([r["governed"]["eval_after_experts"]["medical_public_only"]["val_ppl"] for r in reps]),
        "governed_financial_ppl_with_expert": _mean_std([r["governed"]["eval_after_experts"]["financial_with_expert"]["val_ppl"] for r in reps]),
        "governed_legal_ppl_with_expert": _mean_std([r["governed"]["eval_after_experts"]["legal_with_expert"]["val_ppl"] for r in reps]),
        "all_om_r003_passed": all(r["governed"]["graph_audit_summary"]["passed"] for r in reps),
        "all_public_digests_unchanged": all(r["governed"]["public_digest_all_unchanged"] for r in reps),
        "per_seed": per_seed,
    }

    out_path = ROOT / "artifacts" / "multi_seed_results.json"
    out_path.write_text(json.dumps(agg, indent=2), encoding="utf-8")
    print(f"\nSaved multi-seed results -> {out_path}")
    print(json.dumps({k: v for k, v in agg.items() if k != "per_seed"}, indent=2))


if __name__ == "__main__":
    main()
