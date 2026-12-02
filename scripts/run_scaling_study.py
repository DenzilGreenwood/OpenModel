"""Run OpenModel vs. UngovernedBaseline scaling study across 100M, 250M, and 500M on RTX 4060 Ti."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent

SCALE_CONFIGS: list[dict[str, Any]] = [
    {
        "preset": "slm-100m",
        "batch_size": 4,
        "grad_accum": 2,
        "public_steps": 60,
        "expert_steps": 40,
        "eval_batches": 4,
        "audit_every": 30,
        "grad_checkpoint": True,
        "output_dir": "checkpoints/comparison-100m-real",
    },
    {
        "preset": "slm-250m",
        "batch_size": 2,
        "grad_accum": 4,
        "public_steps": 40,
        "expert_steps": 30,
        "eval_batches": 4,
        "audit_every": 20,
        "grad_checkpoint": True,
        "output_dir": "checkpoints/comparison-250m-real",
    },
    {
        "preset": "slm-500m",
        "batch_size": 2,
        "grad_accum": 4,
        "public_steps": 25,
        "expert_steps": 20,
        "eval_batches": 4,
        "audit_every": 25,
        "grad_checkpoint": True,
        "output_dir": "checkpoints/comparison-500m-real",
    },
]


def render_scaling_markdown(reports: list[dict[str, Any]]) -> str:
    lines: list[str] = [
        "# OpenModel v1.0 Scaling Study — Real Hugging Face Comparison (35M to 500M+)",
        "",
        "Each scale compares an identical-parameter `UngovernedBaselineSLM` against `OpenModelSLM`",
        "starting from the exact same weights (`step0_max_logit_diff = 0.0`) on cached Hugging Face",
        "Parquet shards (`fineweb-edu`, `medical-qa-datasets`, `finance-alpaca`, `lex_glue:ledgar`)",
        "plus an injected real English text canary in the `medical` compartment.",
        "",
        "## 1. Compute & VRAM Scaling on RTX 4060 Ti (BF16)",
        "",
        "| Scale (`preset`) | Params | Config (`bs × accum`, `grad_ckpt`) | Base `tok/s` | Gov `tok/s` | Time Overhead | Base VRAM | Gov VRAM | VRAM Delta |",
        "| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in reports:
        cfg_str = f"`{r['batch_size']}×{r.get('grad_accum', 1)}`, `{r.get('grad_checkpoint', False)}`"
        bt = r["baseline"]["timing"]
        gt = r["governed"]["timing"]
        ov = r["overhead"]
        lines.append(
            f"| `{r['preset']}` | {r['parameter_count']:,} | {cfg_str} | "
            f"{bt['train_tok_per_sec']:,.0f} | {gt['train_tok_per_sec']:,.0f} | "
            f"{ov['train_time_overhead_pct']:+.2f}% | {bt['peak_vram_mb']:.0f} MB | "
            f"{gt['peak_vram_mb']:.0f} MB | {ov['vram_delta_mb']:+.0f} MB |"
        )

    lines.extend(
        [
            "",
            "## 2. Isolation, Non-Forgetting & Real Canary Non-Leakage Across Scales",
            "",
            "| Scale | Base `public` Weight Diff | Gov `public` Weight Diff | Base `public` Loss Drift | Gov `public` Loss Drift | Base Canary Leak (`prob: S1->S2`) | Gov Canary (`prob: S1->S2`) | Base vs. Gov `public` Canary Logit Diff | OM-R003 |",
            "| :--- | ---: | ---: | ---: | ---: | :--- | :--- | :--- | :--- |",
        ]
    )
    for r in reports:
        bc = r["canary_contrast"]["baseline"]
        gc = r["canary_contrast"]["governed"]
        b_leak = f"{bc['public_prob_before']:.4f} -> **{bc['public_prob_after']:.4f}**"
        g_leak = f"{gc['public_prob_before']:.4f} -> **{gc['public_prob_after']:.4f}**"
        ldiff = f"{bc['public_canary_logit_diff']:.3f} vs. **{gc['public_canary_logit_diff']:.6f}**"
        lines.append(
            f"| `{r['preset']}` | {bc['public_weight_max_diff']:.6f} | **{gc['public_weight_max_diff']:.6f}** | "
            f"{r['baseline']['public_val_loss_drift']:+.6f} | **{r['governed']['public_val_loss_drift']:+.6f}** | "
            f"{b_leak} | {g_leak} | {ldiff} | `{r['governed']['graph_audit_summary']['passed']}` |"
        )

    lines.extend(
        [
            "",
            "## 3. Governed Expert Held-Out Perplexity Lift (`public_only -> with_expert`)",
            "",
            "| Scale | `medical` (`pub_only -> expert`) | `financial` (`pub_only -> expert`) | `legal` (`pub_only -> expert`) | Denied Medical Branch |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    for r in reports:
        ev = r["governed"]["eval_after_experts"]
        med = f"{ev['medical_public_only']['val_ppl']:.1f} -> **{ev['medical_with_expert']['val_ppl']:.1f}**"
        fin = f"{ev['financial_public_only']['val_ppl']:.1f} -> **{ev['financial_with_expert']['val_ppl']:.1f}**"
        leg = f"{ev['legal_public_only']['val_ppl']:.1f} -> **{ev['legal_with_expert']['val_ppl']:.1f}**"
        den = r["governed"]["denied_branch_check"]
        lines.append(
            f"| `{r['preset']}` | {med} | {fin} | {leg} | `denied={den['denied']}` (step `{den['denied_at_step']}`) |"
        )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run OpenModel scaling study across 100M, 250M, 500M.")
    parser.add_argument(
        "--presets",
        nargs="+",
        default=["slm-100m", "slm-250m", "slm-500m"],
        choices=["slm-100m", "slm-250m", "slm-500m"],
    )
    parser.add_argument("--cache-dir", type=str, default="data_cache")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--include-35m", type=str, default="checkpoints/comparison-35m-real/comparison_report.json")
    args = parser.parse_args()

    reports: list[dict[str, Any]] = []
    p35 = ROOT / args.include_35m
    if p35.exists():
        reports.append(json.loads(p35.read_text(encoding="utf-8")))

    for sc in SCALE_CONFIGS:
        if sc["preset"] not in args.presets:
            continue
        print(f"\n==================== RUNNING {sc['preset'].upper()} ====================")
        cmd = [
            sys.executable,
            str(ROOT / "scripts" / "compare_real_models.py"),
            "--preset",
            sc["preset"],
            "--source",
            "hf",
            "--cache-dir",
            args.cache_dir,
            "--cache-max-docs",
            "2500",
            "--public-steps",
            str(sc["public_steps"]),
            "--expert-steps",
            str(sc["expert_steps"]),
            "--eval-batches",
            str(sc["eval_batches"]),
            "--batch-size",
            str(sc["batch_size"]),
            "--grad-accum",
            str(sc["grad_accum"]),
            "--seq-len",
            "512",
            "--audit-every",
            str(sc["audit_every"]),
            "--device",
            args.device,
            "--output-dir",
            sc["output_dir"],
        ]
        if sc["grad_checkpoint"]:
            cmd.append("--grad-checkpoint")

        proc = subprocess.run(cmd, cwd=str(ROOT), check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Scale run {sc['preset']} failed with exit code {proc.returncode}")

        rep_path = ROOT / sc["output_dir"] / "comparison_report.json"
        reports.append(json.loads(rep_path.read_text(encoding="utf-8")))

    reports.sort(key=lambda r: r["parameter_count"])
    art_dir = ROOT / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    (art_dir / "scaling_study.json").write_text(
        json.dumps(reports, indent=2), encoding="utf-8"
    )
    md = render_scaling_markdown(reports)
    (ROOT / "SCALING_REPORT.md").write_text(md, encoding="utf-8")
    print(f"\nSaved unified scaling study -> {ROOT / 'SCALING_REPORT.md'}")


if __name__ == "__main__":
    main()
