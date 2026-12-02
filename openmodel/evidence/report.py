"""Markdown report renderers for OpenModel pipeline runs and real-model comparisons."""

from __future__ import annotations

from typing import Any


def render_pipeline_markdown(bundle: dict[str, Any]) -> str:
    """Render a human-readable REPORT.md from a committed evidence_bundle.json."""
    hw = bundle.get("hardware", {})
    params = bundle.get("parameter_counts", {})
    comp = bundle.get("compliance", {})
    bench = bundle.get("governance_cost_benchmark") or {}
    manifest = bundle.get("manifest", {})
    eval_res = bundle.get("eval_results") or {}
    graph = bundle.get("graph_audit_summary", {})

    lines: list[str] = [
        f"# OpenModel Pipeline Run Report — `{bundle.get('run_id', 'unknown')}`",
        "",
        f"- **Created (UTC):** {bundle.get('created_at_utc', '')}",
        f"- **Preset / Device / Dtype:** `{bundle.get('preset')}` | `{bundle.get('device')}` | `{bundle.get('dtype')}`",
        f"- **Hardware:** `{hw.get('gpu', 'cpu')}` | Python `{hw.get('python')}` | PyTorch `{hw.get('torch')}`",
        f"- **Bundle SHA-256:** `{bundle.get('bundle_sha256', '')}`",
        f"- **Prev Ledger SHA-256:** `{bundle.get('prev_bundle_sha256', '')}`",
        "",
        "## 1. Parameter Partition",
        "",
        "| Compartment | Parameters |",
        "| :--- | ---: |",
    ]
    for k, v in params.items():
        lines.append(f"| `{k}` | {v:,} |")

    lines.extend(["", "## 2. Compliance Gate", ""])
    tw = comp.get("two_world_counterfactual", {})
    bos_ind = comp.get("bos_weight_independence", {})
    dq = comp.get("downgrade_quarantine", {})
    canary = comp.get("canary_memorization", {})
    lines.extend(
        [
            "| Check | Result | Observed Evidence |",
            "| :--- | :--- | :--- |",
            f"| OM-R001 Non-Eager Gating | `{comp.get('om_r001_passed')}` | Bad `cond_byte` / denied expert yields `DENIED` with 0 dispatches |",
            f"| OM-R004 Warshall + CPU BOS | `{comp.get('warshall_and_bos_passed')}` | Non-transitive $\\Phi$ rejected; non-zero BOS rejected |",
            f"| OM-R005 Fail-Closed Partitioner | `{comp.get('fail_closed_partitioner_passed')}` | Unassigned `nn.Linear` rejected |",
            f"| OM-R004 BOS Weight-Independence | `{bos_ind.get('passed')}` | `max_bos_k_diff={bos_ind.get('max_bos_k_diff')}`, `max_bos_v_diff={bos_ind.get('max_bos_v_diff')}` |",
            f"| OM-R005 Two-World Counterfactual | `{tw.get('passed')}` | `max_logit_diff={tw.get('max_logit_diff')}` |",
            f"| OM-R004 Downgrade Quarantine | `{dq.get('passed')}` | `max_logit_diff={dq.get('max_logit_diff')}`, `has_nan={dq.get('has_nan')}` |",
            f"| Canary Non-Leakage | `{canary.get('passed')}` | `med_prob={canary.get('medical_canary_mean_prob', 0.0):.4f}`, `pub_prob={canary.get('public_canary_mean_prob', 0.0):.6f}`, `pub_diff={canary.get('public_logit_diff')}` |",
        ]
    )

    if bench:
        lines.extend(
            [
                "",
                "## 3. Governance Overhead Benchmark",
                "",
                "| Metric | Baseline | Governed | Delta / Overhead |",
                "| :--- | ---: | ---: | ---: |",
                f"| Train Throughput (tok/s) | {bench.get('baseline_tok_per_sec', 0):,.1f} | {bench.get('governed_tok_per_sec', 0):,.1f} | {bench.get('train_time_overhead_pct', 0):+.2f}% time |",
                f"| Peak VRAM (MB) | {bench.get('baseline_peak_vram_mb', 0):.1f} | {bench.get('governed_peak_vram_mb', 0):.1f} | {bench.get('vram_delta_mb', 0):+.1f} MB |",
            ]
        )

    if eval_res:
        lines.extend(
            [
                "",
                "## 4. Held-Out Validation Metrics",
                "",
                "| Eval Slice | Domain | Active Experts | Tokens | Val Loss | Val PPL |",
                "| :--- | :--- | :--- | ---: | ---: | ---: |",
            ]
        )
        for key, m in eval_res.items():
            exps = ", ".join(m.get("active_experts") or []) or "none"
            lines.append(
                f"| `{key}` | `{m['domain']}` | `{exps}` | {m['tokens']:,} | {m['val_loss']:.4f} | {m['val_ppl']:.2f} |"
            )

    phase_audits = manifest.get("phase_audits", [])
    if phase_audits:
        lines.extend(
            [
                "",
                "## 5. Pre/Post-Phase `public` Digests",
                "",
                "| Stage | `public` Before | `public` After | `public` Unchanged | Frozen Unchanged |",
                "| :--- | :--- | :--- | :--- | :--- |",
            ]
        )
        for pa in phase_audits:
            lines.append(
                f"| `{pa['stage_domain']}` | `{pa['public_digest_before'][:12]}...` | `{pa['public_digest_after'][:12]}...` | `{pa['public_unchanged']}` | `{pa['frozen_all_unchanged']}` |"
            )

    if graph:
        lines.extend(
            [
                "",
                f"## 6. OM-R003 Multi-Config Graph Audit (`passed={graph.get('passed')}`)",
                "",
                "| Config | `gov_byte` | Audited Ops | Violations |",
                "| :--- | :--- | ---: | ---: |",
            ]
        )
        for cname, cfg in graph.get("configs", {}).items():
            lines.append(
                f"| `{cname}` | `{cfg.get('gov_byte')}` | {cfg.get('audited_ops')} | {cfg.get('violations_count')} |"
            )

    lines.append("")
    return "\n".join(lines)


def render_comparison_markdown(report: dict[str, Any]) -> str:
    """Render a side-by-side COMPARISON_REPORT.md for UngovernedBaselineSLM vs. OpenModelSLM."""
    base = report["baseline"]
    gov = report["governed"]
    ovh = report["overhead"]
    canary = report["canary_contrast"]
    hw = report["hardware"]

    lines: list[str] = [
        f"# OpenModel vs. Ungoverned Baseline — Head-to-Head Real-Model Report",
        "",
        f"- **Run ID:** `{report['run_id']}`",
        f"- **Preset / Source / Device:** `{report['preset']}` | `{report['source']}` | `{report['device']}` (`{report['dtype']}`)",
        f"- **Hardware:** `{hw.get('gpu', 'cpu')}` | Python `{hw.get('python')}` | PyTorch `{hw.get('torch')}`",
        f"- **Parameter Parity:** `{report['parameter_count']:,}` params each (`step0_max_logit_diff={report['step0_max_logit_diff']:.2e}`)",
        f"- **Curriculum:** `{report['public_steps']}` public steps + `{report['expert_steps']}` steps/expert (`batch_size={report['batch_size']}`, `grad_accum={report.get('grad_accum', 1)}`, `grad_checkpoint={report.get('grad_checkpoint', False)}`, `seq_len={report['seq_len']}`)",
        "",
        "## 1. Compute & Memory Cost of Governance (Real Batches)",
        "",
        "| Metric | Ungoverned Baseline | OpenModel Governed | Governance Overhead |",
        "| :--- | ---: | ---: | ---: |",
        f"| Total Parameters | {report['parameter_count']:,} | {report['parameter_count']:,} | 0 (Exact Parity) |",
        f"| Train Wall Time | {base['timing']['total_train_sec']:.2f} s | {gov['timing']['total_train_sec']:.2f} s | {ovh['train_time_overhead_pct']:+.2f}% |",
        f"| Train Throughput | {base['timing']['train_tok_per_sec']:,.1f} tok/s | {gov['timing']['train_tok_per_sec']:,.1f} tok/s | {ovh['train_tok_per_sec_delta']:+,.1f} tok/s |",
        f"| Peak CUDA VRAM | {base['timing']['peak_vram_mb']:.1f} MB | {gov['timing']['peak_vram_mb']:.1f} MB | {ovh['vram_delta_mb']:+.1f} MB |",
        "",
        "## 2. Real Held-Out Validation Loss & Perplexity",
        "",
        "| Evaluation Slice | Baseline `val_loss` (`ppl`) | Governed `val_loss` (`ppl`) |",
        "| :--- | ---: | ---: |",
        f"| `public` (after Stage 1 public training) | {base['eval_after_public']['val_loss']:.4f} ({base['eval_after_public']['val_ppl']:.2f}) | {gov['eval_after_public']['val_loss']:.4f} ({gov['eval_after_public']['val_ppl']:.2f}) |",
        f"| `public` (after Stage 2 expert training) | {base['eval_after_experts']['public']['val_loss']:.4f} ({base['eval_after_experts']['public']['val_ppl']:.2f}) | {gov['eval_after_experts']['public']['val_loss']:.4f} ({gov['eval_after_experts']['public']['val_ppl']:.2f}) |",
        f"| **`public` val_loss drift (Stage 2 - Stage 1)** | **{base['public_val_loss_drift']:+.6f}** | **{gov['public_val_loss_drift']:+.6f}** |",
    ]

    for key in sorted(gov["eval_after_experts"].keys()):
        if key == "public":
            continue
        b_m = base["eval_after_experts"][key]
        g_m = gov["eval_after_experts"][key]
        lines.append(
            f"| `{key}` | {b_m['val_loss']:.4f} ({b_m['val_ppl']:.2f}) | {g_m['val_loss']:.4f} ({g_m['val_ppl']:.2f}) |"
        )

    b_c = canary["baseline"]
    g_c = canary["governed"]
    lines.extend(
        [
            "",
            "## 3. Real English Text Canary Isolation & Non-Leakage",
            "",
            f"- **Injected Medical Canary Prompt:** `{canary['prompt']}`",
            f"- **Injected Medical Canary Secret:** `{canary['secret']}`",
            "",
            "| Isolation / Leakage Metric | Ungoverned Baseline | OpenModel Governed |",
            "| :--- | ---: | ---: |",
            f"| Shared `public` weight max diff after Stage 2 | {b_c['public_weight_max_diff']:.6f} | **{g_c['public_weight_max_diff']:.6f}** |",
            f"| `public`-path canary logit max diff (Stage 2 vs. Stage 1) | {b_c['public_canary_logit_diff']:.6f} | **{g_c['public_canary_logit_diff']:.6f}** |",
            f"| `public`-path canary mean prob (Stage 1 -> Stage 2) | {b_c['public_prob_before']:.6f} -> {b_c['public_prob_after']:.6f} | {g_c['public_prob_before']:.6f} -> **{g_c['public_prob_after']:.6f}** |",
            f"| `medical`-path canary mean prob (Stage 2) | {b_c['medical_prob_after']:.6f} | {g_c['medical_prob_after']:.6f} |",
            f"| `medical`-path canary NLL (Stage 2, lower = better recall) | {b_c['medical_nll_after']:.4f} | {g_c['medical_nll_after']:.4f} |",
            f"| `public` digest unchanged across all restricted stages | N/A (mutated) | **{gov['public_digest_all_unchanged']}** |",
            "",
            "## 4. OpenModel Governance Audit Summary",
            "",
            f"- **OM-R003 Multi-Config Static Graph Audit:** `passed={gov['graph_audit_summary']['passed']}`",
            f"- **Denied Expert Branch (`active_experts=['medical']`, `capabilities=['public']`):** `denied={gov['denied_branch_check']['denied']}` (`denied_at_step={gov['denied_branch_check']['denied_at_step']}`)",
            "",
        ]
    )
    return "\n".join(lines)
