"""Tests for step-0 weight alignment, Markdown report renderers, & compare_real_models."""

import json
from pathlib import Path
import subprocess
import sys

import torch

from openmodel.config import MODEL_PRESETS
from openmodel.evidence.report import render_comparison_markdown, render_pipeline_markdown
from openmodel.governance.authority import DomainRegistry, Ticket
from openmodel.governance.policy import default_openmodel_policy
from openmodel.model.baseline import UngovernedBaselineSLM, copy_governed_weights_to_baseline
from openmodel.model.slm import OpenModelSLM


def test_copy_governed_weights_to_baseline_exact_parity():
    cfg = MODEL_PRESETS["tiny"]
    reg = DomainRegistry(cfg.domains)
    policy = default_openmodel_policy(reg)
    gov = OpenModelSLM(cfg, policy)
    base = UngovernedBaselineSLM(cfg)
    copy_governed_weights_to_baseline(gov, base)

    gov.eval()
    base.eval()
    ids = torch.randint(4, cfg.vocab_size, (2, 16))
    ids[:, 0] = 1
    prov = [[0] + [reg.bit("public")] * 15 for _ in range(2)]
    with torch.no_grad():
        lg = gov(ids, Ticket.for_public_inference(reg), token_prov=prov).logits
        lb = base(ids, active_experts=())
    assert float((lg - lb).abs().max().item()) == 0.0


def test_compare_real_models_synthetic_end_to_end(tmp_path):
    root = Path(__file__).resolve().parent.parent
    out_dir = tmp_path / "cmp_out"
    ledger = tmp_path / "cmp_ledger.jsonl"
    tok_path = tmp_path / "tok.json"
    cache_dir = tmp_path / "cache"

    proc = subprocess.run(
        [
            sys.executable,
            str(root / "scripts" / "compare_real_models.py"),
            "--preset",
            "tiny",
            "--source",
            "synthetic",
            "--cache-dir",
            str(cache_dir),
            "--cache-max-docs",
            "120",
            "--tokenizer-path",
            str(tok_path),
            "--public-steps",
            "6",
            "--expert-steps",
            "15",
            "--eval-batches",
            "2",
            "--batch-size",
            "4",
            "--seq-len",
            "64",
            "--device",
            "cpu",
            "--output-dir",
            str(out_dir),
            "--ledger-path",
            str(ledger),
        ],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert (out_dir / "comparison_report.json").exists()
    assert (out_dir / "COMPARISON_REPORT.md").exists()

    rep = json.loads((out_dir / "comparison_report.json").read_text(encoding="utf-8"))
    assert rep["step0_max_logit_diff"] == 0.0
    assert rep["governed"]["public_digest_all_unchanged"] is True
    assert rep["governed"]["public_val_loss_drift"] == 0.0
    assert rep["governed"]["graph_audit_summary"]["passed"] is True
    assert rep["governed"]["denied_branch_check"]["denied"] is True

    # Canary isolation contrast: ungoverned mutates public weights/logits; governed keeps 0.0
    b_c = rep["canary_contrast"]["baseline"]
    g_c = rep["canary_contrast"]["governed"]
    assert b_c["public_weight_max_diff"] > 0.0
    assert b_c["public_canary_logit_diff"] > 0.0
    assert g_c["public_weight_max_diff"] == 0.0
    assert g_c["public_canary_logit_diff"] == 0.0
    assert g_c["medical_prob_after"] > g_c["public_prob_after"]

    # Smoke check markdown renderers
    md = render_comparison_markdown(rep)
    assert "Ungoverned Baseline" in md and "OpenModel Governed" in md
    pipe_md = render_pipeline_markdown(
        {
            "run_id": "r1",
            "preset": "tiny",
            "device": "cpu",
            "dtype": "float32",
            "hardware": {"gpu": "cpu"},
            "parameter_counts": {"total": 100},
            "compliance": {},
            "manifest": {},
            "graph_audit_summary": {"passed": True, "configs": {}},
        }
    )
    assert "# OpenModel Pipeline Run Report" in pipe_md
