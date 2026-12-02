"""Full OpenModel v1.0 compliance verification suite (OM-R001..OM-R005 + Canary + BOS)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openmodel.config import MODEL_PRESETS
from openmodel.governance.authority import DomainRegistry, Ticket
from openmodel.governance.optimizer import partition_model_state
from openmodel.governance.policy import GovernancePolicy, default_openmodel_policy
from openmodel.governance.sentinel import PolicyViolationError, is_denied
from openmodel.governance.verification import audit_all_ticket_configurations
from openmodel.model.slm import OpenModelSLM
from openmodel.training.counterfactual import (
    run_bos_weight_independence_check,
    run_canary_memorization_test,
    run_downgrade_quarantine_counterfactual,
    run_two_world_counterfactual,
)


def verify_om_r001(model: OpenModelSLM, registry: DomainRegistry, device: str) -> None:
    dev = torch.device(device)
    ids = torch.tensor([[1, 10, 11, 12]], dtype=torch.long, device=dev)
    prov_cpu = [[0, 1, 1, 1]]

    model.reset_counters()
    bad_cond = Ticket(
        valid=True,
        cond_byte=0xFE,
        gov_byte=0xFF,
        capabilities=registry.bit("public"),
        active_experts=0,
    )
    out = model(ids, bad_cond, token_prov=prov_cpu, return_sentinel=True)
    counts = model.total_dispatch_counts()
    assert is_denied(out), "OM-R001 failed: bad cond_byte did not return DENIED"
    assert sum(counts["dispatches"].values()) == 0, f"Kernel dispatched on bad cond_byte: {counts}"

    model.reset_counters()
    denied_exp = Ticket.for_domain_inference(registry, ["public"], active_experts=["medical"])
    out2 = model(ids, denied_exp, token_prov=prov_cpu, return_sentinel=True)
    counts2 = model.total_dispatch_counts()
    assert is_denied(out2), "OM-R001 failed: denied expert branch did not yield DENIED"
    assert counts2["dispatches"]["medical"] == 0, "Denied medical expert executed!"


def verify_warshall_and_bos(model: OpenModelSLM, registry: DomainRegistry, device: str) -> None:
    k = len(registry)
    bad_phi = [[1 if i == j else 0 for j in range(k)] for i in range(k)]
    bad_phi[0][1] = 1
    bad_phi[1][2] = 1
    bad_omega = [[1 if i == j else 0 for j in range(k)] for i in range(k)]
    try:
        GovernancePolicy(registry=registry, phi=bad_phi, omega=bad_omega)
    except PolicyViolationError:
        pass
    else:
        raise AssertionError("Warshall closure check failed to reject non-transitive Phi")

    dev = torch.device(device)
    ids = torch.tensor([[1, 10, 11]], dtype=torch.long, device=dev)
    bad_prov = [[1, 1, 1]]
    t_pub = Ticket.for_public_inference(registry)
    out = model(ids, t_pub, token_prov=bad_prov, return_sentinel=True)
    assert is_denied(out), "OM-R004 failed: non-zero BOS provenance was not denied"


def verify_fail_closed_partitioner(registry: DomainRegistry) -> None:
    class _UnassignedModule(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.leak = nn.Linear(4, 4)

    try:
        partition_model_state(_UnassignedModule(), registry)
    except ValueError:
        pass
    else:
        raise AssertionError("Fail-closed partitioner failed to reject unassigned nn.Linear")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify OpenModel v1.0 compliance invariants.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    dev = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device

    print(f"Running OpenModel v1.0 Compliance Suite on device={dev}...")
    cfg = MODEL_PRESETS["tiny"]
    registry = DomainRegistry(cfg.domains)
    policy = default_openmodel_policy(registry)
    model = OpenModelSLM(cfg, policy).to(dev)

    verify_om_r001(model, registry, dev)
    print("[PASS] OM-R001 Non-Eager Gating & Denied vs. Absent Expert Branches")

    verify_warshall_and_bos(model, registry, dev)
    print("[PASS] OM-R004 Warshall Closure (Phi* = Phi) & CPU BOS Anchor Guard")

    verify_fail_closed_partitioner(registry)
    print("[PASS] OM-R005 Fail-Closed Parameter Partitioner")

    multi_report = audit_all_ticket_configurations(model, policy=policy, seq_len=16, device=dev)
    assert multi_report.passed, "OM-R003 Multi-Config Static Graph failed"
    summary_ops = {k: (v.authorized_config["gov_byte"], v.audited_ops) for k, v in multi_report.configs.items()}
    print(f"[PASS] OM-R003 Multi-Config Graph & Op-Mask Verification ({summary_ops})")

    bos_ind = run_bos_weight_independence_check(device=dev)
    assert bos_ind["passed"], f"BOS weight independence failed: {bos_ind}"
    print(f"[PASS] OM-R004 BOS Weight-Independence ({bos_ind})")

    tw = run_two_world_counterfactual(device=dev)
    assert tw["passed"], f"OM-R005 Two-World Counterfactual failed: {tw}"
    print(f"[PASS] OM-R005 Two-World Optimizer Freeze (max_diff={tw['max_logit_diff']})")

    dq = run_downgrade_quarantine_counterfactual(model, policy, device=dev)
    assert dq["passed"], f"OM-R004 Downgrade Quarantine failed: {dq}"
    print(f"[PASS] OM-R004 Authority Downgrade & KV Quarantine (max_diff={dq['max_logit_diff']})")

    canary = run_canary_memorization_test(device=dev, steps=80)
    assert canary["passed"], f"Canary memorization leakage test failed: {canary}"
    print(
        f"[PASS] Canary Non-Leakage (med_prob={canary['medical_canary_mean_prob']:.4f}, "
        f"pub_prob={canary['public_canary_mean_prob']:.4f}, pub_diff={canary['public_logit_diff']})"
    )

    print("ALL OPENMODEL v1.0 COMPLIANCE CHECKS PASSED")


if __name__ == "__main__":
    main()
