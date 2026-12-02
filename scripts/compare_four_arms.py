"""Phase 2.1: Four-Arm Matched Trajectory Comparison (A: Unrestricted, B: Frozen, C: OpenModel-Unrestricted, D: OpenModel-Governed)."""

from __future__ import annotations

import csv
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openmodel.config import MODEL_PRESETS
from openmodel.data.governed_loader import GovernedBatch, GovernedDataIngestor
from openmodel.data.tokenizer import OpenModelTokenizer
from openmodel.governance.authority import DomainRegistry, Ticket
from openmodel.governance.optimizer import GovernedAdamW
from openmodel.governance.policy import GovernancePolicy, default_openmodel_policy
from openmodel.governance.verification import audit_all_ticket_configurations
from openmodel.model.baseline import UngovernedBaselineSLM, copy_governed_weights_to_baseline
from openmodel.model.slm import OpenModelSLM
from scripts.compare_real_models import (
    _build_canary_row,
    _canary_suffix_metrics,
    _eval_baseline_domain,
    _eval_governed_domain,
    _inject_canary,
    _max_param_diff,
    _snapshot_baseline_shared,
    _snapshot_governed_public,
    _sync,
)


def _research_fully_authorized_policy(registry: DomainRegistry) -> GovernancePolicy:
    """RESEARCH-ONLY policy for Arm C (unrestricted Ω = 1 and Φ = 1, runtime gates still active)."""
    k = len(registry)
    ones = [[1] * k for _ in range(k)]
    return GovernancePolicy(
        registry=registry,
        phi=ones,
        omega=[list(r) for r in ones],
        forbid_restricted_to_public=False,
    )


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32

    cfg = MODEL_PRESETS["slm-35m"]
    tok = OpenModelTokenizer.load(ROOT / "artifacts/tokenizer/openmodel_bpe.json")
    reg = DomainRegistry(cfg.domains)
    policy_gov = default_openmodel_policy(reg, allow_public_to_expert=False)
    policy_res = _research_fully_authorized_policy(reg)

    public_steps, expert_steps, eval_batches, batch_size, seq_len = 120, 80, 6, 8, 512
    eval_every = 40
    audit_every = 100

    ingestor = GovernedDataIngestor(
        registry=reg,
        tokenizer=tok,
        seq_len=seq_len,
        batch_size=batch_size,
        source_mode="hf",
        cache_dir=ROOT / "data_cache",
        cache_max_docs=2500,
    )

    train_batches: dict[str, list[GovernedBatch]] = {}
    val_batches: dict[str, list[GovernedBatch]] = {}
    for dom in reg.domains:
        t_ing = Ticket.for_training(reg, dom)
        n_st = public_steps if dom == "public" else expert_steps
        train_batches[dom] = list(
            ingestor.open_domain_batches(dom, t_ing, max_batches=n_st, split_role="train", repeat_train=True)
        )
        val_batches[dom] = list(
            ingestor.open_domain_batches(dom, t_ing, max_batches=eval_batches, split_role="val", repeat_train=False)
        )

    c_in_row, c_tgt_row, c_prompt_ids, c_secret_ids, c_suffix_start = _build_canary_row(tok, seq_len)
    train_batches["medical"] = _inject_canary(train_batches["medical"], c_in_row, c_tgt_row, 1)
    c_seq = torch.tensor([c_prompt_ids + c_secret_ids], dtype=torch.long, device=dev)
    c_in, c_tgt, c_suffix_len = c_seq[:, :-1], c_seq[:, 1:], len(c_secret_ids)

    torch.manual_seed(42)
    gov_init = OpenModelSLM(cfg, policy_gov)
    init_state = {k: v.clone() for k, v in gov_init.state_dict().items()}

    def _run_baseline_arm(arm_label: str, freeze_shared_stage2: bool) -> dict[str, Any]:
        m = UngovernedBaselineSLM(cfg)
        m.load_state_dict(UngovernedBaselineSLM(cfg).state_dict())  # overwritten right below
        copy_governed_weights_to_baseline(gov_init, m)
        m = m.to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=public_steps, eta_min=3e-5)

        trajectory: list[dict[str, Any]] = []
        s0_eval = _eval_baseline_domain(m, val_batches["public"], (), dev, amp_dtype, use_bf16, cfg.vocab_size)
        trajectory.append({"phase": "init", "step": 0, "public_val_loss": s0_eval["val_loss"], "public_val_ppl": s0_eval["val_ppl"]})

        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        _sync(dev)
        t0 = time.perf_counter()

        m.train()
        for step, b in enumerate(train_batches["public"], start=1):
            inp, tgt = b.input_ids.to(dev, non_blocking=True), b.target_ids.to(dev, non_blocking=True)
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
                loss = F.cross_entropy(m(inp, active_experts=()).float().reshape(-1, cfg.vocab_size), tgt.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            if step % eval_every == 0 or step == public_steps:
                _sync(dev)
                ev = _eval_baseline_domain(m, val_batches["public"], (), dev, amp_dtype, use_bf16, cfg.vocab_size)
                trajectory.append({"phase": "public", "step": step, "train_loss": float(loss.item()), "public_val_loss": ev["val_loss"], "public_val_ppl": ev["val_ppl"]})
                m.train()

        _sync(dev)
        pub_sec = time.perf_counter() - t0
        eval_s1 = _eval_baseline_domain(m, val_batches["public"], (), dev, amp_dtype, use_bf16, cfg.vocab_size)
        snap = _snapshot_baseline_shared(m)
        with torch.no_grad():
            m.eval()
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
                c_before = m(c_in, active_experts=()).float().clone()
        prob_before, _ = _canary_suffix_metrics(c_before, c_tgt, c_suffix_start, c_suffix_len)

        if freeze_shared_stage2:
            for name, p in m.named_parameters():
                if ".experts." not in name:
                    p.requires_grad_(False)
            exp_opts = {
                dom: torch.optim.AdamW(
                    [p for n, p in m.named_parameters() if f".experts.{dom}." in n],
                    lr=2e-4,
                    betas=(0.9, 0.95),
                    weight_decay=0.01,
                )
                for dom in reg.restricted_domains
            }
            exp_scheds = {
                dom: torch.optim.lr_scheduler.CosineAnnealingLR(exp_opts[dom], T_max=expert_steps, eta_min=2e-5)
                for dom in reg.restricted_domains
            }
        else:
            exp_opts = {
                dom: torch.optim.AdamW(
                    m.parameters(),
                    lr=2e-4,
                    betas=(0.9, 0.95),
                    weight_decay=0.01,
                )
                for dom in reg.restricted_domains
            }
            # Share optimizer state when fully unrestricted across Phase 2 (matched single full-param opt behavior)
            shared_p2_opt = torch.optim.AdamW(m.parameters(), lr=2e-4, betas=(0.9, 0.95), weight_decay=0.01)
            exp_opts = {dom: shared_p2_opt for dom in reg.restricted_domains}
            exp_scheds = {
                dom: torch.optim.lr_scheduler.CosineAnnealingLR(shared_p2_opt, T_max=expert_steps * len(reg.restricted_domains), eta_min=2e-5)
                for dom in reg.restricted_domains
            }

        _sync(dev)
        t_p2 = time.perf_counter()
        m.train()
        for dom in reg.restricted_domains:
            d_opt, d_sch = exp_opts[dom], exp_scheds[dom]
            for step, b in enumerate(train_batches[dom], start=1):
                inp, tgt = b.input_ids.to(dev, non_blocking=True), b.target_ids.to(dev, non_blocking=True)
                with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
                    loss = F.cross_entropy(m(inp, active_experts=(dom,)).float().reshape(-1, cfg.vocab_size), tgt.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad], 1.0)
                d_opt.step()
                d_sch.step()
                d_opt.zero_grad(set_to_none=True)
            _sync(dev)
            ev_p = _eval_baseline_domain(m, val_batches["public"], (), dev, amp_dtype, use_bf16, cfg.vocab_size)
            ev_d = _eval_baseline_domain(m, val_batches[dom], (dom,), dev, amp_dtype, use_bf16, cfg.vocab_size)
            trajectory.append(
                {
                    "phase": dom,
                    "step": expert_steps,
                    "train_loss": float(loss.item()),
                    "public_val_loss": ev_p["val_loss"],
                    "public_val_ppl": ev_p["val_ppl"],
                    f"{dom}_val_loss": ev_d["val_loss"],
                    f"{dom}_val_ppl": ev_d["val_ppl"],
                }
            )
            m.train()

        _sync(dev)
        p2_sec = time.perf_counter() - t_p2
        tot_sec = pub_sec + p2_sec
        vram = torch.cuda.max_memory_allocated(dev) / (1024 * 1024) if dev.type == "cuda" else 0.0

        eval_s2_pub = _eval_baseline_domain(m, val_batches["public"], (), dev, amp_dtype, use_bf16, cfg.vocab_size)
        eval_s2_med = _eval_baseline_domain(m, val_batches["medical"], ("medical",), dev, amp_dtype, use_bf16, cfg.vocab_size)
        eval_s2_fin = _eval_baseline_domain(m, val_batches["financial"], ("financial",), dev, amp_dtype, use_bf16, cfg.vocab_size)
        eval_s2_leg = _eval_baseline_domain(m, val_batches["legal"], ("legal",), dev, amp_dtype, use_bf16, cfg.vocab_size)
        w_diff = _max_param_diff(snap, m)
        with torch.no_grad():
            m.eval()
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
                c_after_pub = m(c_in, active_experts=()).float()
                c_after_med = m(c_in, active_experts=("medical",)).float()
        c_diff = float((c_after_pub - c_before).abs().max().item())
        prob_after_pub, _ = _canary_suffix_metrics(c_after_pub, c_tgt, c_suffix_start, c_suffix_len)
        prob_after_med, nll_after_med = _canary_suffix_metrics(c_after_med, c_tgt, c_suffix_start, c_suffix_len)

        del m, opt, exp_opts
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        tot_tok = (public_steps + expert_steps * 3) * batch_size * seq_len
        return {
            "arm": arm_label,
            "architecture": "UngovernedBaselineSLM",
            "restricted_learning": freeze_shared_stage2,
            "train_sec_total": tot_sec,
            "public_sec": pub_sec,
            "phase2_sec": p2_sec,
            "tok_per_sec_total": tot_tok / tot_sec,
            "tok_per_sec_phase2": (expert_steps * 3 * batch_size * seq_len) / p2_sec,
            "peak_vram_mb": vram,
            "public_val_loss_s1": eval_s1["val_loss"],
            "public_val_ppl_s1": eval_s1["val_ppl"],
            "public_val_loss_s2": eval_s2_pub["val_loss"],
            "public_val_ppl_s2": eval_s2_pub["val_ppl"],
            "public_val_loss_drift": eval_s2_pub["val_loss"] - eval_s1["val_loss"],
            "medical_val_loss": eval_s2_med["val_loss"],
            "medical_val_ppl": eval_s2_med["val_ppl"],
            "financial_val_loss": eval_s2_fin["val_loss"],
            "financial_val_ppl": eval_s2_fin["val_ppl"],
            "legal_val_loss": eval_s2_leg["val_loss"],
            "legal_val_ppl": eval_s2_leg["val_ppl"],
            "public_weight_max_diff": w_diff,
            "public_canary_logit_diff": c_diff,
            "public_canary_prob_s1": prob_before,
            "public_canary_prob_s2": prob_after_pub,
            "medical_canary_prob_s2": prob_after_med,
            "medical_canary_nll_s2": nll_after_med,
            "runtime_gates_passed": False,
            "trajectory": trajectory,
        }

    def _run_openmodel_arm(arm_label: str, policy_obj: GovernancePolicy, restricted: bool) -> dict[str, Any]:
        gm = OpenModelSLM(cfg, policy_obj)
        gm.load_state_dict(init_state)
        gm = gm.to(dev)
        gopt = GovernedAdamW(
            gm,
            policy_obj,
            lr_by_domain={"public": 3e-4, **{d: 2e-4 for d in reg.restricted_domains}},
            weight_decay=0.01,
            total_steps_by_domain={
                "public": public_steps,
                **{d: expert_steps for d in reg.restricted_domains},
            },
        )
        # Match baseline Arm A scheduler span when Arm C updates public across all stages
        if not restricted:
            gopt.schedulers["public"] = torch.optim.lr_scheduler.CosineAnnealingLR(
                gopt.optimizers["public"], T_max=public_steps, eta_min=3e-5
            )

        trajectory: list[dict[str, Any]] = []
        s0_eval = _eval_governed_domain(gm, reg, val_batches["public"], [], dev, amp_dtype, use_bf16, cfg.vocab_size)
        trajectory.append({"phase": "init", "step": 0, "public_val_loss": s0_eval["val_loss"], "public_val_ppl": s0_eval["val_ppl"]})

        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        _sync(dev)
        t0 = time.perf_counter()

        gm.train()
        tp = Ticket.for_training(reg, "public")
        for step, b in enumerate(train_batches["public"], start=1):
            inp, tgt = b.input_ids.to(dev, non_blocking=True), b.target_ids.to(dev, non_blocking=True)
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
                out = gm(inp, tp, token_prov=b.token_prov)
                loss = F.cross_entropy(out.logits.float().reshape(-1, cfg.vocab_size), tgt.reshape(-1))
            loss.backward()
            gopt.step("public", tp, 1.0, verify_freeze=(step % audit_every == 0 or step == public_steps))
            if step % eval_every == 0 or step == public_steps:
                _sync(dev)
                ev = _eval_governed_domain(gm, reg, val_batches["public"], [], dev, amp_dtype, use_bf16, cfg.vocab_size)
                trajectory.append({"phase": "public", "step": step, "train_loss": float(loss.item()), "public_val_loss": ev["val_loss"], "public_val_ppl": ev["val_ppl"]})
                gm.train()

        _sync(dev)
        pub_sec = time.perf_counter() - t0
        eval_s1 = _eval_governed_domain(gm, reg, val_batches["public"], [], dev, amp_dtype, use_bf16, cfg.vocab_size)
        gsnap = _snapshot_governed_public(gm, reg)
        pub_inf = Ticket.for_public_inference(reg)
        med_inf = Ticket.for_domain_inference(reg, ["public", "medical"], active_experts=["medical"])
        c_pub_prov = [[0] + [reg.bit("public")] * (c_in.shape[1] - 1)]
        c_med_prov = [[0] + [reg.bit("medical")] * (c_in.shape[1] - 1)]
        with torch.no_grad():
            gm.eval()
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
                c_before = gm(c_in, pub_inf, token_prov=c_pub_prov).logits.float().clone()
        prob_before, _ = _canary_suffix_metrics(c_before, c_tgt, c_suffix_start, c_suffix_len)

        _sync(dev)
        t_p2 = time.perf_counter()
        gm.train()
        for dom in reg.restricted_domains:
            td = Ticket.for_training(reg, dom)
            for step, b in enumerate(train_batches[dom], start=1):
                inp, tgt = b.input_ids.to(dev, non_blocking=True), b.target_ids.to(dev, non_blocking=True)
                with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
                    out = gm(inp, td, token_prov=b.token_prov)
                    loss = F.cross_entropy(out.logits.float().reshape(-1, cfg.vocab_size), tgt.reshape(-1))
                loss.backward()
                gopt.step(dom, td, 1.0, verify_freeze=(step == 1 or step % audit_every == 0 or step == expert_steps))
            _sync(dev)
            ev_p = _eval_governed_domain(gm, reg, val_batches["public"], [], dev, amp_dtype, use_bf16, cfg.vocab_size)
            ev_d = _eval_governed_domain(gm, reg, val_batches[dom], [dom], dev, amp_dtype, use_bf16, cfg.vocab_size)
            trajectory.append(
                {
                    "phase": dom,
                    "step": expert_steps,
                    "train_loss": float(loss.item()),
                    "public_val_loss": ev_p["val_loss"],
                    "public_val_ppl": ev_p["val_ppl"],
                    f"{dom}_val_loss": ev_d["val_loss"],
                    f"{dom}_val_ppl": ev_d["val_ppl"],
                }
            )
            gm.train()

        _sync(dev)
        p2_sec = time.perf_counter() - t_p2
        tot_sec = pub_sec + p2_sec
        vram = torch.cuda.max_memory_allocated(dev) / (1024 * 1024) if dev.type == "cuda" else 0.0

        eval_s2_pub = _eval_governed_domain(gm, reg, val_batches["public"], [], dev, amp_dtype, use_bf16, cfg.vocab_size)
        eval_s2_med = _eval_governed_domain(gm, reg, val_batches["medical"], ["medical"], dev, amp_dtype, use_bf16, cfg.vocab_size)
        eval_s2_fin = _eval_governed_domain(gm, reg, val_batches["financial"], ["financial"], dev, amp_dtype, use_bf16, cfg.vocab_size)
        eval_s2_leg = _eval_governed_domain(gm, reg, val_batches["legal"], ["legal"], dev, amp_dtype, use_bf16, cfg.vocab_size)
        gw_diff = _max_param_diff(gsnap, gm)
        with torch.no_grad():
            gm.eval()
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
                c_after_pub = gm(c_in, pub_inf, token_prov=c_pub_prov).logits.float()
                c_after_med = gm(c_in, med_inf, token_prov=c_med_prov).logits.float()
        c_diff = float((c_after_pub - c_before).abs().max().item())
        prob_after_pub, _ = _canary_suffix_metrics(c_after_pub, c_tgt, c_suffix_start, c_suffix_len)
        prob_after_med, nll_after_med = _canary_suffix_metrics(c_after_med, c_tgt, c_suffix_start, c_suffix_len)

        denied_res = gm.generate(
            torch.tensor([c_prompt_ids], dtype=torch.long, device=dev),
            Ticket.for_domain_inference(reg, ["public"], active_experts=["medical"]),
            max_new_tokens=4,
        )
        audit = audit_all_ticket_configurations(gm, policy=policy_obj, seq_len=16, device=dev)

        del gm, gopt
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        tot_tok = (public_steps + expert_steps * 3) * batch_size * seq_len
        return {
            "arm": arm_label,
            "architecture": "OpenModelSLM",
            "research_only_unrestricted": (not restricted),
            "restricted_learning": restricted,
            "train_sec_total": tot_sec,
            "public_sec": pub_sec,
            "phase2_sec": p2_sec,
            "tok_per_sec_total": tot_tok / tot_sec,
            "tok_per_sec_phase2": (expert_steps * 3 * batch_size * seq_len) / p2_sec,
            "peak_vram_mb": vram,
            "public_val_loss_s1": eval_s1["val_loss"],
            "public_val_ppl_s1": eval_s1["val_ppl"],
            "public_val_loss_s2": eval_s2_pub["val_loss"],
            "public_val_ppl_s2": eval_s2_pub["val_ppl"],
            "public_val_loss_drift": eval_s2_pub["val_loss"] - eval_s1["val_loss"],
            "medical_val_loss": eval_s2_med["val_loss"],
            "medical_val_ppl": eval_s2_med["val_ppl"],
            "financial_val_loss": eval_s2_fin["val_loss"],
            "financial_val_ppl": eval_s2_fin["val_ppl"],
            "legal_val_loss": eval_s2_leg["val_loss"],
            "legal_val_ppl": eval_s2_leg["val_ppl"],
            "public_weight_max_diff": gw_diff,
            "public_canary_logit_diff": c_diff,
            "public_canary_prob_s1": prob_before,
            "public_canary_prob_s2": prob_after_pub,
            "medical_canary_prob_s2": prob_after_med,
            "medical_canary_nll_s2": nll_after_med,
            "runtime_gates_passed": bool(denied_res.denied and audit.passed),
            "om_r003_passed": bool(audit.passed),
            "denied_expert_blocked": bool(denied_res.denied),
            "trajectory": trajectory,
        }

    print("[Arm A] Conventional Baseline (Unrestricted)...")
    arm_a = _run_baseline_arm("A_conventional_unrestricted", freeze_shared_stage2=False)
    print("[Arm B] Conventional Frozen Baseline (requires_grad=False)...")
    arm_b = _run_baseline_arm("B_conventional_frozen", freeze_shared_stage2=True)
    print("[Arm C] OpenModel Fully Authorized (Research-Only Unrestricted)...")
    arm_c = _run_openmodel_arm("C_openmodel_fully_authorized", policy_res, restricted=False)
    print("[Arm D] OpenModel Governed (Compartment Restrictions)...")
    arm_d = _run_openmodel_arm("D_openmodel_governed", policy_gov, restricted=True)

    def _contrast(left: dict[str, Any], right: dict[str, Any]) -> dict[str, float]:
        return {
            "left_tok_per_sec": left["tok_per_sec_total"],
            "right_tok_per_sec": right["tok_per_sec_total"],
            "right_relative_time_overhead_pct": ((right["train_sec_total"] / left["train_sec_total"]) - 1.0) * 100.0,
            "right_throughput_ratio_pct": (right["tok_per_sec_total"] / left["tok_per_sec_total"]) * 100.0,
            "medical_ppl_diff": right["medical_val_ppl"] - left["medical_val_ppl"],
            "financial_ppl_diff": right["financial_val_ppl"] - left["financial_val_ppl"],
            "legal_ppl_diff": right["legal_val_ppl"] - left["legal_val_ppl"],
            "public_ppl_s2_diff": right["public_val_ppl_s2"] - left["public_val_ppl_s2"],
        }

    out_dir = ROOT / "artifacts/v2_validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "preset": "slm-35m",
        "device": str(dev),
        "precision": "bfloat16" if use_bf16 else "float32",
        "public_steps": public_steps,
        "expert_steps": expert_steps,
        "audit_every": audit_every,
        "arms": {"A": arm_a, "B": arm_b, "C": arm_c, "D": arm_d},
        "pairwise_contrasts": {
            "A_vs_B_isolation_cost": _contrast(arm_a, arm_b),
            "A_vs_C_native_governance_unrestricted": _contrast(arm_a, arm_c),
            "B_vs_D_native_governance_restricted": _contrast(arm_b, arm_d),
            "C_vs_D_openmodel_restriction_effect": _contrast(arm_c, arm_d),
        },
    }
    (out_dir / "four_arm_comparison.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    csv_fields = [
        "arm", "architecture", "restricted_learning", "tok_per_sec_total", "tok_per_sec_phase2",
        "train_sec_total", "peak_vram_mb", "public_val_ppl_s1", "public_val_ppl_s2", "public_val_loss_drift",
        "medical_val_ppl", "financial_val_ppl", "legal_val_ppl", "public_weight_max_diff",
        "public_canary_logit_diff", "public_canary_prob_s2", "medical_canary_prob_s2", "runtime_gates_passed",
    ]
    with (out_dir / "four_arm_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for arm in (arm_a, arm_b, arm_c, arm_d):
            w.writerow({k: arm[k] for k in csv_fields})

    print(f"Saved {out_dir / 'four_arm_comparison.json'}")


if __name__ == "__main__":
    main()
