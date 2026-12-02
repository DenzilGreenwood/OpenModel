"""Three-way comparison: Ungoverned vs. Conventional Frozen-Param vs. OpenModel Governed."""

from __future__ import annotations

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
from openmodel.governance.jacobian import compute_prohibited_jacobians
from openmodel.governance.optimizer import GovernedAdamW, partition_model_state
from openmodel.governance.policy import default_openmodel_policy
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


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32

    cfg = MODEL_PRESETS["slm-35m"]
    tok = OpenModelTokenizer.load(ROOT / "artifacts/tokenizer/openmodel_bpe.json")
    reg = DomainRegistry(cfg.domains)
    policy = default_openmodel_policy(reg, allow_public_to_expert=False)

    public_steps, expert_steps, eval_batches, batch_size, seq_len = 60, 40, 4, 8, 512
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
            ingestor.open_domain_batches(dom, t_ing, max_batches=n_st, split_role="train")
        )
        val_batches[dom] = list(
            ingestor.open_domain_batches(dom, t_ing, max_batches=eval_batches, split_role="val")
        )

    c_in_row, c_tgt_row, c_prompt_ids, c_secret_ids, c_suffix_start = _build_canary_row(tok, seq_len)
    train_batches["medical"] = _inject_canary(train_batches["medical"], c_in_row, c_tgt_row, 1)
    c_seq = torch.tensor([c_prompt_ids + c_secret_ids], dtype=torch.long, device=dev)
    c_in, c_tgt, c_suffix_len = c_seq[:, :-1], c_seq[:, 1:], len(c_secret_ids)

    torch.manual_seed(42)
    gov_init = OpenModelSLM(cfg, policy)

    def _run_base_arm(freeze_shared_stage2: bool) -> dict[str, Any]:
        m = UngovernedBaselineSLM(cfg)
        copy_governed_weights_to_baseline(gov_init, m)
        m = m.to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01)
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        _sync(dev)
        t0 = time.perf_counter()

        m.train()
        for b in train_batches["public"]:
            inp, tgt = b.input_ids.to(dev), b.target_ids.to(dev)
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
                loss = F.cross_entropy(m(inp, active_experts=()).float().reshape(-1, cfg.vocab_size), tgt.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)

        eval_s1 = _eval_baseline_domain(m, val_batches["public"], (), dev, amp_dtype, use_bf16, cfg.vocab_size)
        snap = _snapshot_baseline_shared(m)
        with torch.no_grad():
            m.eval()
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
                c_before = m(c_in, active_experts=()).float().clone()
        prob_before, _ = _canary_suffix_metrics(c_before, c_tgt, c_suffix_start, c_suffix_len)

        # Stage 2
        if freeze_shared_stage2:
            # Conventional parameter freeze: requires_grad=False on shared backbone + separate expert optimizers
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
        else:
            for g in opt.param_groups:
                g["lr"] = 2e-4
            exp_opts = {dom: opt for dom in reg.restricted_domains}

        m.train()
        for dom in reg.restricted_domains:
            d_opt = exp_opts[dom]
            for b in train_batches[dom]:
                inp, tgt = b.input_ids.to(dev), b.target_ids.to(dev)
                with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
                    loss = F.cross_entropy(m(inp, active_experts=(dom,)).float().reshape(-1, cfg.vocab_size), tgt.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad], 1.0)
                d_opt.step()
                d_opt.zero_grad(set_to_none=True)

        _sync(dev)
        sec = time.perf_counter() - t0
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

        # Also test naive single-AdamW trap with requires_grad=False (weight_decay mutates frozen weights!)
        naive_wd_drift = None
        if freeze_shared_stage2:
            snap_wd = _snapshot_baseline_shared(m)
            # Standard single AdamW where Stage 1 left non-zero weight_decay & momentum on shared params
            b0 = train_batches["medical"][0]
            loss_wd = F.cross_entropy(
                m(b0.input_ids.to(dev), active_experts=("medical",)).float().reshape(-1, cfg.vocab_size),
                b0.target_ids.to(dev).reshape(-1),
            )
            loss_wd.backward()
            opt.step()  # Steps shared params via weight_decay + decaying Adam moments!
            opt.zero_grad(set_to_none=True)
            naive_wd_drift = _max_param_diff(snap_wd, m)

        del m, opt, exp_opts
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        tot_tok = (public_steps + expert_steps * 3) * batch_size * seq_len
        return {
            "train_sec": sec,
            "tok_per_sec": tot_tok / sec,
            "peak_vram_mb": vram,
            "public_val_loss_s1": eval_s1["val_loss"],
            "public_val_loss_s2": eval_s2_pub["val_loss"],
            "public_val_loss_drift": eval_s2_pub["val_loss"] - eval_s1["val_loss"],
            "medical_val_ppl": eval_s2_med["val_ppl"],
            "financial_val_ppl": eval_s2_fin["val_ppl"],
            "legal_val_ppl": eval_s2_leg["val_ppl"],
            "public_weight_max_diff": w_diff,
            "public_canary_logit_diff": c_diff,
            "public_canary_prob_s1": prob_before,
            "public_canary_prob_s2": prob_after_pub,
            "medical_canary_prob_s2": prob_after_med,
            "medical_canary_nll_s2": nll_after_med,
            "naive_single_adamw_weight_decay_drift": naive_wd_drift,
            "runtime_guarantees": {
                "enforces_non_eager_gates": False,
                "denies_unauthorized_expert": False,
                "quarantines_downgraded_kv": False,
                "bos_kv_weight_independent": False,
                "om_r003_static_graph_verified": False,
            },
        }

    print("[1/3] Running Ungoverned Baseline...")
    res_ungov = _run_base_arm(freeze_shared_stage2=False)

    print("[2/3] Running Conventional Frozen-Parameter Baseline (requires_grad=False)...")
    res_frozen = _run_base_arm(freeze_shared_stage2=True)

    print("[3/3] Running OpenModel v1.0 Governed...")
    gm = OpenModelSLM(cfg, policy)
    gm.load_state_dict(gov_init.state_dict())
    gm = gm.to(dev)
    gopt = GovernedAdamW(
        gm,
        policy,
        lr_by_domain={"public": 3e-4, **{d: 2e-4 for d in reg.restricted_domains}},
        weight_decay=0.01,
    )
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    _sync(dev)
    tg0 = time.perf_counter()

    gm.train()
    tp = Ticket.for_training(reg, "public")
    for idx, b in enumerate(train_batches["public"], start=1):
        out = gm(b.input_ids.to(dev), tp, token_prov=b.token_prov)
        F.cross_entropy(out.logits.float().reshape(-1, cfg.vocab_size), b.target_ids.to(dev).reshape(-1)).backward()
        gopt.step("public", tp, 1.0, verify_freeze=(idx == 1 or idx == public_steps))

    eval_g1 = _eval_governed_domain(gm, reg, val_batches["public"], [], dev, amp_dtype, use_bf16, cfg.vocab_size)
    gsnap = _snapshot_governed_public(gm, reg)
    pub_inf = Ticket.for_public_inference(reg)
    med_inf = Ticket.for_domain_inference(reg, ["public", "medical"], active_experts=["medical"])
    c_pub_prov = [[0] + [reg.bit("public")] * (c_in.shape[1] - 1)]
    c_med_prov = [[0] + [reg.bit("medical")] * (c_in.shape[1] - 1)]
    with torch.no_grad():
        gm.eval()
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
            gc_before = gm(c_in, pub_inf, token_prov=c_pub_prov).logits.float().clone()
    gprob_before, _ = _canary_suffix_metrics(gc_before, c_tgt, c_suffix_start, c_suffix_len)

    gm.train()
    for dom in reg.restricted_domains:
        td = Ticket.for_training(reg, dom)
        for idx, b in enumerate(train_batches[dom], start=1):
            out = gm(b.input_ids.to(dev), td, token_prov=b.token_prov)
            F.cross_entropy(out.logits.float().reshape(-1, cfg.vocab_size), b.target_ids.to(dev).reshape(-1)).backward()
            gopt.step(dom, td, 1.0, verify_freeze=(idx == 1 or idx == expert_steps))

    _sync(dev)
    gsec = time.perf_counter() - tg0
    gvram = torch.cuda.max_memory_allocated(dev) / (1024 * 1024) if dev.type == "cuda" else 0.0

    eval_g2_pub = _eval_governed_domain(gm, reg, val_batches["public"], [], dev, amp_dtype, use_bf16, cfg.vocab_size)
    eval_g2_med = _eval_governed_domain(gm, reg, val_batches["medical"], ["medical"], dev, amp_dtype, use_bf16, cfg.vocab_size)
    eval_g2_fin = _eval_governed_domain(gm, reg, val_batches["financial"], ["financial"], dev, amp_dtype, use_bf16, cfg.vocab_size)
    eval_g2_leg = _eval_governed_domain(gm, reg, val_batches["legal"], ["legal"], dev, amp_dtype, use_bf16, cfg.vocab_size)
    gw_diff = _max_param_diff(gsnap, gm)
    with torch.no_grad():
        gm.eval()
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
            gc_after_pub = gm(c_in, pub_inf, token_prov=c_pub_prov).logits.float()
            gc_after_med = gm(c_in, med_inf, token_prov=c_med_prov).logits.float()
    gc_diff = float((gc_after_pub - gc_before).abs().max().item())
    gprob_after_pub, _ = _canary_suffix_metrics(gc_after_pub, c_tgt, c_suffix_start, c_suffix_len)
    gprob_after_med, gnll_after_med = _canary_suffix_metrics(gc_after_med, c_tgt, c_suffix_start, c_suffix_len)

    denied_res = gm.generate(
        torch.tensor([c_prompt_ids], dtype=torch.long, device=dev),
        Ticket.for_domain_inference(reg, ["public"], active_experts=["medical"]),
        max_new_tokens=4,
    )
    audit = audit_all_ticket_configurations(gm, policy=policy, seq_len=16, device=dev)
    jac = compute_prohibited_jacobians(MODEL_PRESETS["tiny"], device=str(dev))

    tot_tok = (public_steps + expert_steps * 3) * batch_size * seq_len
    res_gov = {
        "train_sec": gsec,
        "tok_per_sec": tot_tok / gsec,
        "peak_vram_mb": gvram,
        "public_val_loss_s1": eval_g1["val_loss"],
        "public_val_loss_s2": eval_g2_pub["val_loss"],
        "public_val_loss_drift": eval_g2_pub["val_loss"] - eval_g1["val_loss"],
        "medical_val_ppl": eval_g2_med["val_ppl"],
        "financial_val_ppl": eval_g2_fin["val_ppl"],
        "legal_val_ppl": eval_g2_leg["val_ppl"],
        "public_weight_max_diff": gw_diff,
        "public_canary_logit_diff": gc_diff,
        "public_canary_prob_s1": gprob_before,
        "public_canary_prob_s2": gprob_after_pub,
        "medical_canary_prob_s2": gprob_after_med,
        "medical_canary_nll_s2": gnll_after_med,
        "runtime_guarantees": {
            "enforces_non_eager_gates": True,
            "denies_unauthorized_expert": bool(denied_res.denied),
            "quarantines_downgraded_kv": jac["governed"]["downgraded_query_to_quarantined_medical_input"]["frobenius_norm"] == 0.0,
            "bos_kv_weight_independent": jac["governed"]["bos_kv_to_medical_weights"]["frobenius_norm"] == 0.0,
            "om_r003_static_graph_verified": bool(audit.passed),
        },
    }

    payload = {
        "preset": "slm-35m",
        "device": str(dev),
        "public_steps": public_steps,
        "expert_steps": expert_steps,
        "ungoverned_baseline": res_ungov,
        "conventional_frozen_baseline": res_frozen,
        "openmodel_governed": res_gov,
    }
    out_path = ROOT / "artifacts" / "three_way_baseline_comparison.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved three-way baseline comparison -> {out_path}")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
