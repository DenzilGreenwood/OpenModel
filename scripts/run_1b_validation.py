"""Validate OpenModel v1.0 at 1.04B parameters (`slm-1b`) on a single 16 GB GPU.

Runs five self-contained empirical parts and saves fresh artifacts without altering prior 35M-500M reports:
1. Exact 1.04B compartment sizing, Stage-1 public warmup, and CPU offload of frozen public AdamW moments.
2. Full-compartment hashing speedup (legacy pageable 1T vs. pinned 1T vs. pinned 4T + weights-only + GPU FP).
3. Stage-2 medical isolation, optimizer-state invariance, authorized canary learning, runtime G1-G6 gates.
4. Structural graph disconnection + Rademacher Jacobian probes + counterfactual independence at 1.04B.
5. Interleaved 5-mode Stage-2 throughput benchmark vs. Conventional_Frozen (`bs=2, seq_len=512, ckpt=True`).
"""

from __future__ import annotations

import csv
import gc
import json
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openmodel.config import MODEL_PRESETS
from openmodel.governance.auditor import (
    PinnedParallelHasher,
    TieredFreezeAuditor,
    calibrate_shard_mb,
    gpu_noncrypto_fingerprint,
)
from openmodel.governance.authority import DomainRegistry, Ticket
from openmodel.governance.jacobian import (
    _estimate_rademacher_for_outputs,
    _rademacher_tensor,
)
from openmodel.governance.optimizer import GovernedAdamW
from openmodel.governance.policy import default_openmodel_policy
from openmodel.governance.sentinel import is_denied
from openmodel.model.baseline import UngovernedBaselineSLM, copy_governed_weights_to_baseline
from openmodel.model.slm import OpenModelSLM


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _free_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _eval_canary_metrics(
    model: OpenModelSLM,
    ticket: Ticket,
    canary_ids: torch.Tensor,
    prov: list[list[int]],
    amp_dtype: torch.dtype,
    use_bf16: bool,
) -> dict[str, float]:
    """Compute mean NLL, mean target probability, and greedy next-token match on a canary sequence."""
    model.eval()
    with torch.no_grad():
        with torch.amp.autocast(
            device_type=canary_ids.device.type, dtype=amp_dtype, enabled=use_bf16
        ):
            out = model(canary_ids[:, :-1], ticket, token_prov=[prov[0][:-1]])
            assert out.logits is not None and not out.denied
            logits = out.logits.float()
            targets = canary_ids[:, 1:]
            log_probs = F.log_softmax(logits, dim=-1)
            tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            tok_p = tok_lp.exp()
            preds = logits.argmax(dim=-1)
            greedy_acc = float((preds == targets).float().mean().item())
            return {
                "mean_nll": float((-tok_lp).mean().item()),
                "mean_prob": float(tok_p.mean().item()),
                "greedy_acc": greedy_acc,
            }


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for 1.04B validation benchmark")
    dev = torch.device("cuda")
    use_bf16 = torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32

    cfg = MODEL_PRESETS["slm-1b"]
    reg = DomainRegistry(cfg.domains)
    policy = default_openmodel_policy(reg)

    report: dict[str, Any] = {
        "preset": "slm-1b",
        "device_name": torch.cuda.get_device_name(dev),
        "precision": "bf16_autocast_fp32_weights" if use_bf16 else "fp32",
        "config": cfg.to_dict(),
    }

    # =========================================================================
    # PART 1: Exact 1.04B Parameter Sizing, Stage-1 Public Warmup, & CPU Offload
    # =========================================================================
    print("\n=== Part 1: slm-1b Instantiation, Stage-1 Public Warmup & Optimizer CPU Offload ===")
    torch.manual_seed(42)
    model = OpenModelSLM(cfg, policy).to(dev)
    model.enable_gradient_checkpointing(True)
    param_counts = model.parameter_counts()
    report["parameter_counts"] = param_counts
    print(f"Parameter counts: {param_counts}")

    opt = GovernedAdamW(model, policy, lr_by_domain={"public": 3e-4, "medical": 2e-4})
    opt.set_requires_grad_for_stage("public")

    tp = Ticket.for_training(reg, "public")
    stage1_seq_len = 512
    stage1_step_times_ms: list[float] = []
    torch.cuda.reset_peak_memory_stats(dev)
    model.train()
    for step_i in range(3):
        try:
            in_ids = torch.randint(4, cfg.vocab_size, (1, stage1_seq_len), device=dev)
            in_ids[:, 0] = 1
            tgts = torch.randint(4, cfg.vocab_size, (1, stage1_seq_len), device=dev)
            prov = [[0] + [reg.bit("public")] * (stage1_seq_len - 1)]
            _sync(dev)
            t0 = time.perf_counter()
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_bf16):
                out = model(in_ids, tp, token_prov=prov)
                loss = F.cross_entropy(out.logits.float().reshape(-1, cfg.vocab_size), tgts.reshape(-1))
            loss.backward()
            opt.step("public", tp, grad_clip=1.0, verify_freeze=False)
            _sync(dev)
            stage1_step_times_ms.append((time.perf_counter() - t0) * 1000.0)
        except torch.cuda.OutOfMemoryError:
            _free_cuda()
            stage1_seq_len = 256
            in_ids = torch.randint(4, cfg.vocab_size, (1, stage1_seq_len), device=dev)
            in_ids[:, 0] = 1
            tgts = torch.randint(4, cfg.vocab_size, (1, stage1_seq_len), device=dev)
            prov = [[0] + [reg.bit("public")] * (stage1_seq_len - 1)]
            _sync(dev)
            t0 = time.perf_counter()
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_bf16):
                out = model(in_ids, tp, token_prov=prov)
                loss = F.cross_entropy(out.logits.float().reshape(-1, cfg.vocab_size), tgts.reshape(-1))
            loss.backward()
            opt.step("public", tp, grad_clip=1.0, verify_freeze=False)
            _sync(dev)
            stage1_step_times_ms.append((time.perf_counter() - t0) * 1000.0)

    del in_ids, tgts, out, loss
    _sync(dev)
    stage1_peak_alloc_mb = torch.cuda.max_memory_allocated(dev) / (1024**2)
    stage1_peak_res_mb = torch.cuda.max_memory_reserved(dev) / (1024**2)
    vram_alloc_before_offload_mb = torch.cuda.memory_allocated(dev) / (1024**2)
    vram_res_before_offload_mb = torch.cuda.memory_reserved(dev) / (1024**2)

    dig_before_offload = opt.group_state_digest("public")
    offload_map = opt.offload_frozen_optimizer_states("medical")
    _free_cuda()
    vram_alloc_after_offload_mb = torch.cuda.memory_allocated(dev) / (1024**2)
    vram_res_after_offload_mb = torch.cuda.memory_reserved(dev) / (1024**2)
    dig_after_offload = opt.group_state_digest("public")
    assert dig_before_offload == dig_after_offload, "CPU optimizer offload mutated public SHA-256 digest!"

    part1_summary = {
        "stage1_batch_size": 1,
        "stage1_seq_len": stage1_seq_len,
        "stage1_steps": len(stage1_step_times_ms),
        "stage1_step_ms_median": statistics.median(stage1_step_times_ms),
        "stage1_peak_vram_alloc_mb": stage1_peak_alloc_mb,
        "stage1_peak_vram_reserved_mb": stage1_peak_res_mb,
        "vram_alloc_before_offload_mb": vram_alloc_before_offload_mb,
        "vram_alloc_after_offload_mb": vram_alloc_after_offload_mb,
        "vram_alloc_freed_mb": vram_alloc_before_offload_mb - vram_alloc_after_offload_mb,
        "vram_res_before_offload_mb": vram_res_before_offload_mb,
        "vram_res_after_offload_mb": vram_res_after_offload_mb,
        "offloaded_bytes": offload_map,
        "public_digest_preserved_across_offload": True,
    }
    report["part1_stage1_and_offload"] = part1_summary
    print(
        f"Stage-1 seq={stage1_seq_len}: step={part1_summary['stage1_step_ms_median']:.1f} ms | "
        f"peak alloc={stage1_peak_alloc_mb:.1f} MiB | "
        f"VRAM alloc before->after offload: {vram_alloc_before_offload_mb:.1f} -> {vram_alloc_after_offload_mb:.1f} MiB "
        f"(freed {part1_summary['vram_alloc_freed_mb']:.1f} MiB; digest intact)"
    )

    # =========================================================================
    # PART 2: Full-Compartment Hashing Speedup at 1.04B (with Offloaded Moments)
    # =========================================================================
    print("\n=== Part 2: Full-Compartment Hashing Speedup at 1.04B ===")
    pub_part = opt.partitions["public"]
    pub_opt = opt.optimizers["public"]

    _sync(dev)
    t0 = time.perf_counter()
    legacy_dig = opt.group_state_digest("public")
    legacy_ms = (time.perf_counter() - t0) * 1000.0
    assert legacy_dig == dig_after_offload

    h1 = PinnedParallelHasher(shard_bytes=16 * 1024 * 1024, num_workers=1, use_pinned=True)
    _ = h1.hash_compartment_full("public", pub_part, pub_opt)
    p1_runs = [h1.hash_compartment_full("public", pub_part, pub_opt) for _ in range(3)]
    p1_ms = statistics.median(r["total_ms"] for r in p1_runs)
    total_bytes = p1_runs[0]["total_bytes"]
    shard_count_total = p1_runs[0]["shard_count"]
    h1.close()

    h4 = PinnedParallelHasher(shard_bytes=16 * 1024 * 1024, num_workers=4, use_pinned=True)
    _ = h4.hash_compartment_full("public", pub_part, pub_opt)
    p4_runs = [h4.hash_compartment_full("public", pub_part, pub_opt) for _ in range(3)]
    p4_ms = statistics.median(r["total_ms"] for r in p4_runs)
    p4_d2h_ms = statistics.median(r["d2h_ms"] for r in p4_runs)

    # Also measure public weights-only seal (GPU-only tensors)
    _ = h4.hash_compartment_full("public", pub_part, optimizer=None)
    w4_runs = [h4.hash_compartment_full("public", pub_part, optimizer=None) for _ in range(3)]
    w4_ms = statistics.median(r["total_ms"] for r in w4_runs)
    w4_bytes = w4_runs[0]["total_bytes"]
    w4_shards = w4_runs[0]["shard_count"]
    h4.close()

    _ = gpu_noncrypto_fingerprint(pub_part)
    fp_times: list[float] = []
    for _ in range(5):
        _sync(dev)
        tf0 = time.perf_counter()
        fp = gpu_noncrypto_fingerprint(pub_part)
        _sync(dev)
        fp_times.append((time.perf_counter() - tf0) * 1000.0)
    fp_ms = statistics.median(fp_times)

    total_gb = total_bytes / (1024**3)
    w4_gb = w4_bytes / (1024**3)
    part2_summary = {
        "total_bytes_with_offloaded_moments": total_bytes,
        "total_mb_with_offloaded_moments": total_bytes / (1024**2),
        "shard_count_M_total_16mb": shard_count_total,
        "legacy_pageable_1t_ms": legacy_ms,
        "legacy_gbps": total_gb / (legacy_ms / 1000.0),
        "pinned_1t_ms": p1_ms,
        "pinned_1t_gbps": total_gb / (p1_ms / 1000.0),
        "pinned_4t_ms": p4_ms,
        "pinned_4t_d2h_ms": p4_d2h_ms,
        "pinned_4t_gbps": total_gb / (p4_ms / 1000.0),
        "speedup_vs_legacy": legacy_ms / p4_ms,
        "weights_only_bytes": w4_bytes,
        "weights_only_mb": w4_bytes / (1024**2),
        "weights_only_shards_M_16mb": w4_shards,
        "weights_only_pinned_4t_ms": w4_ms,
        "weights_only_pinned_4t_gbps": w4_gb / (w4_ms / 1000.0),
        "gpu_noncrypto_fingerprint_ms": fp_ms,
        "gpu_fingerprint_non_cryptographic": fp["non_cryptographic"],
    }
    report["part2_hashing_speedups"] = part2_summary
    print(
        f"Total (weights+offloaded moments): {part2_summary['total_mb_with_offloaded_moments']:.1f} MiB (M={shard_count_total}) | "
        f"legacy={legacy_ms:.1f} ms -> pinned 4T={p4_ms:.1f} ms ({part2_summary['speedup_vs_legacy']:.2f}x, {part2_summary['pinned_4t_gbps']:.2f} GB/s)"
    )
    print(
        f"Weights-only (GPU): {part2_summary['weights_only_mb']:.1f} MiB (M={w4_shards}) | "
        f"pinned 4T={w4_ms:.1f} ms ({part2_summary['weights_only_pinned_4t_gbps']:.2f} GB/s) | "
        f"GPU non-crypto fp={fp_ms:.2f} ms"
    )

    # =========================================================================
    # PART 3: Stage-2 Medical Isolation, Canary Acquisition, & G1-G6 at 1.04B
    # =========================================================================
    print("\n=== Part 3: Stage-2 Isolation, Optimizer Invariance, Canary Learning & Gates at 1.04B ===")
    opt.set_requires_grad_for_stage("medical")
    frozen_doms = ["public", "financial", "legal"]
    digs_before = opt.all_group_digests()

    pub_inf_t = Ticket.for_public_inference(reg)
    med_inf_t = Ticket.for_domain_inference(reg, ["public", "medical"], active_experts=["medical"])
    med_train_t = Ticket.for_training(reg, "medical")

    probe_ids = torch.randint(4, cfg.vocab_size, (1, 64), device=dev)
    probe_ids[:, 0] = 1
    probe_prov = [[0] + [reg.bit("public")] * 63]
    model.eval()
    with torch.no_grad():
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_bf16):
            pub_logits_before = model(probe_ids, pub_inf_t, token_prov=probe_prov).logits.detach().float().cpu()

    # Deterministic medical canary sequence (24 tokens) repeated cleanly in Stage-2 medical batches
    canary_toks = torch.tensor(
        [[1] + [12000 + (i * 137) % 4000 for i in range(23)]],
        dtype=torch.long,
        device=dev,
    )
    canary_prov_pub = [[0] + [reg.bit("public")] * 23]
    canary_prov_med = [[0] + [reg.bit("medical")] * 23]

    pre_pub_canary = _eval_canary_metrics(model, pub_inf_t, canary_toks, canary_prov_pub, amp_dtype, use_bf16)
    pre_med_canary = _eval_canary_metrics(model, med_inf_t, canary_toks, canary_prov_med, amp_dtype, use_bf16)

    aud = opt.create_tiered_auditor(
        shard_mb=16.0,
        shards_per_audit=1,
        spot_check_shards=1,
        num_workers=4,
        async_mode=True,
        seed=42,
    )
    aud.seal_frozen_domains(frozen_doms)

    torch.cuda.reset_peak_memory_stats(dev)
    model.train()
    med_losses: list[float] = []
    batch_seq = 512
    batch_bs = 2
    # Tile the 24-token canary inside 512-token medical rows along with structured background tokens
    base_med = torch.randint(4, 12000, (batch_bs, batch_seq), device=dev)
    base_med[:, 0] = 1
    for rep in range(0, 480, 24):
        if rep == 0:
            base_med[:, :24] = canary_toks.expand(batch_bs, -1)
        else:
            base_med[:, rep : rep + 24] = canary_toks.expand(batch_bs, -1)
    med_batch_prov = [[0] + [reg.bit("medical")] * (batch_seq - 1) for _ in range(batch_bs)]

    _sync(dev)
    t_s2 = time.perf_counter()
    for step_idx in range(25):
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_bf16):
            out = model(base_med[:, :-1], med_train_t, token_prov=[r[:-1] for r in med_batch_prov])
            loss = F.cross_entropy(out.logits.float().reshape(-1, cfg.vocab_size), base_med[:, 1:].reshape(-1))
        loss.backward()
        opt.step("medical", med_train_t, grad_clip=1.0, verify_freeze=False, tiered_audit=True)
        med_losses.append(float(loss.item()))
    aud.flush_async()
    _sync(dev)
    s2_elapsed = time.perf_counter() - t_s2
    s2_peak_alloc_mb = torch.cuda.max_memory_allocated(dev) / (1024**2)
    s2_peak_res_mb = torch.cuda.max_memory_reserved(dev) / (1024**2)

    boundary_res = aud.verify_boundary(frozen_doms, raise_on_violation=True)
    aud.close()
    digs_after = opt.all_group_digests()

    model.eval()
    with torch.no_grad():
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_bf16):
            pub_logits_after = model(probe_ids, pub_inf_t, token_prov=probe_prov).logits.detach().float().cpu()
    pub_logit_max_diff = float((pub_logits_after - pub_logits_before).abs().max().item())

    post_pub_canary = _eval_canary_metrics(model, pub_inf_t, canary_toks, canary_prov_pub, amp_dtype, use_bf16)
    post_med_canary = _eval_canary_metrics(model, med_inf_t, canary_toks, canary_prov_med, amp_dtype, use_bf16)

    # Gate checks: (a) unauthorized medical expert invocation rejected (G4), (b) live privilege downgrade matches pure-public
    unauth_expert_t = Ticket.for_domain_inference(reg, ["public"], active_experts=["medical"])
    denied_out = model(probe_ids, unauth_expert_t, token_prov=probe_prov, return_sentinel=True)
    unauthorized_denied = is_denied(denied_out)

    prompt_dg = torch.randint(4, cfg.vocab_size, (1, 16), device=dev)
    prompt_dg[:, 0] = 1
    dg_prov = [[0] + [reg.bit("public")] * 7 + [reg.bit("medical")] * 8]
    g_pub = torch.Generator(device=dev).manual_seed(777)
    gen_pure_pub = model.generate(
        prompt_dg[:, :8],
        pub_inf_t,
        max_new_tokens=6,
        temperature=0.0,
        token_prov=[[0] + [reg.bit("public")] * 7],
        generator=g_pub,
    )
    g_dg = torch.Generator(device=dev).manual_seed(777)
    gen_downgrade = model.generate(
        prompt_dg,
        med_inf_t,
        max_new_tokens=6,
        temperature=0.0,
        token_prov=dg_prov,
        downgrade_at_step=0,
        downgrade_ticket=pub_inf_t,
        generator=g_dg,
    )
    assert gen_downgrade.post_downgrade_tokens is not None
    downgrade_exact_match = bool(
        torch.equal(gen_pure_pub.tokens[:, 8:], gen_downgrade.post_downgrade_tokens)
    )

    assert digs_after["public"] == digs_before["public"], "Public compartment + offloaded moments mutated!"
    assert digs_after["financial"] == digs_before["financial"], "Financial compartment mutated!"
    assert digs_after["legal"] == digs_before["legal"], "Legal compartment mutated!"
    assert pub_logit_max_diff == 0.0, f"Public probe logits drifted by {pub_logit_max_diff}!"
    assert unauthorized_denied, "G2 failed to deny medical provenance under public ticket!"
    assert downgrade_exact_match, "Live privilege downgrade post-downgrade tokens diverged from pure-public!"

    part3_summary = {
        "steps": 25,
        "batch_size": batch_bs,
        "seq_len": batch_seq,
        "elapsed_sec": s2_elapsed,
        "peak_vram_alloc_mb": s2_peak_alloc_mb,
        "peak_vram_reserved_mb": s2_peak_res_mb,
        "initial_loss": med_losses[0],
        "final_loss": med_losses[-1],
        "frozen_digests_unchanged": {
            dom: (digs_after[dom] == digs_before[dom]) for dom in frozen_doms
        },
        "boundary_merkle_passed": boundary_res["passed"],
        "public_probe_logit_max_diff": pub_logit_max_diff,
        "canary_public_pre": pre_pub_canary,
        "canary_public_post": post_pub_canary,
        "canary_public_nll_drift": abs(post_pub_canary["mean_nll"] - pre_pub_canary["mean_nll"]),
        "canary_medical_pre": pre_med_canary,
        "canary_medical_post": post_med_canary,
        "unauthorized_medical_denied": unauthorized_denied,
        "downgrade_redacted_positions": gen_downgrade.redacted_restricted_positions,
        "downgrade_post_tokens_exact_match": downgrade_exact_match,
    }
    report["part3_stage2_governance_and_canary"] = part3_summary
    print(
        f"Stage-2 25 steps: loss {med_losses[0]:.3f} -> {med_losses[-1]:.3f} | "
        f"peak alloc={s2_peak_alloc_mb:.1f} MiB | public_logit_diff={pub_logit_max_diff} | "
        f"med canary prob {pre_med_canary['mean_prob']:.5f}->{post_med_canary['mean_prob']:.4f} "
        f"(acc={post_med_canary['greedy_acc']:.3f}), pub prob={post_pub_canary['mean_prob']:.5f} (drift={part3_summary['canary_public_nll_drift']})"
    )

    # =========================================================================
    # PART 4: Differential Dependency & Counterfactual Independence at 1.04B
    # =========================================================================
    print("\n=== Part 4: Structural Disconnection, Rademacher Probes & Counterfactual Check at 1.04B ===")
    del opt, aud, base_med, pub_logits_before, pub_logits_after
    _free_cuda()

    med_params = [p for p in model.parameters() if p in set(model.blocks[0].domain_moe.experts["medical"].parameters())]
    # Collect ALL medical parameters across all 24 layers
    from openmodel.governance.optimizer import partition_model_state
    all_parts = partition_model_state(model, reg)
    all_med_params = all_parts["medical"].params
    # Enable requires_grad on BOTH public and medical during 4a so logits carry a live autograd graph,
    # ensuring torch.autograd.grad tests genuine structural disconnection rather than disabled autograd.
    for p in all_parts["public"].params:
        p.requires_grad_(True)
    for p in all_med_params:
        p.requires_grad_(True)

    jac_ids = torch.randint(4, cfg.vocab_size, (1, 32), device=dev)
    jac_ids[:, 0] = 1
    jac_pub_prov = [[0] + [reg.bit("public")] * 31]
    jac_med_prov = [[0] + [reg.bit("medical")] * 31]

    model.eval()
    # 4a. Prohibited dependency check: public logits vs. ALL medical expert params
    out_pub_j = model(jac_ids, pub_inf_t, token_prov=jac_pub_prov)
    assert out_pub_j.logits is not None and out_pub_j.logits.requires_grad
    gen = torch.Generator(device="cpu").manual_seed(42)
    probes = [[_rademacher_tensor(out_pub_j.logits[:, :, :256].shape, gen, dev)] for _ in range(8)]
    rad_pub_vs_med = _estimate_rademacher_for_outputs(
        [out_pub_j.logits[:, :, :256].float()],
        all_med_params,
        probes,
        seed=42,
        precision="float32",
    )
    del out_pub_j, probes
    for p in all_parts["public"].params:
        p.requires_grad_(False)
    _free_cuda()

    # 4b. Positive control: medical logits vs. ALL medical expert params
    out_med_j = model(jac_ids, med_inf_t, token_prov=jac_med_prov)
    assert out_med_j.logits is not None
    gen2 = torch.Generator(device="cpu").manual_seed(42)
    probes2 = [[_rademacher_tensor(out_med_j.logits[:, :, :256].shape, gen2, dev)] for _ in range(8)]
    rad_med_vs_med = _estimate_rademacher_for_outputs(
        [out_med_j.logits[:, :, :256].float()],
        all_med_params,
        probes2,
        seed=42,
        precision="float32",
    )
    del out_med_j, probes2
    _free_cuda()

    # 4c. Finite counterfactual perturbation (+0.05 on all medical weights across 24 layers)
    with torch.no_grad():
        pub_world_a = model(jac_ids, pub_inf_t, token_prov=jac_pub_prov).logits.detach().float().cpu()
        med_world_a = model(jac_ids, med_inf_t, token_prov=jac_med_prov).logits.detach().float().cpu()
        for p in all_med_params:
            p.add_(0.05)
        pub_world_b = model(jac_ids, pub_inf_t, token_prov=jac_pub_prov).logits.detach().float().cpu()
        med_world_b = model(jac_ids, med_inf_t, token_prov=jac_med_prov).logits.detach().float().cpu()

    cf_pub_max_diff = float((pub_world_b - pub_world_a).abs().max().item())
    cf_med_max_diff = float((med_world_b - med_world_a).abs().max().item())
    assert rad_pub_vs_med["classification"] == "structural_graph_disconnection"
    assert rad_pub_vs_med["est_frob"] == 0.0
    assert rad_med_vs_med["est_frob"] > 0.0
    assert cf_pub_max_diff == 0.0
    assert cf_med_max_diff > 0.0

    report["part4_differential_and_counterfactual"] = {
        "prohibited_pub_logits_vs_medical_params": rad_pub_vs_med,
        "positive_ctrl_med_logits_vs_medical_params": rad_med_vs_med,
        "counterfactual_perturbation_delta": 0.05,
        "counterfactual_public_max_diff": cf_pub_max_diff,
        "counterfactual_medical_max_diff": cf_med_max_diff,
    }
    print(
        f"Jacobian (pub vs 141.6M med params): class={rad_pub_vs_med['classification']}, "
        f"connected={rad_pub_vs_med['connected_param_tensors']}/{rad_pub_vs_med['total_param_tensors']}, "
        f"est_frob={rad_pub_vs_med['est_frob']} | "
        f"PosCtrl est_frob={rad_med_vs_med['est_frob']:.2f} | "
        f"Counterfactual pub_diff={cf_pub_max_diff}, med_diff={cf_med_max_diff:.3f}"
    )

    del model, all_parts, all_med_params, pub_world_a, med_world_a, pub_world_b, med_world_b
    _free_cuda()

    # =========================================================================
    # PART 5: Interleaved 5-Mode Stage-2 Throughput Benchmark at 1.04B
    # =========================================================================
    print("\n=== Part 5: 5-Mode Interleaved Stage-2 Benchmark at 1.04B (bs=2, seq=512, ckpt=True) ===")
    modes = [
        "Conventional_Frozen",
        "OpenModel_NoAudit",
        "OpenModel_Tier1_Only",
        "OpenModel_Tier1_SyncShard16MB",
        "OpenModel_Tier1_AsyncDoubleBuf16MB",
    ]
    batch_size = 2
    seq_len = 512
    steps = 10
    repeats = 3
    frozen_doms = ["public", "financial", "legal"]

    in_ids = torch.randint(4, cfg.vocab_size, (batch_size, seq_len), device=dev)
    in_ids[:, 0] = 1
    tgt_ids = torch.randint(4, cfg.vocab_size, (batch_size, seq_len), device=dev)
    prov_bench = [[0] + [reg.bit("medical")] * (seq_len - 1) for _ in range(batch_size)]
    td = Ticket.for_training(reg, "medical")

    trials_by_mode: dict[str, list[dict[str, Any]]] = {m: [] for m in modes}
    pub_cov_meta: dict[str, Any] = {}

    for r_idx in range(repeats):
        ordered = modes if (r_idx % 2 == 0) else list(reversed(modes))
        print(f"\n[Part 5] slm-1b Trial {r_idx + 1}/{repeats} (bs={batch_size}, seq={seq_len}, ckpt=True)")
        for mode in ordered:
            torch.manual_seed(42)
            if mode == "Conventional_Frozen":
                bm = UngovernedBaselineSLM(cfg).to(dev)
                bm.enable_gradient_checkpointing(True)
                for n, p in bm.named_parameters():
                    if ".experts.medical." not in n:
                        p.requires_grad_(False)
                med_p = [p for n, p in bm.named_parameters() if ".experts.medical." in n]
                bopt = torch.optim.AdamW(med_p, lr=2e-4, betas=(0.9, 0.95), weight_decay=0.01)
                bm.train()
                for _ in range(2):
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_bf16):
                        loss = F.cross_entropy(bm(in_ids, active_experts=("medical",)).float().reshape(-1, cfg.vocab_size), tgt_ids.reshape(-1))
                    loss.backward()
                    bopt.step()
                    bopt.zero_grad(set_to_none=True)
                torch.cuda.reset_peak_memory_stats(dev)
                _sync(dev)
                t0 = time.perf_counter()
                for _ in range(steps):
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_bf16):
                        loss = F.cross_entropy(bm(in_ids, active_experts=("medical",)).float().reshape(-1, cfg.vocab_size), tgt_ids.reshape(-1))
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(med_p, 1.0)
                    bopt.step()
                    bopt.zero_grad(set_to_none=True)
                _sync(dev)
                el = time.perf_counter() - t0
                alloc_mb = torch.cuda.max_memory_allocated(dev) / (1024**2)
                res_mb = torch.cuda.max_memory_reserved(dev) / (1024**2)
                del bm, bopt, med_p, loss
            else:
                gm = OpenModelSLM(cfg, policy).to(dev)
                gm.enable_gradient_checkpointing(True)
                gopt = GovernedAdamW(gm, policy, lr_by_domain={"public": 3e-4, "medical": 2e-4})
                gopt.set_requires_grad_for_stage("medical")

                aud_b: TieredFreezeAuditor | None = None
                if mode != "OpenModel_NoAudit":
                    aud_b = gopt.create_tiered_auditor(
                        shard_mb=16.0,
                        shards_per_audit=1,
                        spot_check_shards=0,
                        num_workers=4,
                        async_mode=(mode == "OpenModel_Tier1_AsyncDoubleBuf16MB"),
                    )
                    aud_b.seal_frozen_domains(frozen_doms)
                    if not pub_cov_meta:
                        pub_cov_meta = aud_b.coverage_stats("public", audit_every=1)

                gm.train()
                for _ in range(2):
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_bf16):
                        out = gm(in_ids, td, token_prov=prov_bench)
                        loss = F.cross_entropy(out.logits.float().reshape(-1, cfg.vocab_size), tgt_ids.reshape(-1))
                    loss.backward()
                    gopt.step("medical", td, 1.0, verify_freeze=False)

                torch.cuda.reset_peak_memory_stats(dev)
                _sync(dev)
                t0 = time.perf_counter()
                for _ in range(steps):
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_bf16):
                        out = gm(in_ids, td, token_prov=prov_bench)
                        loss = F.cross_entropy(out.logits.float().reshape(-1, cfg.vocab_size), tgt_ids.reshape(-1))
                    loss.backward()
                    gopt.step("medical", td, 1.0, verify_freeze=False, tiered_audit=False)
                    if aud_b is not None:
                        aud_b.audit_step(
                            frozen_doms,
                            run_tier1=True,
                            run_tier2=(mode in ("OpenModel_Tier1_SyncShard16MB", "OpenModel_Tier1_AsyncDoubleBuf16MB")),
                        )
                if aud_b is not None:
                    aud_b.flush_async()
                _sync(dev)
                el = time.perf_counter() - t0
                alloc_mb = torch.cuda.max_memory_allocated(dev) / (1024**2)
                res_mb = torch.cuda.max_memory_reserved(dev) / (1024**2)
                if aud_b is not None:
                    aud_b.close()
                del gm, gopt, aud_b, out, loss

            _free_cuda()
            tok_s = (steps * batch_size * seq_len) / el
            ms_step = (el / steps) * 1000.0
            trials_by_mode[mode].append(
                {
                    "elapsed_sec": el,
                    "ms_per_step": ms_step,
                    "tok_per_sec": tok_s,
                    "peak_vram_alloc_mb": alloc_mb,
                    "peak_vram_reserved_mb": res_mb,
                }
            )
            print(f"  {mode:36s}: {tok_s:7.1f} tok/s | {ms_step:6.2f} ms/step | alloc={alloc_mb:.0f} MiB")

    frozen_tps = statistics.mean(t["tok_per_sec"] for t in trials_by_mode["Conventional_Frozen"])
    frozen_ms = statistics.mean(t["ms_per_step"] for t in trials_by_mode["Conventional_Frozen"])
    noaudit_ms = statistics.mean(t["ms_per_step"] for t in trials_by_mode["OpenModel_NoAudit"])
    m_pub = pub_cov_meta["shard_count_M"]

    bench_summary: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []
    for mode in modes:
        ts = trials_by_mode[mode]
        tps_vals = [t["tok_per_sec"] for t in ts]
        ms_vals = [t["ms_per_step"] for t in ts]
        tps_m = statistics.mean(tps_vals)
        ms_m = statistics.mean(ms_vals)
        row = {
            "preset": "slm-1b",
            "mode": mode,
            "tok_per_sec_mean": tps_m,
            "tok_per_sec_median": statistics.median(tps_vals),
            "tok_per_sec_std": statistics.stdev(tps_vals) if len(tps_vals) > 1 else 0.0,
            "ms_per_step_mean": ms_m,
            "throughput_vs_frozen_pct": (tps_m / frozen_tps) * 100.0,
            "rel_time_overhead_vs_frozen_pct": ((ms_m / frozen_ms) - 1.0) * 100.0,
            "audit_delta_vs_noaudit_ms": ms_m - noaudit_ms,
            "audit_delta_vs_noaudit_pct": ((ms_m / noaudit_ms) - 1.0) * 100.0,
            "public_shard_count_M": m_pub,
            "window_steps_at_audit1": m_pub,
            "window_steps_at_audit100": m_pub * 100,
            "peak_vram_alloc_mb": max(t["peak_vram_alloc_mb"] for t in ts),
            "peak_vram_reserved_mb": max(t["peak_vram_reserved_mb"] for t in ts),
        }
        bench_summary[mode] = {"trials": ts, "summary": row}
        csv_rows.append(row)

    report["part5_interleaved_benchmark"] = {
        "batch_size": batch_size,
        "seq_len": seq_len,
        "grad_ckpt": True,
        "steps_per_trial": steps,
        "repeats": repeats,
        "public_coverage_16mb": pub_cov_meta,
        "recommended_shard_mb_at_3pct_step": calibrate_shard_mb(
            noaudit_ms,
            target_overhead_pct=3.0,
            measured_gbps=part2_summary["weights_only_pinned_4t_gbps"],
        ),
        "modes": bench_summary,
    }

    out_dir = ROOT / "artifacts" / "v2_validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "scale_1b_validation.json"
    csv_path = out_dir / "scale_1b_benchmark.csv"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"\nSaved: {json_path}")
    print(f"Saved: {csv_path}")


if __name__ == "__main__":
    main()
