"""Benchmark OM-R005 Tiered Auditor vs. Conventional Frozen across 35M, 100M, 250M, and 500M."""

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
from openmodel.governance.optimizer import GovernedAdamW
from openmodel.governance.policy import default_openmodel_policy
from openmodel.model.baseline import UngovernedBaselineSLM, copy_governed_weights_to_baseline
from openmodel.model.slm import OpenModelSLM


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _warmup_public_moments(model: OpenModelSLM, opt: GovernedAdamW, reg: DomainRegistry, dev: torch.device) -> None:
    """Populate public AdamW moments so audits include full parameters + exp_avg + exp_avg_sq."""
    tp = Ticket.for_training(reg, "public")
    ids = torch.randint(4, model.config.vocab_size, (1, 32), device=dev)
    ids[:, 0] = 1
    tgts = torch.randint(4, model.config.vocab_size, (1, 32), device=dev)
    prov = [[0] + [reg.bit("public")] * 31]
    model.train()
    with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        out = model(ids, tp, token_prov=prov)
        loss = F.cross_entropy(out.logits.float().reshape(-1, model.config.vocab_size), tgts.reshape(-1))
    loss.backward()
    opt.step("public", tp, 1.0, verify_freeze=False)


def benchmark_part_a_hashing_speedups(dev: torch.device) -> dict[str, Any]:
    """Cheaper Wins #1 & #2: Pageable 1-thread vs Pinned 1-thread vs Pinned 4-threads + Non-crypto GPU."""
    out: dict[str, Any] = {}
    for preset in ("slm-35m", "slm-100m", "slm-250m", "slm-500m"):
        cfg = MODEL_PRESETS[preset]
        reg = DomainRegistry(cfg.domains)
        policy = default_openmodel_policy(reg)
        torch.manual_seed(42)
        m = OpenModelSLM(cfg, policy).to(dev)
        m.enable_gradient_checkpointing(preset != "slm-35m")
        opt = GovernedAdamW(m, policy, lr_by_domain={"public": 3e-4, "medical": 2e-4})
        _warmup_public_moments(m, opt, reg, dev)

        pub_part = opt.partitions["public"]
        pub_opt = opt.optimizers["public"]

        # 1. Legacy pageable single-thread
        _sync(dev)
        t0 = time.perf_counter()
        _ = opt.group_state_digest("public")
        legacy_ms = (time.perf_counter() - t0) * 1000.0

        # 2. Pinned single-thread (warmup + 3 runs median)
        h1 = PinnedParallelHasher(shard_bytes=16 * 1024 * 1024, num_workers=1, use_pinned=(dev.type == "cuda"))
        _ = h1.hash_compartment_full("public", pub_part, pub_opt)
        t1_runs = [h1.hash_compartment_full("public", pub_part, pub_opt) for _ in range(3)]
        p1_ms = statistics.median(r["total_ms"] for r in t1_runs)
        total_bytes = t1_runs[0]["total_bytes"]
        shard_count = t1_runs[0]["shard_count"]
        h1.close()

        # 3. Pinned 4-threads parallel SHA-256 (warmup + 3 runs median)
        h4 = PinnedParallelHasher(shard_bytes=16 * 1024 * 1024, num_workers=4, use_pinned=(dev.type == "cuda"))
        _ = h4.hash_compartment_full("public", pub_part, pub_opt)
        t4_runs = [h4.hash_compartment_full("public", pub_part, pub_opt) for _ in range(3)]
        p4_ms = statistics.median(r["total_ms"] for r in t4_runs)
        p4_d2h_ms = statistics.median(r["d2h_ms"] for r in t4_runs)
        h4.close()

        # 4. Optional GPU non-cryptographic fingerprint (5 runs median)
        _ = gpu_noncrypto_fingerprint(pub_part)
        fp_times = []
        for _ in range(5):
            _sync(dev)
            tf0 = time.perf_counter()
            fp = gpu_noncrypto_fingerprint(pub_part)
            _sync(dev)
            fp_times.append((time.perf_counter() - tf0) * 1000.0)
        fp_ms = statistics.median(fp_times)

        total_gb = total_bytes / (1024**3)
        out[preset] = {
            "total_bytes": total_bytes,
            "total_mb": total_bytes / (1024**2),
            "shard_count_M_16mb": shard_count,
            "legacy_pageable_1t_ms": legacy_ms,
            "legacy_gbps": total_gb / (legacy_ms / 1000.0),
            "pinned_1t_ms": p1_ms,
            "pinned_1t_gbps": total_gb / (p1_ms / 1000.0),
            "pinned_4t_ms": p4_ms,
            "pinned_4t_d2h_ms": p4_d2h_ms,
            "pinned_4t_gbps": total_gb / (p4_ms / 1000.0),
            "speedup_vs_legacy": legacy_ms / p4_ms,
            "gpu_noncrypto_fingerprint_ms": fp_ms,
            "gpu_fingerprint_non_cryptographic": fp["non_cryptographic"],
        }
        print(
            f"[Part A] {preset} ({total_bytes / (1024**2):.1f} MB, M={shard_count}): "
            f"legacy={legacy_ms:.1f}ms -> pinned1t={p1_ms:.1f}ms -> pinned4t={p4_ms:.1f}ms "
            f"({out[preset]['speedup_vs_legacy']:.2f}x, {out[preset]['pinned_4t_gbps']:.2f} GB/s) | "
            f"noncrypto_gpu={fp_ms:.2f}ms"
        )
        del m, opt
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    return out


def benchmark_part_b_training_vs_frozen(dev: torch.device) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Interleaved training comparison vs. Conventional Frozen across all 4 scales."""
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32
    specs = [
        ("slm-35m", 8, False, 30, 5),
        ("slm-100m", 4, True, 20, 5),
        ("slm-250m", 2, True, 15, 3),
        ("slm-500m", 2, True, 12, 3),
    ]
    modes = [
        "Conventional_Frozen",
        "OpenModel_NoAudit",
        "OpenModel_Tier1_Only",
        "OpenModel_Tier1_SyncShard16MB",
        "OpenModel_Tier1_AsyncDoubleBuf16MB",
    ]
    seq_len = 512
    results: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []

    for preset, batch_size, ckpt, steps, repeats in specs:
        cfg = MODEL_PRESETS[preset]
        reg = DomainRegistry(cfg.domains)
        policy = default_openmodel_policy(reg)
        torch.manual_seed(42)
        init_ref = OpenModelSLM(cfg, policy)
        init_state = {k: v.clone() for k, v in init_ref.state_dict().items()}

        in_ids = torch.randint(4, cfg.vocab_size, (batch_size, seq_len), device=dev)
        in_ids[:, 0] = 1
        tgt_ids = torch.randint(4, cfg.vocab_size, (batch_size, seq_len), device=dev)
        prov = [[0] + [reg.bit("medical")] * (seq_len - 1) for _ in range(batch_size)]
        td = Ticket.for_training(reg, "medical")
        frozen_doms = ["public", "financial", "legal"]

        trials_by_mode: dict[str, list[dict[str, Any]]] = {m: [] for m in modes}
        shard_cov_meta: dict[str, Any] = {}

        for r_idx in range(repeats):
            ordered = modes if (r_idx % 2 == 0) else list(reversed(modes))
            print(f"\n[Part B] {preset} Trial {r_idx + 1}/{repeats} (bs={batch_size}, ckpt={ckpt})")
            for mode in ordered:
                if mode == "Conventional_Frozen":
                    bm = UngovernedBaselineSLM(cfg)
                    copy_governed_weights_to_baseline(init_ref, bm)
                    bm = bm.to(dev)
                    bm.enable_gradient_checkpointing(ckpt)
                    for n, p in bm.named_parameters():
                        if ".experts." not in n:
                            p.requires_grad_(False)
                    med_p = [p for n, p in bm.named_parameters() if ".experts.medical." in n]
                    bopt = torch.optim.AdamW(med_p, lr=2e-4, betas=(0.9, 0.95), weight_decay=0.01)
                    bm.train()
                    for _ in range(2):
                        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
                            loss = F.cross_entropy(bm(in_ids, active_experts=("medical",)).float().reshape(-1, cfg.vocab_size), tgt_ids.reshape(-1))
                        loss.backward()
                        bopt.step()
                        bopt.zero_grad(set_to_none=True)
                    torch.cuda.reset_peak_memory_stats(dev)
                    _sync(dev)
                    t0 = time.perf_counter()
                    for _ in range(steps):
                        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
                            loss = F.cross_entropy(bm(in_ids, active_experts=("medical",)).float().reshape(-1, cfg.vocab_size), tgt_ids.reshape(-1))
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(med_p, 1.0)
                        bopt.step()
                        bopt.zero_grad(set_to_none=True)
                    _sync(dev)
                    el = time.perf_counter() - t0
                    alloc_mb = torch.cuda.max_memory_allocated(dev) / (1024**2)
                    res_mb = torch.cuda.max_memory_reserved(dev) / (1024**2)
                    del bm, bopt
                else:
                    gm = OpenModelSLM(cfg, policy)
                    gm.load_state_dict(init_state)
                    gm = gm.to(dev)
                    gm.enable_gradient_checkpointing(ckpt)
                    gopt = GovernedAdamW(gm, policy, lr_by_domain={"public": 3e-4, "medical": 2e-4})
                    gopt.set_requires_grad_for_stage("medical")

                    aud: TieredFreezeAuditor | None = None
                    if mode != "OpenModel_NoAudit":
                        aud = gopt.create_tiered_auditor(
                            shard_mb=16.0,
                            shards_per_audit=1,
                            spot_check_shards=0,
                            num_workers=4,
                            async_mode=(mode == "OpenModel_Tier1_AsyncDoubleBuf16MB"),
                        )
                        aud.seal_frozen_domains(frozen_doms)
                        if not shard_cov_meta:
                            shard_cov_meta = aud.coverage_stats("public", audit_every=1)

                    gm.train()
                    for _ in range(2):
                        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
                            out = gm(in_ids, td, token_prov=prov)
                            loss = F.cross_entropy(out.logits.float().reshape(-1, cfg.vocab_size), tgt_ids.reshape(-1))
                        loss.backward()
                        gopt.step("medical", td, 1.0, verify_freeze=False)

                    torch.cuda.reset_peak_memory_stats(dev)
                    _sync(dev)
                    t0 = time.perf_counter()
                    for _ in range(steps):
                        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
                            out = gm(in_ids, td, token_prov=prov)
                            loss = F.cross_entropy(out.logits.float().reshape(-1, cfg.vocab_size), tgt_ids.reshape(-1))
                        loss.backward()
                        gopt.step("medical", td, 1.0, verify_freeze=False, tiered_audit=False)
                        if aud is not None:
                            aud.audit_step(
                                frozen_doms,
                                run_tier1=True,
                                run_tier2=(mode in ("OpenModel_Tier1_SyncShard16MB", "OpenModel_Tier1_AsyncDoubleBuf16MB")),
                            )
                    if aud is not None:
                        aud.flush_async()
                    _sync(dev)
                    el = time.perf_counter() - t0
                    alloc_mb = torch.cuda.max_memory_allocated(dev) / (1024**2)
                    res_mb = torch.cuda.max_memory_reserved(dev) / (1024**2)
                    if aud is not None:
                        aud.close()
                    del gm, gopt

                gc.collect()
                if dev.type == "cuda":
                    torch.cuda.empty_cache()

                toks = steps * batch_size * seq_len
                trials_by_mode[mode].append(
                    {
                        "elapsed_sec": el,
                        "ms_per_step": (el / steps) * 1000.0,
                        "tok_per_sec": toks / el,
                        "peak_vram_alloc_mb": alloc_mb,
                        "peak_vram_reserved_mb": res_mb,
                    }
                )
                print(f"  {mode}: {toks / el:.1f} tok/s ({(el / steps) * 1000.0:.2f} ms/step)")

        ref_tps = statistics.mean(t["tok_per_sec"] for t in trials_by_mode["Conventional_Frozen"])
        ref_ms = statistics.mean(t["ms_per_step"] for t in trials_by_mode["Conventional_Frozen"])
        noaudit_ms = statistics.mean(t["ms_per_step"] for t in trials_by_mode["OpenModel_NoAudit"])

        mode_summary: dict[str, Any] = {}
        for mode in modes:
            ts = trials_by_mode[mode]
            tps_v = [x["tok_per_sec"] for x in ts]
            ms_v = [x["ms_per_step"] for x in ts]
            mean_tps = statistics.mean(tps_v)
            mean_ms = statistics.mean(ms_v)
            rec = {
                "trials": ts,
                "tok_per_sec_mean": mean_tps,
                "tok_per_sec_median": statistics.median(tps_v),
                "tok_per_sec_std": statistics.stdev(tps_v),
                "ms_per_step_mean": mean_ms,
                "throughput_vs_frozen_pct": (mean_tps / ref_tps) * 100.0,
                "rel_time_overhead_vs_frozen_pct": ((mean_ms / ref_ms) - 1.0) * 100.0,
                "audit_delta_vs_noaudit_ms": mean_ms - noaudit_ms,
                "audit_delta_vs_noaudit_pct": ((mean_ms / noaudit_ms) - 1.0) * 100.0,
                "peak_vram_alloc_mb": max(x["peak_vram_alloc_mb"] for x in ts),
                "peak_vram_reserved_mb": max(x["peak_vram_reserved_mb"] for x in ts),
            }
            mode_summary[mode] = rec
            csv_rows.append(
                {
                    "preset": preset,
                    "mode": mode,
                    "tok_per_sec_mean": mean_tps,
                    "tok_per_sec_median": rec["tok_per_sec_median"],
                    "tok_per_sec_std": rec["tok_per_sec_std"],
                    "ms_per_step_mean": mean_ms,
                    "throughput_vs_frozen_pct": rec["throughput_vs_frozen_pct"],
                    "rel_time_overhead_vs_frozen_pct": rec["rel_time_overhead_vs_frozen_pct"],
                    "audit_delta_vs_noaudit_ms": rec["audit_delta_vs_noaudit_ms"],
                    "audit_delta_vs_noaudit_pct": rec["audit_delta_vs_noaudit_pct"],
                    "public_shard_count_M": shard_cov_meta.get("shard_count_M", ""),
                    "window_steps_at_audit1": shard_cov_meta.get("full_coverage_window_steps", ""),
                    "window_steps_at_audit100": (shard_cov_meta.get("full_coverage_window_audits", 0) * 100) if shard_cov_meta else "",
                    "peak_vram_alloc_mb": rec["peak_vram_alloc_mb"],
                    "peak_vram_reserved_mb": rec["peak_vram_reserved_mb"],
                }
            )

        results[preset] = {
            "batch_size": batch_size,
            "seq_len": seq_len,
            "grad_ckpt": ckpt,
            "steps_per_trial": steps,
            "repeats": repeats,
            "public_coverage_16mb": shard_cov_meta,
            "recommended_shard_mb_at_3pct_step": calibrate_shard_mb(ref_ms, target_overhead_pct=3.0, measured_gbps=6.0),
            "modes": mode_summary,
        }
    return results, csv_rows


def benchmark_part_c_tamper_latency(dev: torch.device) -> dict[str, Any]:
    """Measure exact empirical detection latency across the 4 tamper scenarios on slm-100m."""
    cfg = MODEL_PRESETS["slm-100m"]
    reg = DomainRegistry(cfg.domains)
    policy = default_openmodel_policy(reg)
    torch.manual_seed(42)
    m = OpenModelSLM(cfg, policy).to(dev)
    opt = GovernedAdamW(m, policy, lr_by_domain={"public": 3e-4, "medical": 2e-4})
    _warmup_public_moments(m, opt, reg, dev)

    aud = opt.create_tiered_auditor(shard_mb=16.0, shards_per_audit=1, spot_check_shards=0, num_workers=4)
    try:
        # 1. in_place_no_grad
        aud.seal_frozen_domains(["public"])
        with torch.no_grad():
            opt.partitions["public"].params[0].add_(1e-4)
        r_inp = aud.audit_step(["public"], run_tier1=True, run_tier2=True, raise_on_violation=False)

        # Undo via reload-free small delta & re-seal for scenario 2: raw .data tamper on 1 of M shards
        aud.seal_frozen_domains(["public"])
        cov = aud.coverage_stats("public", audit_every=1)
        m_shards = cov["shard_count_M"]
        # Pick parameter inside last shard
        opt.partitions["public"].params[-1].data.add_(1e-3)
        t1_miss = aud.audit_step(["public"], run_tier1=True, run_tier2=False, raise_on_violation=False)["tier1_passed"]
        rr_steps_to_catch = None
        for step_idx in range(1, m_shards + 2):
            rk = aud.audit_step(["public"], run_tier1=False, run_tier2=True, raise_on_violation=False)
            if not rk["tier2_passed"]:
                rr_steps_to_catch = step_idx
                break

        # 3. mutate-then-restore
        aud.seal_frozen_domains(["public"])
        p_mut = opt.partitions["public"].params[2]
        orig = p_mut.detach().clone()
        with torch.no_grad():
            p_mut.add_(0.5)
            p_mut.copy_(orig)
        t2_miss_restore = aud.audit_step(["public"], run_tier1=False, run_tier2=True, raise_on_violation=False)["tier2_passed"]
        t1_catch_restore = not aud.audit_step(["public"], run_tier1=True, run_tier2=False, raise_on_violation=False)["tier1_passed"]

        # 4. Monte Carlo verification of spot-check detection for 1 corrupted shard out of M after M draws
        rng = random.Random(2026)
        trials = 1000
        hits_at_m = 0
        steps_list = []
        for _ in range(trials):
            tampered_shard = rng.randrange(m_shards)
            for t in range(1, m_shards + 1):
                if rng.randrange(m_shards) == tampered_shard:
                    hits_at_m += 1
                    steps_list.append(t)
                    break
        empirical_prob_at_m = hits_at_m / trials
        analytical_prob_at_m = TieredFreezeAuditor.spot_check_detection_probability(1.0 / m_shards, num_spot_audits=m_shards)
    finally:
        aud.close()

    del m, opt
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "preset": "slm-100m",
        "shard_count_M": m_shards,
        "in_place_no_grad_caught_step_1": (not r_inp["passed"]) and (not r_inp["tier1_passed"]),
        "raw_dot_data_tier1_missed": t1_miss,
        "raw_dot_data_round_robin_detect_audits": rr_steps_to_catch,
        "mutate_then_restore_tier2_missed": t2_miss_restore,
        "mutate_then_restore_tier1_caught_step_1": t1_catch_restore,
        "spot_check_1_of_M_at_M_draws_empirical": empirical_prob_at_m,
        "spot_check_1_of_M_at_M_draws_analytical": analytical_prob_at_m,
        "spot_check_mean_audits_when_caught_within_M": statistics.mean(steps_list) if steps_list else None,
    }


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = ROOT / "artifacts/v2_validation"
    out_dir.mkdir(parents=True, exist_ok=True)

    part_a = benchmark_part_a_hashing_speedups(dev)
    part_b, csv_rows = benchmark_part_b_training_vs_frozen(dev)
    part_c = benchmark_part_c_tamper_latency(dev)

    payload = {
        "device": str(dev),
        "precision": "bfloat16" if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else "float32",
        "part_a_hashing_speedups": part_a,
        "part_b_interleaved_training_vs_frozen": part_b,
        "part_c_tamper_detection_slm100m": part_c,
    }
    (out_dir / "tiered_hashing_benchmark.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with (out_dir / "tiered_hashing_benchmark.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    print(f"\nSaved {out_dir / 'tiered_hashing_benchmark.json'}")


if __name__ == "__main__":
    main()
