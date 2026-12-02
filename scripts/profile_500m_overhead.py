"""Phase 2.2: Granular GPU Overhead Component Decomposition directly on slm-500m (514M)."""

from __future__ import annotations

import csv
import gc
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openmodel.config import MODEL_PRESETS
from openmodel.evidence.ledger import append_to_local_ledger, assert_sanitized_evidence
from openmodel.governance.authority import DomainRegistry, OP_MASK_REGISTRY, Ticket
from openmodel.governance.optimizer import GovernedAdamW
from openmodel.governance.policy import default_openmodel_policy
from openmodel.model.baseline import UngovernedBaselineSLM
from openmodel.model.slm import OpenModelSLM


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32

    cfg = MODEL_PRESETS["slm-500m"]
    reg = DomainRegistry(cfg.domains)
    policy = default_openmodel_policy(reg)
    batch_size, seq_len, steps = 2, 512, 20

    in_ids = torch.randint(4, cfg.vocab_size, (batch_size, seq_len), device=dev)
    in_ids[:, 0] = 1
    tgt_ids = torch.randint(4, cfg.vocab_size, (batch_size, seq_len), device=dev)
    med_prov = [[0] + [reg.bit("medical")] * (seq_len - 1) for _ in range(batch_size)]
    med_prov_dev = torch.tensor(med_prov, dtype=torch.long, device=dev)

    # --- 1. Fine-grained component micro-timings on slm-500m ---
    print("=== [1/3] Profiling fine-grained slm-500m component latencies ===")
    torch.manual_seed(42)
    gm = OpenModelSLM(cfg, policy).to(dev)
    gm.enable_gradient_checkpointing(True)
    gopt = GovernedAdamW(gm, policy, lr_by_domain={"public": 3e-4, "medical": 2e-4})
    td = Ticket.for_training(reg, "medical")
    t_inf = Ticket.for_domain_inference(reg, ["public", "medical"], active_experts=["medical"])

    # Boolean authorization check cost (per forward has ~215 GovernedModule checks in 20 blocks)
    req_m = OP_MASK_REGISTRY["expert_ffn"]
    dom_m = reg.bit("medical")
    n_checks_per_fwd = sum(1 for _ in gm.modules() if hasattr(_, "req_mask"))
    t_b0 = time.perf_counter()
    for _ in range(1000):
        for _ in range(n_checks_per_fwd):
            _ = td.is_authorized(req_m, dom_m)
    auth_ms_per_step = ((time.perf_counter() - t_b0) / 1000.0) * 1000.0

    # Pure provenance propagation op cost across 20 attention layers
    attn_mask_dummy = torch.ones((batch_size, 1, seq_len, seq_len), dtype=torch.bool, device=dev)
    kv_prov_dummy = torch.ones((batch_size, seq_len), dtype=torch.long, device=dev)
    _sync(dev)
    ev_p0, ev_p1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ev_p0.record()
    for _ in range(cfg.n_layers):
        cur_p = kv_prov_dummy
        for d_idx in range(len(reg)):
            b = 1 << d_idx
            has_b = ((kv_prov_dummy & b) != 0).unsqueeze(1)
            exp = (attn_mask_dummy[:, 0] & has_b).any(dim=-1)
            cur_p = torch.where(exp, cur_p | b, cur_p)
    ev_p1.record()
    _sync(dev)
    prov_prop_ms_per_step = float(ev_p0.elapsed_time(ev_p1))

    # Forward, Backward+Ckpt, Optimizer step isolated with CUDA events (averaged over 5 warmup+5 timed)
    fwd_times, bwd_times, opt_times = [], [], []
    gm.train()
    for i in range(8):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e2 = torch.cuda.Event(enable_timing=True)
        e3 = torch.cuda.Event(enable_timing=True)
        _sync(dev)
        e0.record()
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
            out = gm(in_ids, td, token_prov=med_prov)
            loss = F.cross_entropy(out.logits.float().reshape(-1, cfg.vocab_size), tgt_ids.reshape(-1))
        e1.record()
        loss.backward()
        e2.record()
        gopt.step("medical", td, grad_clip=1.0, verify_freeze=False)
        e3.record()
        _sync(dev)
        if i >= 3:
            fwd_times.append(float(e0.elapsed_time(e1)))
            bwd_times.append(float(e1.elapsed_time(e2)))
            opt_times.append(float(e2.elapsed_time(e3)))

    # Isolated GovernedCausalAttention forward on slm-500m layer 0 (under autocast)
    x_attn = torch.randn((batch_size, seq_len, cfg.d_model), device=dev, dtype=amp_dtype)
    attn_times = []
    with torch.no_grad(), torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
        for i in range(10):
            ae0, ae1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ae0.record()
            _ = gm.blocks[0].attn(x_attn, t_inf, token_prov=med_prov_dev)
            ae1.record()
            _sync(dev)
            if i >= 3:
                attn_times.append(float(ae0.elapsed_time(ae1)))

    # Split GPU->CPU copy latency vs pure CPU SHA-256 hashing on public params
    pub_params = gopt.partitions["public"].params
    t_tr0 = time.perf_counter()
    cpu_buffers = [p.detach().to("cpu").contiguous().view(torch.uint8).numpy().tobytes() for p in pub_params]
    _sync(dev)
    gpu_to_cpu_ms = (time.perf_counter() - t_tr0) * 1000.0

    t_h0 = time.perf_counter()
    h = hashlib.sha256()
    for buf in cpu_buffers:
        h.update(buf)
    _ = h.hexdigest()
    sha256_cpu_only_ms = (time.perf_counter() - t_h0) * 1000.0
    del cpu_buffers

    # Evidence JSON serialization + durable fsync persistence latency
    sample_bundle = {
        "run_id": "profile-500m",
        "preset": "slm-500m",
        "public_digest": h.hexdigest(),
        "stages": [{"domain": "medical", "steps": 20, "loss": 5.42}],
        "weight_hashes": {f"weights_{d}.safetensors": h.hexdigest() for d in reg.domains},
    }
    t_ser0 = time.perf_counter()
    assert_sanitized_evidence(sample_bundle)
    ser_txt = json.dumps(sample_bundle, sort_keys=True)
    evidence_serialize_ms = (time.perf_counter() - t_ser0) * 1000.0

    with tempfile.TemporaryDirectory() as tmpd:
        ledger_p = Path(tmpd) / "ledger.jsonl"
        t_io0 = time.perf_counter()
        committed = append_to_local_ledger(sample_bundle, ledger_path=ledger_p)
        import os
        with ledger_p.open("rb+") as fd:
            os.fsync(fd.fileno())
        evidence_persist_fsync_ms = (time.perf_counter() - t_io0) * 1000.0

    # Batch inference latency (bs=2, seq=512) & autoregressive generation latency (32 tokens)
    gm.eval()
    _sync(dev)
    t_bi0 = time.perf_counter()
    with torch.no_grad(), torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
        _ = gm(in_ids, t_inf, token_prov=med_prov)
    _sync(dev)
    batch_inf_ms = (time.perf_counter() - t_bi0) * 1000.0

    prompt = in_ids[:1, :16]
    _sync(dev)
    t_gen0 = time.perf_counter()
    _ = gm.generate(
        prompt,
        t_inf,
        max_new_tokens=32,
        temperature=0.0,
        token_prov=[[0] + [reg.bit("medical")] * 15],
    )
    _sync(dev)
    gen_32_ms = (time.perf_counter() - t_gen0) * 1000.0

    del gm, gopt, x_attn
    gc.collect()
    torch.cuda.empty_cache()

    # --- 2. End-to-End Phase-2 training sweep on slm-500m across audit intervals ---
    print("=== [2/3] Profiling slm-500m Phase-2 audit intervals (baseline vs no_audit, 100, 25, 1) ===")
    profiles: dict[str, Any] = {}

    # Baseline (UngovernedBaselineSLM)
    torch.manual_seed(42)
    bm = UngovernedBaselineSLM(cfg).to(dev)
    bm.enable_gradient_checkpointing(True)
    bopt = torch.optim.AdamW(bm.parameters(), lr=2e-4, betas=(0.9, 0.95), weight_decay=0.01)
    bm.train()
    for _ in range(2):
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
            bl = F.cross_entropy(bm(in_ids, active_experts=("medical",)).float().reshape(-1, cfg.vocab_size), tgt_ids.reshape(-1))
        bl.backward()
        bopt.step()
        bopt.zero_grad(set_to_none=True)

    torch.cuda.reset_peak_memory_stats(dev)
    _sync(dev)
    tb0 = time.perf_counter()
    for _ in range(steps):
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
            bl = F.cross_entropy(bm(in_ids, active_experts=("medical",)).float().reshape(-1, cfg.vocab_size), tgt_ids.reshape(-1))
        bl.backward()
        torch.nn.utils.clip_grad_norm_(bm.parameters(), 1.0)
        bopt.step()
        bopt.zero_grad(set_to_none=True)
    _sync(dev)
    base_sec = time.perf_counter() - tb0
    base_tok_s = (steps * batch_size * seq_len) / base_sec
    profiles["A_ungoverned_baseline"] = {
        "audit_every": None,
        "steps_timed": steps,
        "elapsed_sec": base_sec,
        "ms_per_step": (base_sec / steps) * 1000.0,
        "tok_per_sec": base_tok_s,
        "relative_time_overhead_pct": 0.0,
        "peak_vram_alloc_mb": torch.cuda.max_memory_allocated(dev) / (1024 * 1024),
        "peak_vram_reserved_mb": torch.cuda.max_memory_reserved(dev) / (1024 * 1024),
    }
    print(f"  A_ungoverned_baseline: {base_tok_s:.1f} tok/s ({profiles['A_ungoverned_baseline']['ms_per_step']:.1f} ms/step)")
    del bm, bopt
    gc.collect()
    torch.cuda.empty_cache()

    for label, audit_every in [
        ("B_openmodel_diagnostic_no_periodic_audit", None),
        ("C_openmodel_audit_100", 100),
        ("D_openmodel_audit_25", 25),
        ("E_openmodel_audit_1", 1),
    ]:
        n_steps = 100 if audit_every == 100 else (25 if audit_every == 25 else (5 if audit_every == 1 else steps))
        torch.manual_seed(42)
        m = OpenModelSLM(cfg, policy).to(dev)
        m.enable_gradient_checkpointing(True)
        opt = GovernedAdamW(m, policy, lr_by_domain={"public": 3e-4, "medical": 2e-4})
        m.train()
        for _ in range(2):
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
                ol = F.cross_entropy(m(in_ids, td, token_prov=med_prov).logits.float().reshape(-1, cfg.vocab_size), tgt_ids.reshape(-1))
            ol.backward()
            opt.step("medical", td, 1.0, verify_freeze=False)

        torch.cuda.reset_peak_memory_stats(dev)
        _sync(dev)
        ts0 = time.perf_counter()
        for st in range(1, n_steps + 1):
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
                ol = F.cross_entropy(m(in_ids, td, token_prov=med_prov).logits.float().reshape(-1, cfg.vocab_size), tgt_ids.reshape(-1))
            ol.backward()
            do_vf = bool(audit_every is not None and st % audit_every == 0)
            opt.step("medical", td, 1.0, verify_freeze=do_vf)
        _sync(dev)
        el = time.perf_counter() - ts0
        tps = (n_steps * batch_size * seq_len) / el
        ms_st = (el / n_steps) * 1000.0
        rel_pct = ((ms_st / profiles["A_ungoverned_baseline"]["ms_per_step"]) - 1.0) * 100.0
        profiles[label] = {
            "audit_every": audit_every,
            "steps_timed": n_steps,
            "elapsed_sec": el,
            "ms_per_step": ms_st,
            "tok_per_sec": tps,
            "relative_time_overhead_pct": rel_pct,
            "peak_vram_alloc_mb": torch.cuda.max_memory_allocated(dev) / (1024 * 1024),
            "peak_vram_reserved_mb": torch.cuda.max_memory_reserved(dev) / (1024 * 1024),
        }
        print(f"  {label}: {tps:.1f} tok/s ({ms_st:.1f} ms/step, {rel_pct:+.2f}% vs baseline)")
        del m, opt
        gc.collect()
        torch.cuda.empty_cache()

    out_dir = ROOT / "artifacts/v2_validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "preset": "slm-500m",
        "parameter_count": 514373820,
        "device": str(dev),
        "precision": "bfloat16" if use_bf16 else "float32",
        "batch_size": batch_size,
        "seq_len": seq_len,
        "component_latencies_ms": {
            "boolean_authorization_20_layers": auth_ms_per_step,
            "provenance_propagation_20_layers": prov_prop_ms_per_step,
            "governed_attention_single_layer": sum(attn_times) / len(attn_times),
            "governed_forward_full_step": sum(fwd_times) / len(fwd_times),
            "governed_backward_with_grad_ckpt": sum(bwd_times) / len(bwd_times),
            "governed_optimizer_step": sum(opt_times) / len(opt_times),
            "gpu_to_cpu_public_transfer": gpu_to_cpu_ms,
            "sha256_public_hashing_cpu_only": sha256_cpu_only_ms,
            "evidence_json_serialization": evidence_serialize_ms,
            "evidence_durable_fsync_write": evidence_persist_fsync_ms,
            "batch_inference_bs2_seq512": batch_inf_ms,
            "autoregressive_generation_32_tokens": gen_32_ms,
        },
        "audit_interval_profiles": profiles,
    }
    (out_dir / "profile_500m_overhead.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    csv_rows = [{"mode": k, **v} for k, v in profiles.items()]
    all_fields = ["mode", "audit_every", "steps_timed", "elapsed_sec", "ms_per_step", "tok_per_sec", "relative_time_overhead_pct", "peak_vram_alloc_mb", "peak_vram_reserved_mb"]
    with (out_dir / "profile_500m_overhead.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=all_fields)
        w.writeheader()
        for row in csv_rows:
            w.writerow({k: row.get(k, "") for k in all_fields})
    print(f"Saved {out_dir / 'profile_500m_overhead.json'}")


if __name__ == "__main__":
    main()
