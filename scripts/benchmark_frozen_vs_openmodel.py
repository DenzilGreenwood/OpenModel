"""Phase 2.3: Conventional Frozen vs. OpenModel Throughput Investigation (5 repeated interleaved trials)."""

from __future__ import annotations

import csv
import gc
import json
from pathlib import Path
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
from openmodel.governance.authority import DomainRegistry, Ticket
from openmodel.governance.optimizer import GovernedAdamW
from openmodel.governance.policy import default_openmodel_policy
from openmodel.model.baseline import UngovernedBaselineSLM, copy_governed_weights_to_baseline
from openmodel.model.slm import OpenModelSLM


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _measure_frozen_baseline(
    cfg: Any,
    reg: DomainRegistry,
    init_ref: OpenModelSLM,
    dev: torch.device,
    amp_dtype: torch.dtype,
    use_bf16: bool,
    steps: int,
    batch_size: int,
    seq_len: int,
    audit_every: int | None,
) -> dict[str, Any]:
    m = UngovernedBaselineSLM(cfg)
    copy_governed_weights_to_baseline(init_ref, m)
    m = m.to(dev)
    for name, p in m.named_parameters():
        if ".experts." not in name:
            p.requires_grad_(False)
    med_params = [p for n, p in m.named_parameters() if ".experts.medical." in n]
    shared_params = [p for n, p in m.named_parameters() if ".experts." not in n]
    opt = torch.optim.AdamW(med_params, lr=2e-4, betas=(0.9, 0.95), weight_decay=0.01)

    in_ids = torch.randint(4, cfg.vocab_size, (batch_size, seq_len), device=dev)
    in_ids[:, 0] = 1
    tgt_ids = torch.randint(4, cfg.vocab_size, (batch_size, seq_len), device=dev)

    # Warmup (3 steps)
    m.train()
    for _ in range(3):
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
            loss = F.cross_entropy(m(in_ids, active_experts=("medical",)).float().reshape(-1, cfg.vocab_size), tgt_ids.reshape(-1))
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    _sync(dev)
    t0 = time.perf_counter()
    for s in range(1, steps + 1):
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
            loss = F.cross_entropy(m(in_ids, active_experts=("medical",)).float().reshape(-1, cfg.vocab_size), tgt_ids.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(med_params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if audit_every is not None and audit_every > 0 and s % audit_every == 0:
            import hashlib
            h = hashlib.sha256()
            for p in shared_params:
                h.update(p.detach().to("cpu").contiguous().view(torch.uint8).numpy().tobytes())
            _ = h.hexdigest()

    _sync(dev)
    elapsed = time.perf_counter() - t0
    vram_alloc = torch.cuda.max_memory_allocated(dev) / (1024 * 1024) if dev.type == "cuda" else 0.0
    vram_res = torch.cuda.max_memory_reserved(dev) / (1024 * 1024) if dev.type == "cuda" else 0.0
    toks = steps * batch_size * seq_len
    del m, opt
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "elapsed_sec": elapsed,
        "tok_per_sec": toks / elapsed,
        "peak_vram_alloc_mb": vram_alloc,
        "peak_vram_reserved_mb": vram_res,
    }


def _measure_openmodel(
    cfg: Any,
    reg: DomainRegistry,
    init_ref: OpenModelSLM,
    dev: torch.device,
    amp_dtype: torch.dtype,
    use_bf16: bool,
    steps: int,
    batch_size: int,
    seq_len: int,
    skip_frozen_grads: bool,
    audit_every: int | None,
) -> dict[str, Any]:
    policy = default_openmodel_policy(reg)
    m = OpenModelSLM(cfg, policy)
    m.load_state_dict(init_ref.state_dict())
    m = m.to(dev)
    opt = GovernedAdamW(m, policy, lr_by_domain={"public": 3e-4, "medical": 2e-4})
    if skip_frozen_grads:
        for dom, part in opt.partitions.items():
            if not policy.omega_allows("medical", dom):
                for p in part.params:
                    p.requires_grad_(False)

    td = Ticket.for_training(reg, "medical")
    in_ids = torch.randint(4, cfg.vocab_size, (batch_size, seq_len), device=dev)
    in_ids[:, 0] = 1
    tgt_ids = torch.randint(4, cfg.vocab_size, (batch_size, seq_len), device=dev)
    prov = [[0] + [reg.bit("medical")] * (seq_len - 1) for _ in range(batch_size)]

    m.train()
    for _ in range(3):
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
            out = m(in_ids, td, token_prov=prov)
            loss = F.cross_entropy(out.logits.float().reshape(-1, cfg.vocab_size), tgt_ids.reshape(-1))
        loss.backward()
        opt.step("medical", td, 1.0, verify_freeze=False)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    _sync(dev)
    t0 = time.perf_counter()
    for s in range(1, steps + 1):
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
            out = m(in_ids, td, token_prov=prov)
            loss = F.cross_entropy(out.logits.float().reshape(-1, cfg.vocab_size), tgt_ids.reshape(-1))
        loss.backward()
        do_audit = bool(audit_every is not None and audit_every > 0 and s % audit_every == 0)
        opt.step("medical", td, 1.0, verify_freeze=do_audit)

    _sync(dev)
    elapsed = time.perf_counter() - t0
    vram_alloc = torch.cuda.max_memory_allocated(dev) / (1024 * 1024) if dev.type == "cuda" else 0.0
    vram_res = torch.cuda.max_memory_reserved(dev) / (1024 * 1024) if dev.type == "cuda" else 0.0
    toks = steps * batch_size * seq_len
    del m, opt
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "elapsed_sec": elapsed,
        "tok_per_sec": toks / elapsed,
        "peak_vram_alloc_mb": vram_alloc,
        "peak_vram_reserved_mb": vram_res,
    }


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32

    cfg = MODEL_PRESETS["slm-35m"]
    reg = DomainRegistry(cfg.domains)
    policy = default_openmodel_policy(reg)
    torch.manual_seed(42)
    init_ref = OpenModelSLM(cfg, policy)

    steps, batch_size, seq_len, repeats = 50, 8, 512, 5
    configs = [
        ("Frozen_NoAudit", "frozen", False, None),
        ("Frozen_Audit25", "frozen", False, 25),
        ("OpenModel_FullBwd_NoAudit", "openmodel", False, None),
        ("OpenModel_GradSkip_NoAudit", "openmodel", True, None),
        ("OpenModel_GradSkip_Audit25", "openmodel", True, 25),
        ("OpenModel_GradSkip_Audit100", "openmodel", True, 100),
    ]
    trials_by_name: dict[str, list[dict[str, Any]]] = {name: [] for name, *_ in configs}

    for r_idx in range(repeats):
        ordered = configs if (r_idx % 2 == 0) else list(reversed(configs))
        print(f"--- Trial {r_idx + 1}/{repeats} ---")
        for name, kind, skip_g, audit_ev in ordered:
            if kind == "frozen":
                res = _measure_frozen_baseline(
                    cfg, reg, init_ref, dev, amp_dtype, use_bf16, steps, batch_size, seq_len, audit_ev
                )
            else:
                res = _measure_openmodel(
                    cfg, reg, init_ref, dev, amp_dtype, use_bf16, steps, batch_size, seq_len, skip_g, audit_ev
                )
            trials_by_name[name].append(res)
            print(f"  {name}: {res['tok_per_sec']:.1f} tok/s ({res['elapsed_sec']:.3f}s)")

    summary: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []
    frozen_mean_tps = statistics.mean([t["tok_per_sec"] for t in trials_by_name["Frozen_NoAudit"]])

    for name, *_ in configs:
        t_list = trials_by_name[name]
        tps_vals = [t["tok_per_sec"] for t in t_list]
        sec_vals = [t["elapsed_sec"] for t in t_list]
        mean_tps = statistics.mean(tps_vals)
        summary[name] = {
            "trials": t_list,
            "tok_per_sec_mean": mean_tps,
            "tok_per_sec_median": statistics.median(tps_vals),
            "tok_per_sec_std": statistics.stdev(tps_vals),
            "elapsed_sec_mean": statistics.mean(sec_vals),
            "elapsed_sec_std": statistics.stdev(sec_vals),
            "throughput_vs_frozen_noaudit_pct": (mean_tps / frozen_mean_tps) * 100.0,
            "peak_vram_alloc_mb": max(t["peak_vram_alloc_mb"] for t in t_list),
            "peak_vram_reserved_mb": max(t["peak_vram_reserved_mb"] for t in t_list),
        }
        csv_rows.append(
            {
                "config": name,
                "tok_per_sec_mean": summary[name]["tok_per_sec_mean"],
                "tok_per_sec_median": summary[name]["tok_per_sec_median"],
                "tok_per_sec_std": summary[name]["tok_per_sec_std"],
                "elapsed_sec_mean": summary[name]["elapsed_sec_mean"],
                "throughput_vs_frozen_noaudit_pct": summary[name]["throughput_vs_frozen_noaudit_pct"],
                "peak_vram_alloc_mb": summary[name]["peak_vram_alloc_mb"],
                "peak_vram_reserved_mb": summary[name]["peak_vram_reserved_mb"],
            }
        )

    out_dir = ROOT / "artifacts/v2_validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "preset": "slm-35m",
        "device": str(dev),
        "precision": "bfloat16" if use_bf16 else "float32",
        "steps_per_trial": steps,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "repeats": repeats,
        "configs": summary,
    }
    (out_dir / "frozen_vs_openmodel_perf.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with (out_dir / "frozen_vs_openmodel_perf.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    print(f"Saved {out_dir / 'frozen_vs_openmodel_perf.json'}")


if __name__ == "__main__":
    main()
