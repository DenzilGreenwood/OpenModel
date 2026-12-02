"""Benchmark OpenModelSLM governance overhead vs. identical-size UngovernedBaselineSLM."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openmodel.config import MODEL_PRESETS
from openmodel.governance.authority import DomainRegistry, Ticket
from openmodel.governance.optimizer import GovernedAdamW
from openmodel.governance.policy import default_openmodel_policy
from openmodel.model.baseline import UngovernedBaselineSLM
from openmodel.model.slm import OpenModelSLM


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark OpenModel governance cost vs. baseline.")
    parser.add_argument("--preset", choices=list(MODEL_PRESETS.keys()), default="slm-35m")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--audit-every", type=int, default=25)
    parser.add_argument("--output", type=str, default="artifacts/governance_cost_benchmark.json")
    args = parser.parse_args()

    cfg = MODEL_PRESETS[args.preset]
    seq_len = min(args.seq_len, cfg.max_seq_len)
    dev = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32

    reg = DomainRegistry(cfg.domains)
    policy = default_openmodel_policy(reg)

    torch.manual_seed(42)
    gov_model = OpenModelSLM(cfg, policy).to(dev)
    torch.manual_seed(42)
    base_model = UngovernedBaselineSLM(cfg).to(dev)

    gov_params = gov_model.parameter_counts()["total"]
    base_params = base_model.parameter_count()
    assert gov_params == base_params, f"Parameter mismatch: {gov_params} vs {base_params}"

    # Pre-generate deterministic batches on CPU so data loading is excluded from compute benchmark
    gen = torch.Generator(device="cpu").manual_seed(101)
    total_batches = args.warmup_steps + args.steps
    batches = []
    for _ in range(total_batches):
        raw = torch.randint(4, cfg.vocab_size, (args.batch_size, seq_len + 1), generator=gen)
        raw[:, 0] = cfg.bos_token_id
        batches.append((raw[:, :-1], raw[:, 1:]))

    pub_prov_cpu = [[0] + [reg.bit("public")] * (seq_len - 1) for _ in range(args.batch_size)]
    med_prov_cpu = [[0] + [reg.bit("medical")] * (seq_len - 1) for _ in range(args.batch_size)]
    t_pub_train = Ticket.for_training(reg, "public")
    t_med_train = Ticket.for_training(reg, "medical")
    t_med_inf = Ticket.for_domain_inference(reg, ["public", "medical"], active_experts=["medical"])

    # --- 1. Benchmark UngovernedBaselineSLM ---
    base_opt = torch.optim.AdamW(base_model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    base_model.train()
    t_base_start = 0.0
    base_losses = []
    for idx, (inp_cpu, tgt_cpu) in enumerate(batches):
        if idx == args.warmup_steps:
            _sync(dev)
            t_base_start = time.perf_counter()
        inp = inp_cpu.to(dev)
        tgt = tgt_cpu.to(dev)
        experts = () if idx % 2 == 0 else ("medical",)
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
            logits = base_model(inp, active_experts=experts)
            loss = F.cross_entropy(logits.float().reshape(-1, cfg.vocab_size), tgt.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
        base_opt.step()
        base_opt.zero_grad(set_to_none=True)
        if idx >= args.warmup_steps:
            base_losses.append(float(loss.item()))

    _sync(dev)
    base_train_sec = time.perf_counter() - t_base_start
    base_peak_vram_mb = (
        torch.cuda.max_memory_allocated(dev) / (1024 * 1024) if dev.type == "cuda" else 0.0
    )

    # Inference benchmark (baseline)
    base_model.eval()
    inf_inp = batches[0][0].to(dev)
    with torch.no_grad():
        for _ in range(5):
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
                _ = base_model(inf_inp, active_experts=("medical",))
        _sync(dev)
        t0 = time.perf_counter()
        for _ in range(20):
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
                _ = base_model(inf_inp, active_experts=("medical",))
        _sync(dev)
        base_inf_ms = ((time.perf_counter() - t0) / 20.0) * 1000.0

    # --- 2. Benchmark OpenModelSLM (with full gating, provenance, disjoint AdamW & freeze audits) ---
    gov_opt = GovernedAdamW(gov_model, policy, lr_by_domain={"public": 3e-4, "medical": 3e-4})
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    gov_model.train()
    t_gov_start = 0.0
    gov_losses = []
    for idx, (inp_cpu, tgt_cpu) in enumerate(batches):
        if idx == args.warmup_steps:
            _sync(dev)
            t_gov_start = time.perf_counter()
        inp = inp_cpu.to(dev)
        tgt = tgt_cpu.to(dev)
        is_pub = idx % 2 == 0
        dom = "public" if is_pub else "medical"
        ticket = t_pub_train if is_pub else t_med_train
        prov = pub_prov_cpu if is_pub else med_prov_cpu

        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
            out = gov_model(inp, ticket=ticket, token_prov=prov)
            loss = F.cross_entropy(out.logits.float().reshape(-1, cfg.vocab_size), tgt.reshape(-1))
        loss.backward()
        do_audit = args.audit_every > 0 and ((idx + 1) % args.audit_every == 0)
        gov_opt.step(batch_domain=dom, ticket=ticket, grad_clip=1.0, verify_freeze=do_audit)
        if idx >= args.warmup_steps:
            gov_losses.append(float(loss.item()))

    _sync(dev)
    gov_train_sec = time.perf_counter() - t_gov_start
    gov_peak_vram_mb = (
        torch.cuda.max_memory_allocated(dev) / (1024 * 1024) if dev.type == "cuda" else 0.0
    )

    gov_model.eval()
    with torch.no_grad():
        for _ in range(5):
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
                _ = gov_model(inf_inp, ticket=t_med_inf, token_prov=med_prov_cpu)
        _sync(dev)
        t0 = time.perf_counter()
        for _ in range(20):
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
                _ = gov_model(inf_inp, ticket=t_med_inf, token_prov=med_prov_cpu)
        _sync(dev)
        gov_inf_ms = ((time.perf_counter() - t0) / 20.0) * 1000.0

    tokens_timed = args.steps * args.batch_size * seq_len
    base_tps = tokens_timed / base_train_sec
    gov_tps = tokens_timed / gov_train_sec
    train_overhead_pct = ((gov_train_sec - base_train_sec) / base_train_sec) * 100.0
    inf_overhead_pct = ((gov_inf_ms - base_inf_ms) / base_inf_ms) * 100.0

    payload = {
        "preset": args.preset,
        "device": str(dev),
        "dtype": str(amp_dtype),
        "parameter_count": gov_params,
        "parameter_parity": (gov_params == base_params),
        "steps_timed": args.steps,
        "batch_size": args.batch_size,
        "seq_len": seq_len,
        "tokens_timed": tokens_timed,
        "baseline": {
            "train_sec": base_train_sec,
            "train_ms_per_step": (base_train_sec / args.steps) * 1000.0,
            "train_tok_per_sec": base_tps,
            "inference_ms_per_batch": base_inf_ms,
            "peak_vram_mb": base_peak_vram_mb,
            "final_loss": base_losses[-1],
        },
        "governed": {
            "train_sec": gov_train_sec,
            "train_ms_per_step": (gov_train_sec / args.steps) * 1000.0,
            "train_tok_per_sec": gov_tps,
            "inference_ms_per_batch": gov_inf_ms,
            "peak_vram_mb": gov_peak_vram_mb,
            "final_loss": gov_losses[-1],
            "audit_every": args.audit_every,
        },
        "overhead": {
            "train_time_overhead_pct": train_overhead_pct,
            "inference_latency_overhead_pct": inf_overhead_pct,
            "vram_delta_mb": gov_peak_vram_mb - base_peak_vram_mb,
        },
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
