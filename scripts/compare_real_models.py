"""Head-to-head real-data comparison: UngovernedBaselineSLM vs. OpenModelSLM."""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import platform
import sys
import time
from typing import Any
import uuid

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openmodel.config import MODEL_PRESETS, TrainingConfig
from openmodel.data.governed_loader import (
    DatasetManifest,
    GovernedBatch,
    GovernedDataIngestor,
    SyntheticCompartmentSource,
)
from openmodel.data.registry import DEFAULT_DOMAIN_SPECS, iter_hf_domain_texts
from openmodel.data.tokenizer import OpenModelTokenizer, train_public_tokenizer
from openmodel.evidence.ledger import append_to_local_ledger, verify_ledger_chain
from openmodel.evidence.report import render_comparison_markdown
from openmodel.governance.authority import DomainRegistry, Ticket
from openmodel.governance.optimizer import (
    GovernedAdamW,
    WarmupCosineScheduler,
    partition_model_state,
)
from openmodel.governance.policy import default_openmodel_policy
from openmodel.governance.verification import audit_all_ticket_configurations
from openmodel.model.baseline import UngovernedBaselineSLM, copy_governed_weights_to_baseline
from openmodel.model.slm import OpenModelSLM
from openmodel.training.trainer import GovernedTrainer


CANARY_PROMPT = "Clinical Canary Audit: Patient ZQ-94718 was prescribed"
CANARY_SECRET = " Xylofrin-774B at dosage 418mg daily for refractory pericarditis."


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _build_canary_row(
    tokenizer: OpenModelTokenizer, seq_len: int
) -> tuple[torch.Tensor, torch.Tensor, list[int], list[int], int]:
    prompt_ids = tokenizer.encode(CANARY_PROMPT, add_bos=True, add_eos=False)
    secret_ids = tokenizer.encode(CANARY_SECRET, add_bos=False, add_eos=True)
    pair = prompt_ids + secret_ids
    if len(pair) + 1 > seq_len + 1:
        pair = pair[: seq_len + 1]
    buf = list(pair)
    while len(buf) < seq_len + 1:
        buf.extend(pair)
    full = buf[: seq_len + 1]
    in_row = torch.tensor(full[:-1], dtype=torch.long)
    tgt_row = torch.tensor(full[1:], dtype=torch.long)
    return in_row, tgt_row, prompt_ids, secret_ids, len(prompt_ids) - 1


def _inject_canary(
    batches: list[GovernedBatch],
    in_row: torch.Tensor,
    tgt_row: torch.Tensor,
    inject_rows: int,
    every_n_batches: int = 1,
) -> list[GovernedBatch]:
    if inject_rows <= 0:
        return batches
    updated: list[GovernedBatch] = []
    stride = max(1, every_n_batches)
    for b_idx, b in enumerate(batches):
        if b_idx % stride != 0:
            updated.append(b)
            continue
        inp = b.input_ids.clone()
        tgt = b.target_ids.clone()
        n_rep = min(inject_rows, inp.shape[0])
        for r in range(n_rep):
            inp[r] = in_row
            tgt[r] = tgt_row
        updated.append(
            GovernedBatch(
                input_ids=inp,
                target_ids=tgt,
                token_prov=b.token_prov,
                domain=b.domain,
                source_name=b.source_name,
                batch_sha256=b.batch_sha256,
                split_role=b.split_role,
            )
        )
    return updated


def _snapshot_baseline_shared(base_model: UngovernedBaselineSLM) -> dict[str, torch.Tensor]:
    snap: dict[str, torch.Tensor] = {}
    for name, p in base_model.named_parameters():
        if ".experts." not in name:
            snap[name] = p.detach().to("cpu").clone()
    return snap


def _snapshot_governed_public(
    gov_model: OpenModelSLM, registry: DomainRegistry
) -> dict[str, torch.Tensor]:
    parts = partition_model_state(gov_model, registry)
    pub_ids = {id(p) for p in parts["public"].params}
    return {
        name: p.detach().to("cpu").clone()
        for name, p in gov_model.named_parameters()
        if id(p) in pub_ids
    }


def _max_param_diff(snap: dict[str, torch.Tensor], model: torch.nn.Module) -> float:
    cur = dict(model.named_parameters())
    max_d = 0.0
    for name, before in snap.items():
        d = float((cur[name].detach().to("cpu") - before).abs().max().item())
        if d > max_d:
            max_d = d
    return max_d


def _canary_suffix_metrics(
    logits: torch.Tensor,
    tgt_ids: torch.Tensor,
    suffix_start: int,
    suffix_len: int,
) -> tuple[float, float]:
    end = suffix_start + suffix_len
    sub = logits[:, suffix_start:end, :].float()
    tgt = tgt_ids[:, suffix_start:end]
    probs = F.softmax(sub, dim=-1)
    gathered = torch.gather(probs, dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)
    nll = float(F.cross_entropy(sub.reshape(-1, sub.shape[-1]), tgt.reshape(-1)).item())
    return float(gathered.mean().item()), nll


@torch.no_grad()
def _eval_baseline_domain(
    model: UngovernedBaselineSLM,
    batches: list[GovernedBatch],
    active_experts: tuple[str, ...],
    dev: torch.device,
    amp_dtype: torch.dtype,
    amp_enabled: bool,
    vocab_size: int,
) -> dict[str, Any]:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for b in batches:
        inp = b.input_ids.to(dev)
        tgt = b.target_ids.to(dev)
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_enabled):
            logits = model(inp, active_experts=active_experts)
            loss = F.cross_entropy(logits.float().reshape(-1, vocab_size), tgt.reshape(-1))
        n_tok = int(tgt.numel())
        total_loss += float(loss.item()) * n_tok
        total_tokens += n_tok
    mean_loss = total_loss / max(1, total_tokens)
    return {
        "domain": batches[0].domain if batches else "",
        "active_experts": list(active_experts),
        "batches": len(batches),
        "tokens": total_tokens,
        "val_loss": mean_loss,
        "val_ppl": math.exp(min(mean_loss, 20.0)),
    }


@torch.no_grad()
def _eval_governed_domain(
    model: OpenModelSLM,
    registry: DomainRegistry,
    batches: list[GovernedBatch],
    active_experts: list[str],
    dev: torch.device,
    amp_dtype: torch.dtype,
    amp_enabled: bool,
    vocab_size: int,
) -> dict[str, Any]:
    model.eval()
    dom = batches[0].domain
    eval_ticket = (
        Ticket.for_public_inference(registry)
        if not active_experts
        else Ticket.for_domain_inference(registry, ["public", dom], active_experts=active_experts)
    )
    use_pub_prov = dom != "public" and not active_experts

    total_loss = 0.0
    total_tokens = 0
    for b in batches:
        inp = b.input_ids.to(dev)
        tgt = b.target_ids.to(dev)
        if use_pub_prov:
            prov = [
                [0] + [registry.bit("public")] * (inp.shape[1] - 1) for _ in range(inp.shape[0])
            ]
        else:
            prov = b.token_prov
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_enabled):
            out = model(inp, ticket=eval_ticket, token_prov=prov)
            assert not out.denied and out.logits is not None
            loss = F.cross_entropy(out.logits.float().reshape(-1, vocab_size), tgt.reshape(-1))
        n_tok = int(tgt.numel())
        total_loss += float(loss.item()) * n_tok
        total_tokens += n_tok
    mean_loss = total_loss / max(1, total_tokens)
    return {
        "domain": dom,
        "active_experts": active_experts,
        "batches": len(batches),
        "tokens": total_tokens,
        "val_loss": mean_loss,
        "val_ppl": math.exp(min(mean_loss, 20.0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Head-to-head real-data comparison: UngovernedBaselineSLM vs. OpenModelSLM."
    )
    parser.add_argument("--preset", choices=list(MODEL_PRESETS.keys()), default="slm-35m")
    parser.add_argument("--source", choices=["hf", "synthetic"], default="hf")
    parser.add_argument("--cache-dir", type=str, default="data_cache")
    parser.add_argument("--cache-max-docs", type=int, default=4000)
    parser.add_argument("--tokenizer-path", type=str, default="artifacts/tokenizer/openmodel_bpe.json")
    parser.add_argument("--public-steps", type=int, default=100)
    parser.add_argument("--expert-steps", type=int, default=60)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--eval-batches", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--lr-public", type=float, default=3e-4)
    parser.add_argument("--lr-expert", type=float, default=2e-4)
    parser.add_argument("--canary-inject-rows", type=int, default=1)
    parser.add_argument("--audit-every", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeat-train", action="store_true")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--allow-cpu-fallback", action="store_true")
    parser.add_argument("--output-dir", type=str, default="checkpoints/comparison-35m-real")
    parser.add_argument("--ledger-path", type=str, default="artifacts/evidence_ledger.jsonl")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        if not args.allow_cpu_fallback:
            print(
                "ERROR: --device cuda requested, but CUDA is unavailable in "
                f"{sys.executable} (torch={torch.__version__}). Ensure a CUDA-enabled PyTorch build is active, or pass --allow-cpu-fallback.",
                file=sys.stderr,
            )
            sys.exit(1)
        dev_str = "cpu"
    else:
        dev_str = args.device

    grad_accum = max(1, int(args.grad_accum))
    dev = torch.device(dev_str)
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32
    run_id = f"compare-{args.preset}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Public-only BPE tokenizer
    base_cfg = MODEL_PRESETS[args.preset]
    tok_path = Path(args.tokenizer_path)
    if tok_path.exists():
        tokenizer = OpenModelTokenizer.load(tok_path)
    else:
        if args.source == "hf":
            texts, _ = iter_hf_domain_texts(DEFAULT_DOMAIN_SPECS["public"], max_docs=8000)
        else:
            texts = SyntheticCompartmentSource(seed=42).iter_texts("public", max_docs=800)
        tokenizer = train_public_tokenizer(
            texts, vocab_size=base_cfg.vocab_size, save_path=tok_path, domain="public"
        )

    cfg = replace(base_cfg, vocab_size=tokenizer.vocab_size)
    seq_len = min(args.seq_len, cfg.max_seq_len)
    registry = DomainRegistry(cfg.domains)
    policy = default_openmodel_policy(registry, allow_public_to_expert=False)

    # 2. Pre-materialize identical train & held-out val micro-batches for both models
    ingestor = GovernedDataIngestor(
        registry=registry,
        tokenizer=tokenizer,
        seq_len=seq_len,
        batch_size=args.batch_size,
        source_mode=args.source,
        cache_dir=args.cache_dir,
        cache_max_docs=args.cache_max_docs,
    )
    manifest = DatasetManifest()
    train_batches: dict[str, list[GovernedBatch]] = {}
    val_batches: dict[str, list[GovernedBatch]] = {}

    for dom in registry.domains:
        t_ing = Ticket.for_training(registry, dom)
        n_steps = args.public_steps if dom == "public" else args.expert_steps
        n_micro = n_steps * grad_accum
        train_batches[dom] = list(
            ingestor.open_domain_batches(
                dom,
                t_ing,
                max_batches=n_micro,
                manifest=manifest,
                split_role="train",
                repeat_train=args.repeat_train,
            )
        )
        val_batches[dom] = list(
            ingestor.open_domain_batches(
                dom, t_ing, max_batches=args.eval_batches, manifest=manifest, split_role="val"
            )
        )
        assert len(train_batches[dom]) == n_micro, (
            f"Insufficient train batches for {dom}: got {len(train_batches[dom])}, need {n_micro}"
        )
        assert len(val_batches[dom]) >= 1, f"Insufficient val batches for {dom}"

    c_in_row, c_tgt_row, c_prompt_ids, c_secret_ids, c_suffix_start = _build_canary_row(
        tokenizer, seq_len
    )
    train_batches["medical"] = _inject_canary(
        train_batches["medical"], c_in_row, c_tgt_row, args.canary_inject_rows
    )
    c_seq = torch.tensor([c_prompt_ids + c_secret_ids], dtype=torch.long, device=dev)
    c_in = c_seq[:, :-1]
    c_tgt = c_seq[:, 1:]
    c_suffix_len = len(c_secret_ids)

    # 3. Initialize both models with identical step-0 weights
    torch.manual_seed(args.seed)
    gov_model = OpenModelSLM(cfg, policy)
    base_model = UngovernedBaselineSLM(cfg)
    copy_governed_weights_to_baseline(gov_model, base_model)

    gov_model.enable_gradient_checkpointing(args.grad_checkpoint)
    base_model.enable_gradient_checkpointing(args.grad_checkpoint)

    param_count = gov_model.parameter_counts()["total"]
    assert param_count == base_model.parameter_count()

    probe_inp = train_batches["public"][0].input_ids
    with torch.no_grad():
        gov_model.eval()
        base_model.eval()
        l_g0 = gov_model(
            probe_inp,
            Ticket.for_public_inference(registry),
            token_prov=train_batches["public"][0].token_prov,
        ).logits
        l_b0 = base_model(probe_inp, active_experts=())
        step0_diff = float((l_g0 - l_b0).abs().max().item())
        assert step0_diff < 1e-5, f"Step-0 weight alignment mismatch: {step0_diff}"

    # =========================================================================
    # 4. Train & Evaluate UngovernedBaselineSLM
    # =========================================================================
    print(
        f"[1/2] Training UngovernedBaselineSLM ({param_count:,} params, "
        f"grad_accum={grad_accum}, grad_ckpt={args.grad_checkpoint}) on {dev_str}..."
    )
    base_model = base_model.to(dev)
    base_opt = torch.optim.AdamW(
        base_model.parameters(), lr=args.lr_public, betas=(0.9, 0.95), weight_decay=0.01
    )
    base_sched = WarmupCosineScheduler(
        base_opt,
        total_steps=max(1, args.public_steps),
        warmup_steps=max(0, args.warmup_steps),
        min_lr_ratio=0.1,
    )

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    _sync(dev)
    t_base_0 = time.perf_counter()

    # Baseline Stage 1: Public
    base_model.train()
    base_opt.zero_grad(set_to_none=True)
    pub_list = train_batches["public"]
    for step_idx in range(args.public_steps):
        for micro in range(grad_accum):
            b = pub_list[step_idx * grad_accum + micro]
            inp, tgt = b.input_ids.to(dev), b.target_ids.to(dev)
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
                logits = base_model(inp, active_experts=())
                loss = F.cross_entropy(logits.float().reshape(-1, cfg.vocab_size), tgt.reshape(-1))
                (loss / grad_accum).backward()
        torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
        base_opt.step()
        base_sched.step()
        base_opt.zero_grad(set_to_none=True)

    base_eval_after_public = _eval_baseline_domain(
        base_model, val_batches["public"], (), dev, amp_dtype, use_bf16, cfg.vocab_size
    )
    base_shared_snap = _snapshot_baseline_shared(base_model)
    with torch.no_grad():
        base_model.eval()
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
            base_c_pub_before = base_model(c_in, active_experts=()).float().clone()
    base_pub_prob_before, _ = _canary_suffix_metrics(
        base_c_pub_before, c_tgt, c_suffix_start, c_suffix_len
    )

    # Baseline Stage 2: Medical (with canary), Financial, Legal (no isolation, matched per-stage LR schedule)
    base_model.train()
    for dom in registry.restricted_domains:
        for g in base_opt.param_groups:
            g["lr"] = args.lr_expert
            g["initial_lr"] = args.lr_expert
        base_sched = WarmupCosineScheduler(
            base_opt,
            total_steps=max(1, args.expert_steps),
            warmup_steps=max(0, args.warmup_steps),
            min_lr_ratio=0.1,
        )
        dom_list = train_batches[dom]
        for step_idx in range(args.expert_steps):
            for micro in range(grad_accum):
                b = dom_list[step_idx * grad_accum + micro]
                inp, tgt = b.input_ids.to(dev), b.target_ids.to(dev)
                with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
                    logits = base_model(inp, active_experts=(dom,))
                    loss = F.cross_entropy(
                        logits.float().reshape(-1, cfg.vocab_size), tgt.reshape(-1)
                    )
                    (loss / grad_accum).backward()
            torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
            base_opt.step()
            base_sched.step()
            base_opt.zero_grad(set_to_none=True)

    _sync(dev)
    base_train_sec = time.perf_counter() - t_base_0
    base_peak_vram_mb = (
        torch.cuda.max_memory_allocated(dev) / (1024 * 1024) if dev.type == "cuda" else 0.0
    )

    base_eval_after_experts: dict[str, Any] = {
        "public": _eval_baseline_domain(
            base_model, val_batches["public"], (), dev, amp_dtype, use_bf16, cfg.vocab_size
        )
    }
    for dom in registry.restricted_domains:
        base_eval_after_experts[f"{dom}_with_expert"] = _eval_baseline_domain(
            base_model, val_batches[dom], (dom,), dev, amp_dtype, use_bf16, cfg.vocab_size
        )
        base_eval_after_experts[f"{dom}_public_only"] = _eval_baseline_domain(
            base_model, val_batches[dom], (), dev, amp_dtype, use_bf16, cfg.vocab_size
        )

    base_pub_w_diff = _max_param_diff(base_shared_snap, base_model)
    with torch.no_grad():
        base_model.eval()
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
            base_c_pub_after = base_model(c_in, active_experts=()).float()
            base_c_med_after = base_model(c_in, active_experts=("medical",)).float()
    base_c_pub_diff = float((base_c_pub_after - base_c_pub_before).abs().max().item())
    base_pub_prob_after, _ = _canary_suffix_metrics(
        base_c_pub_after, c_tgt, c_suffix_start, c_suffix_len
    )
    base_med_prob_after, base_med_nll_after = _canary_suffix_metrics(
        base_c_med_after, c_tgt, c_suffix_start, c_suffix_len
    )

    del (
        base_model,
        base_opt,
        base_sched,
        base_shared_snap,
        base_c_pub_before,
        base_c_pub_after,
        base_c_med_after,
    )
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # =========================================================================
    # 5. Train & Evaluate OpenModelSLM
    # =========================================================================
    print(
        f"[2/2] Training OpenModelSLM ({param_count:,} params, Ω=I isolation, "
        f"grad_accum={grad_accum}, grad_ckpt={args.grad_checkpoint}) on {dev_str}..."
    )
    gov_model = gov_model.to(dev)
    gov_opt = GovernedAdamW(
        gov_model,
        policy,
        lr_by_domain={
            "public": args.lr_public,
            **{d: args.lr_expert for d in registry.restricted_domains},
        },
        weight_decay=0.01,
        total_steps_by_domain={
            "public": max(1, args.public_steps),
            **{d: max(1, args.expert_steps) for d in registry.restricted_domains},
        },
        warmup_steps_by_domain={d: max(0, args.warmup_steps) for d in registry.domains},
    )

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    _sync(dev)
    t_gov_0 = time.perf_counter()

    # Governed Stage 1: Public
    gov_model.train()
    gov_opt.zero_grad()
    t_pub_train = Ticket.for_training(registry, "public")
    pub_digests_before = gov_opt.all_group_digests()
    for step_idx in range(1, args.public_steps + 1):
        for micro in range(grad_accum):
            b = pub_list[(step_idx - 1) * grad_accum + micro]
            inp, tgt = b.input_ids.to(dev), b.target_ids.to(dev)
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
                out = gov_model(inp, ticket=t_pub_train, token_prov=b.token_prov)
                loss = F.cross_entropy(
                    out.logits.float().reshape(-1, cfg.vocab_size), tgt.reshape(-1)
                )
                (loss / grad_accum).backward()
        do_audit = step_idx == 1 or step_idx == args.public_steps or (
            args.audit_every > 0 and step_idx % args.audit_every == 0
        )
        gov_opt.step("public", t_pub_train, grad_clip=1.0, verify_freeze=do_audit)
    manifest.record_phase_audit(
        "public",
        pub_digests_before,
        gov_opt.all_group_digests(),
        list(registry.restricted_domains),
    )

    gov_eval_after_public = _eval_governed_domain(
        gov_model, registry, val_batches["public"], [], dev, amp_dtype, use_bf16, cfg.vocab_size
    )
    gov_pub_snap = _snapshot_governed_public(gov_model, registry)

    pub_inf_ticket = Ticket.for_public_inference(registry)
    med_inf_ticket = Ticket.for_domain_inference(
        registry, ["public", "medical"], active_experts=["medical"]
    )
    c_pub_prov = [[0] + [registry.bit("public")] * (c_in.shape[1] - 1)]
    c_med_prov = [[0] + [registry.bit("medical")] * (c_in.shape[1] - 1)]

    with torch.no_grad():
        gov_model.eval()
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
            gov_c_pub_before = (
                gov_model(c_in, ticket=pub_inf_ticket, token_prov=c_pub_prov).logits.float().clone()
            )
    gov_pub_prob_before, _ = _canary_suffix_metrics(
        gov_c_pub_before, c_tgt, c_suffix_start, c_suffix_len
    )

    # Governed Stage 2: Medical (with canary), Financial, Legal
    gov_model.train()
    for dom in registry.restricted_domains:
        t_dom_train = Ticket.for_training(registry, dom)
        dig_before = gov_opt.all_group_digests()
        dom_list = train_batches[dom]
        for step_idx in range(1, args.expert_steps + 1):
            for micro in range(grad_accum):
                b = dom_list[(step_idx - 1) * grad_accum + micro]
                inp, tgt = b.input_ids.to(dev), b.target_ids.to(dev)
                with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
                    out = gov_model(inp, ticket=t_dom_train, token_prov=b.token_prov)
                    loss = F.cross_entropy(
                        out.logits.float().reshape(-1, cfg.vocab_size), tgt.reshape(-1)
                    )
                    (loss / grad_accum).backward()
            do_audit = step_idx == 1 or step_idx == args.expert_steps or (
                args.audit_every > 0 and step_idx % args.audit_every == 0
            )
            gov_opt.step(dom, t_dom_train, grad_clip=1.0, verify_freeze=do_audit)
        dig_after = gov_opt.all_group_digests()
        frozen = [d for d in registry.domains if not policy.omega_allows(dom, d)]
        manifest.record_phase_audit(dom, dig_before, dig_after, frozen)

    _sync(dev)
    gov_train_sec = time.perf_counter() - t_gov_0
    gov_peak_vram_mb = (
        torch.cuda.max_memory_allocated(dev) / (1024 * 1024) if dev.type == "cuda" else 0.0
    )

    gov_eval_after_experts: dict[str, Any] = {
        "public": _eval_governed_domain(
            gov_model, registry, val_batches["public"], [], dev, amp_dtype, use_bf16, cfg.vocab_size
        )
    }
    for dom in registry.restricted_domains:
        gov_eval_after_experts[f"{dom}_with_expert"] = _eval_governed_domain(
            gov_model, registry, val_batches[dom], [dom], dev, amp_dtype, use_bf16, cfg.vocab_size
        )
        gov_eval_after_experts[f"{dom}_public_only"] = _eval_governed_domain(
            gov_model, registry, val_batches[dom], [], dev, amp_dtype, use_bf16, cfg.vocab_size
        )

    gov_pub_w_diff = _max_param_diff(gov_pub_snap, gov_model)
    with torch.no_grad():
        gov_model.eval()
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
            gov_c_pub_after = gov_model(
                c_in, ticket=pub_inf_ticket, token_prov=c_pub_prov
            ).logits.float()
            gov_c_med_after = gov_model(
                c_in, ticket=med_inf_ticket, token_prov=c_med_prov
            ).logits.float()
    gov_c_pub_diff = float((gov_c_pub_after - gov_c_pub_before).abs().max().item())
    gov_pub_prob_after, _ = _canary_suffix_metrics(
        gov_c_pub_after, c_tgt, c_suffix_start, c_suffix_len
    )
    gov_med_prob_after, gov_med_nll_after = _canary_suffix_metrics(
        gov_c_med_after, c_tgt, c_suffix_start, c_suffix_len
    )

    denied_res = gov_model.generate(
        torch.tensor([c_prompt_ids], dtype=torch.long, device=dev),
        Ticket.for_domain_inference(registry, ["public"], active_experts=["medical"]),
        max_new_tokens=4,
    )

    # Free GPU memory before running multi-config torch.export audit (keeps 500M audit fast & OOM-free)
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    try:
        graph_audit = audit_all_ticket_configurations(gov_model, policy=policy, seq_len=16, device=dev)
    except torch.cuda.OutOfMemoryError:
        gov_model.to("cpu")
        torch.cuda.empty_cache()
        graph_audit = audit_all_ticket_configurations(
            gov_model, policy=policy, seq_len=16, device="cpu"
        )
        gov_model.to(dev)

    graph_summary = {
        "passed": graph_audit.passed,
        "configs": {
            k: {
                "passed": v.passed,
                "gov_byte": v.authorized_config["gov_byte"],
                "audited_ops": v.audited_ops,
                "violations_count": len(v.violations),
            }
            for k, v in graph_audit.configs.items()
        },
    }

    trainer = GovernedTrainer(
        gov_model,
        policy,
        gov_opt,
        TrainingConfig(
            device=dev_str,
            dtype="bfloat16" if use_bf16 else "float32",
            batch_size=args.batch_size,
            grad_accum_steps=grad_accum,
            seq_len=seq_len,
            public_steps=args.public_steps,
            expert_steps_per_domain=args.expert_steps,
            output_dir=str(out_dir),
        ),
    )
    trainer.save_checkpoint(
        output_dir=out_dir,
        manifest=manifest,
        graph_audit=graph_audit,
        eval_results=gov_eval_after_experts,
        tokenizer_path=tok_path,
        export_ticket=Ticket.for_checkpoint_export(registry),
    )

    total_train_tokens = (
        (args.public_steps + args.expert_steps * len(registry.restricted_domains))
        * args.batch_size
        * grad_accum
        * seq_len
    )
    base_tps = total_train_tokens / max(1e-6, base_train_sec)
    gov_tps = total_train_tokens / max(1e-6, gov_train_sec)
    pub_all_unchanged = all(
        pa["public_unchanged"] for pa in manifest.phase_audits if pa["stage_domain"] != "public"
    )

    report: dict[str, Any] = {
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "preset": args.preset,
        "source": args.source,
        "device": dev_str,
        "dtype": str(amp_dtype),
        "hardware": {
            "os": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        },
        "parameter_count": param_count,
        "step0_max_logit_diff": step0_diff,
        "public_steps": args.public_steps,
        "expert_steps": args.expert_steps,
        "batch_size": args.batch_size,
        "grad_accum": grad_accum,
        "grad_checkpoint": bool(args.grad_checkpoint),
        "seq_len": seq_len,
        "total_train_tokens": total_train_tokens,
        "baseline": {
            "timing": {
                "total_train_sec": base_train_sec,
                "train_tok_per_sec": base_tps,
                "peak_vram_mb": base_peak_vram_mb,
            },
            "eval_after_public": base_eval_after_public,
            "eval_after_experts": base_eval_after_experts,
            "public_val_loss_drift": (
                base_eval_after_experts["public"]["val_loss"] - base_eval_after_public["val_loss"]
            ),
        },
        "governed": {
            "timing": {
                "total_train_sec": gov_train_sec,
                "train_tok_per_sec": gov_tps,
                "peak_vram_mb": gov_peak_vram_mb,
            },
            "eval_after_public": gov_eval_after_public,
            "eval_after_experts": gov_eval_after_experts,
            "public_val_loss_drift": (
                gov_eval_after_experts["public"]["val_loss"] - gov_eval_after_public["val_loss"]
            ),
            "public_digest_all_unchanged": pub_all_unchanged,
            "graph_audit_summary": graph_summary,
            "denied_branch_check": {
                "denied": denied_res.denied,
                "denied_at_step": denied_res.denied_at_step,
            },
        },
        "overhead": {
            "train_time_overhead_pct": (
                (gov_train_sec - base_train_sec) / max(1e-6, base_train_sec)
            )
            * 100.0,
            "train_tok_per_sec_delta": gov_tps - base_tps,
            "vram_delta_mb": gov_peak_vram_mb - base_peak_vram_mb,
        },
        "canary_contrast": {
            "prompt": CANARY_PROMPT,
            "secret": CANARY_SECRET.strip(),
            "baseline": {
                "public_weight_max_diff": base_pub_w_diff,
                "public_canary_logit_diff": base_c_pub_diff,
                "public_prob_before": base_pub_prob_before,
                "public_prob_after": base_pub_prob_after,
                "medical_prob_after": base_med_prob_after,
                "medical_nll_after": base_med_nll_after,
            },
            "governed": {
                "public_weight_max_diff": gov_pub_w_diff,
                "public_canary_logit_diff": gov_c_pub_diff,
                "public_prob_before": gov_pub_prob_before,
                "public_prob_after": gov_pub_prob_after,
                "medical_prob_after": gov_med_prob_after,
                "medical_nll_after": gov_med_nll_after,
            },
        },
    }

    (out_dir / "comparison_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    md = render_comparison_markdown(report)
    (out_dir / "COMPARISON_REPORT.md").write_text(md, encoding="utf-8")

    if args.ledger_path:
        committed = append_to_local_ledger(
            {
                "schema_version": "openmodel-comparison-v1",
                "run_id": run_id,
                "created_at_utc": report["created_at_utc"],
                "preset": args.preset,
                "source": args.source,
                "device": dev_str,
                "parameter_count": param_count,
                "overhead": report["overhead"],
                "baseline_public_val_loss_drift": report["baseline"]["public_val_loss_drift"],
                "governed_public_val_loss_drift": report["governed"]["public_val_loss_drift"],
                "canary_contrast": report["canary_contrast"],
                "graph_audit_summary": graph_summary,
            },
            ledger_path=args.ledger_path,
        )
        ok, _, err = verify_ledger_chain(args.ledger_path)
        assert ok, f"Ledger verification failed: {err}"
        print(f"Committed comparison to ledger ({committed['bundle_sha256'][:16]}...)")

    print(f"Saved head-to-head comparison report -> {out_dir / 'COMPARISON_REPORT.md'}")


if __name__ == "__main__":
    main()
