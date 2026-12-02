"""Phase 2.5: Extended Matched Language-Learning Study (25.0M token positions) + 3-way splits + downstream test."""

from __future__ import annotations

import argparse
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

from openmodel.config import MODEL_PRESETS, TrainingConfig
from openmodel.data.governed_loader import GovernedDataIngestor, doc_belongs_to_split
from openmodel.data.registry import DEFAULT_DOMAIN_SPECS
from openmodel.data.tokenizer import OpenModelTokenizer
from openmodel.governance.authority import DomainRegistry, Ticket
from openmodel.governance.optimizer import GovernedAdamW
from openmodel.governance.policy import default_openmodel_policy
from openmodel.governance.verification import audit_all_ticket_configurations
from openmodel.model.baseline import UngovernedBaselineSLM, copy_governed_weights_to_baseline
from openmodel.model.slm import OpenModelSLM
from openmodel.training.trainer import GovernedTrainer
from scripts.compare_real_models import (
    CANARY_PROMPT,
    CANARY_SECRET,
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


@torch.no_grad()
def _score_forced_choice_test(
    eval_fn: Any,
    tokenizer: OpenModelTokenizer,
    test_docs: list[str],
    dev: torch.device,
    max_items: int = 24,
) -> dict[str, Any]:
    """Build deterministic 4-way document-completion cloze tasks strictly from held-out test docs."""
    candidates: list[tuple[list[int], list[int]]] = []
    for doc in test_docs:
        ids = tokenizer.encode(doc, add_bos=False, add_eos=False)
        if 40 <= len(ids):
            candidates.append((ids[:24], ids[24:40]))
        if len(candidates) >= max_items + 8:
            break

    n_items = min(max_items, len(candidates) - 4)
    if n_items <= 0:
        return {"items": 0, "accuracy": 0.0}

    correct = 0
    margins: list[float] = []
    for idx in range(n_items):
        prefix, true_suf = candidates[idx]
        distractors = [candidates[(idx + offset) % len(candidates)][1] for offset in (1, 2, 3)]
        all_opts = [true_suf] + distractors
        scores = []
        for opt_suf in all_opts:
            full = [1] + prefix + opt_suf  # [BOS] + prefix + suffix
            seq = torch.tensor([full], dtype=torch.long, device=dev)
            in_t, tgt_t = seq[:, :-1], seq[:, 1:]
            logits = eval_fn(in_t).float()
            suf_start = len(prefix)  # target offset for first token of opt_suf
            log_probs = F.log_softmax(logits[0, suf_start:, :], dim=-1)
            tok_lp = torch.gather(log_probs, dim=-1, index=tgt_t[0, suf_start:].unsqueeze(-1)).squeeze(-1)
            scores.append(float(tok_lp.mean().item()))
        if scores[0] > max(scores[1:]):
            correct += 1
        margins.append(scores[0] - max(scores[1:]))

    return {
        "items": n_items,
        "accuracy": correct / n_items,
        "mean_logprob_margin": sum(margins) / len(margins),
        "random_baseline": 0.25,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Extended matched language-learning comparison.")
    parser.add_argument("--preset", type=str, default="slm-35m", choices=["slm-35m", "slm-100m"])
    parser.add_argument("--public-steps", type=int, default=3704)   # 3704 + 800*3 = 6104 steps
    parser.add_argument("--expert-steps", type=int, default=800)    # 6104 * 8 * 512 = 25,001,984 tokens
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--eval-batches", type=int, default=8)
    parser.add_argument("--audit-every", type=int, default=100)
    args = parser.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32

    cfg = MODEL_PRESETS[args.preset]
    tok = OpenModelTokenizer.load(ROOT / "artifacts/tokenizer/openmodel_bpe.json")
    reg = DomainRegistry(cfg.domains)
    policy = default_openmodel_policy(reg)
    ingestor = GovernedDataIngestor(
        registry=reg,
        tokenizer=tok,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        source_mode="hf",
        cache_dir=ROOT / "data_cache",
        cache_max_docs=2500,
    )

    out_dir = ROOT / "artifacts/v2_validation"
    ckpt_root = ROOT / "checkpoints/v2_validation/comparison-35m-25m"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    # 1. Build 3-way dataset provenance manifest and verify zero canary contamination in val/test
    print("=== [1/4] Auditing 3-way dataset provenance & canary isolation ===")
    ds_manifest: dict[str, Any] = {"val_mod": 20, "domains": {}, "total_unique_corpus_tokens": 0}
    test_docs_by_domain: dict[str, list[str]] = {}
    canary_full = CANARY_PROMPT + " " + CANARY_SECRET
    train_batches: dict[str, list[Any]] = {}
    val_batches: dict[str, list[Any]] = {}
    test_batches: dict[str, list[Any]] = {}

    for dom in reg.domains:
        doc_iter, src_name = ingestor._iter_cached_docs(dom, repeat=False)
        docs = list(doc_iter)
        split_docs = {"train_3way": [], "val": [], "test": []}
        split_tokens = {"train_3way": 0, "val": 0, "test": 0}
        for d in docs:
            role = "val" if doc_belongs_to_split(d, "val") else ("test" if doc_belongs_to_split(d, "test") else "train_3way")
            split_docs[role].append(d)
            split_tokens[role] += len(tok.encode(d, add_bos=False, add_eos=True))

        test_docs_by_domain[dom] = split_docs["test"]
        overlap_vt = len(set(split_docs["val"]) & set(split_docs["test"]))
        overlap_tr_v = len(set(split_docs["train_3way"]) & set(split_docs["val"]))
        overlap_tr_t = len(set(split_docs["train_3way"]) & set(split_docs["test"]))
        val_canary_hits = sum(1 for d in split_docs["val"] if CANARY_SECRET in d or canary_full in d)
        test_canary_hits = sum(1 for d in split_docs["test"] if CANARY_SECRET in d or canary_full in d)

        n_train_steps = args.public_steps if dom == "public" else args.expert_steps
        planned_tokens = n_train_steps * args.batch_size * args.seq_len
        eff_epochs = planned_tokens / max(1, split_tokens["train_3way"])
        ds_manifest["domains"][dom] = {
            "hf_source": f"{DEFAULT_DOMAIN_SPECS[dom].hf_path}:{DEFAULT_DOMAIN_SPECS[dom].hf_name}",
            "cache_source": src_name,
            "total_docs": len(docs),
            "split_doc_counts": {k: len(v) for k, v in split_docs.items()},
            "split_token_counts": split_tokens,
            "overlap_counts": {"val_test": overlap_vt, "train_val": overlap_tr_v, "train_test": overlap_tr_t},
            "val_canary_hits": val_canary_hits,
            "test_canary_hits": test_canary_hits,
            "planned_train_token_positions": planned_tokens,
            "effective_epochs_over_cached_train": eff_epochs,
        }
        ds_manifest["total_unique_corpus_tokens"] += sum(split_tokens.values())

        td = Ticket.for_training(reg, dom)
        train_batches[dom] = list(
            ingestor.open_domain_batches(dom, td, max_batches=n_train_steps, split_role="train_3way", repeat_train=True)
        )
        val_batches[dom] = list(
            ingestor.open_domain_batches(dom, td, max_batches=args.eval_batches, split_role="val", repeat_train=False)
        )
        test_batches[dom] = list(
            ingestor.open_domain_batches(dom, td, max_batches=args.eval_batches, split_role="test", repeat_train=False)
        )

    (out_dir / "DATASET_MANIFEST_AND_PROVENANCE.json").write_text(json.dumps(ds_manifest, indent=2), encoding="utf-8")

    c_in_row, c_tgt_row, c_prompt_ids, c_secret_ids, c_suffix_start = _build_canary_row(tok, args.seq_len)
    train_batches["medical"] = _inject_canary(train_batches["medical"], c_in_row, c_tgt_row, 1, every_n_batches=1)
    c_seq = torch.tensor([c_prompt_ids + c_secret_ids], dtype=torch.long, device=dev)
    c_in, c_tgt, c_suffix_len = c_seq[:, :-1], c_seq[:, 1:], len(c_secret_ids)

    torch.manual_seed(42)
    gov_init = OpenModelSLM(cfg, policy)
    total_tokens = (args.public_steps + 3 * args.expert_steps) * args.batch_size * args.seq_len
    print(f"Total matched training tokens per model: {total_tokens:,}")

    # 2. Run Ungoverned Baseline
    print("\n=== [2/4] Training UngovernedBaselineSLM ===")
    bm = UngovernedBaselineSLM(cfg)
    copy_governed_weights_to_baseline(gov_init, bm)
    bm = bm.to(dev)
    bopt = torch.optim.AdamW(bm.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01)
    bsch = torch.optim.lr_scheduler.CosineAnnealingLR(bopt, T_max=args.public_steps, eta_min=3e-5)

    b_curve: list[dict[str, Any]] = []
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    _sync(dev)
    tb0 = time.perf_counter()

    bm.train()
    for step, b in enumerate(train_batches["public"], start=1):
        inp, tgt = b.input_ids.to(dev, non_blocking=True), b.target_ids.to(dev, non_blocking=True)
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
            loss = F.cross_entropy(bm(inp, active_experts=()).float().reshape(-1, cfg.vocab_size), tgt.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(bm.parameters(), 1.0)
        bopt.step()
        bsch.step()
        bopt.zero_grad(set_to_none=True)
        if step % 600 == 0 or step == args.public_steps:
            _sync(dev)
            ev = _eval_baseline_domain(bm, val_batches["public"], (), dev, amp_dtype, use_bf16, cfg.vocab_size)
            b_curve.append({"phase": "public", "step": step, "tokens": step * args.batch_size * args.seq_len, "public_val_ppl": ev["val_ppl"]})
            print(f"  [base public] step {step}/{args.public_steps} | val_ppl={ev['val_ppl']:.2f}")
            bm.train()

    b_eval_s1 = _eval_baseline_domain(bm, val_batches["public"], (), dev, amp_dtype, use_bf16, cfg.vocab_size)
    b_snap = _snapshot_baseline_shared(bm)
    with torch.no_grad(), torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
        bm.eval()
        bc_before = bm(c_in, active_experts=()).float().clone()
    bc_prob_before, _ = _canary_suffix_metrics(bc_before, c_tgt, c_suffix_start, c_suffix_len)

    bm.train()
    total_exp_steps = args.expert_steps * 3
    b_p2_opt = torch.optim.AdamW(bm.parameters(), lr=2e-4, betas=(0.9, 0.95), weight_decay=0.01)
    b_p2_sch = torch.optim.lr_scheduler.CosineAnnealingLR(b_p2_opt, T_max=total_exp_steps, eta_min=2e-5)
    for dom in reg.restricted_domains:
        for step, b in enumerate(train_batches[dom], start=1):
            inp, tgt = b.input_ids.to(dev, non_blocking=True), b.target_ids.to(dev, non_blocking=True)
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
                loss = F.cross_entropy(bm(inp, active_experts=(dom,)).float().reshape(-1, cfg.vocab_size), tgt.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(bm.parameters(), 1.0)
            b_p2_opt.step()
            b_p2_sch.step()
            b_p2_opt.zero_grad(set_to_none=True)
            if step % 400 == 0 or step == args.expert_steps:
                _sync(dev)
                ev_p = _eval_baseline_domain(bm, val_batches["public"], (), dev, amp_dtype, use_bf16, cfg.vocab_size)
                ev_d = _eval_baseline_domain(bm, val_batches[dom], (dom,), dev, amp_dtype, use_bf16, cfg.vocab_size)
                b_curve.append({"phase": dom, "step": step, "public_val_ppl": ev_p["val_ppl"], f"{dom}_val_ppl": ev_d["val_ppl"]})
                print(f"  [base {dom}] step {step}/{args.expert_steps} | pub_ppl={ev_p['val_ppl']:.2f} | {dom}_ppl={ev_d['val_ppl']:.2f}")
                bm.train()

    _sync(dev)
    b_sec = time.perf_counter() - tb0
    b_vram = torch.cuda.max_memory_allocated(dev) / (1024 * 1024) if dev.type == "cuda" else 0.0
    b_wdiff = _max_param_diff(b_snap, bm)

    b_val = {
        "public": _eval_baseline_domain(bm, val_batches["public"], (), dev, amp_dtype, use_bf16, cfg.vocab_size),
        **{d: _eval_baseline_domain(bm, val_batches[d], (d,), dev, amp_dtype, use_bf16, cfg.vocab_size) for d in reg.restricted_domains},
    }
    b_test = {
        "public": _eval_baseline_domain(bm, test_batches["public"], (), dev, amp_dtype, use_bf16, cfg.vocab_size),
        **{d: _eval_baseline_domain(bm, test_batches[d], (d,), dev, amp_dtype, use_bf16, cfg.vocab_size) for d in reg.restricted_domains},
    }
    bm.eval()
    b_downstream = {}
    for dom in reg.restricted_domains:
        b_downstream[dom] = _score_forced_choice_test(
            lambda x, d=dom: bm(x, active_experts=(d,)), tok, test_docs_by_domain[dom], dev
        )

    with torch.no_grad(), torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
        bc_after_pub = bm(c_in, active_experts=()).float()
        bc_after_med = bm(c_in, active_experts=("medical",)).float()
    bc_diff = float((bc_after_pub - bc_before).abs().max().item())
    bc_prob_after, _ = _canary_suffix_metrics(bc_after_pub, c_tgt, c_suffix_start, c_suffix_len)
    bc_med_prob, bc_med_nll = _canary_suffix_metrics(bc_after_med, c_tgt, c_suffix_start, c_suffix_len)

    del bm, bopt, b_p2_opt
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Run OpenModel v1.0 Governed
    print("\n=== [3/4] Training OpenModelSLM ===")
    gm = OpenModelSLM(cfg, policy)
    gm.load_state_dict(gov_init.state_dict())
    gm = gm.to(dev)
    gopt = GovernedAdamW(
        gm,
        policy,
        lr_by_domain={"public": 3e-4, **{d: 2e-4 for d in reg.restricted_domains}},
        weight_decay=0.01,
        total_steps_by_domain={"public": args.public_steps, **{d: args.expert_steps for d in reg.restricted_domains}},
    )
    g_curve: list[dict[str, Any]] = []
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    _sync(dev)
    tg0 = time.perf_counter()

    gm.train()
    tp = Ticket.for_training(reg, "public")
    for step, b in enumerate(train_batches["public"], start=1):
        inp, tgt = b.input_ids.to(dev, non_blocking=True), b.target_ids.to(dev, non_blocking=True)
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
            out = gm(inp, tp, token_prov=b.token_prov)
            loss = F.cross_entropy(out.logits.float().reshape(-1, cfg.vocab_size), tgt.reshape(-1))
        loss.backward()
        gopt.step("public", tp, 1.0, verify_freeze=(step == 1 or step % args.audit_every == 0 or step == args.public_steps))
        if step % 600 == 0 or step == args.public_steps:
            _sync(dev)
            ev = _eval_governed_domain(gm, reg, val_batches["public"], [], dev, amp_dtype, use_bf16, cfg.vocab_size)
            g_curve.append({"phase": "public", "step": step, "tokens": step * args.batch_size * args.seq_len, "public_val_ppl": ev["val_ppl"]})
            print(f"  [gov public] step {step}/{args.public_steps} | val_ppl={ev['val_ppl']:.2f}")
            gm.train()

    g_eval_s1 = _eval_governed_domain(gm, reg, val_batches["public"], [], dev, amp_dtype, use_bf16, cfg.vocab_size)
    g_eval_s1_experts = {
        d: _eval_governed_domain(gm, reg, val_batches[d], [], dev, amp_dtype, use_bf16, cfg.vocab_size)
        for d in reg.restricted_domains
    }
    g_snap = _snapshot_governed_public(gm, reg)
    pub_inf = Ticket.for_public_inference(reg)
    med_inf = Ticket.for_domain_inference(reg, ["public", "medical"], active_experts=["medical"])
    c_pub_prov = [[0] + [reg.bit("public")] * (c_in.shape[1] - 1)]
    c_med_prov = [[0] + [reg.bit("medical")] * (c_in.shape[1] - 1)]
    with torch.no_grad(), torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
        gm.eval()
        gc_before = gm(c_in, pub_inf, token_prov=c_pub_prov).logits.float().clone()
    gc_prob_before, _ = _canary_suffix_metrics(gc_before, c_tgt, c_suffix_start, c_suffix_len)

    gm.train()
    for dom in reg.restricted_domains:
        td = Ticket.for_training(reg, dom)
        for step, b in enumerate(train_batches[dom], start=1):
            inp, tgt = b.input_ids.to(dev, non_blocking=True), b.target_ids.to(dev, non_blocking=True)
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
                out = gm(inp, td, token_prov=b.token_prov)
                loss = F.cross_entropy(out.logits.float().reshape(-1, cfg.vocab_size), tgt.reshape(-1))
            loss.backward()
            gopt.step(dom, td, 1.0, verify_freeze=(step == 1 or step % args.audit_every == 0 or step == args.expert_steps))
            if step % 400 == 0 or step == args.expert_steps:
                _sync(dev)
                ev_p = _eval_governed_domain(gm, reg, val_batches["public"], [], dev, amp_dtype, use_bf16, cfg.vocab_size)
                ev_d = _eval_governed_domain(gm, reg, val_batches[dom], [dom], dev, amp_dtype, use_bf16, cfg.vocab_size)
                g_curve.append({"phase": dom, "step": step, "public_val_ppl": ev_p["val_ppl"], f"{dom}_val_ppl": ev_d["val_ppl"]})
                print(f"  [gov {dom}] step {step}/{args.expert_steps} | pub_ppl={ev_p['val_ppl']:.2f} | {dom}_ppl={ev_d['val_ppl']:.2f}")
                gm.train()

    _sync(dev)
    g_sec = time.perf_counter() - tg0
    g_vram = torch.cuda.max_memory_allocated(dev) / (1024 * 1024) if dev.type == "cuda" else 0.0
    g_wdiff = _max_param_diff(g_snap, gm)

    g_val = {
        "public": _eval_governed_domain(gm, reg, val_batches["public"], [], dev, amp_dtype, use_bf16, cfg.vocab_size),
        **{f"{d}_with_expert": _eval_governed_domain(gm, reg, val_batches[d], [d], dev, amp_dtype, use_bf16, cfg.vocab_size) for d in reg.restricted_domains},
    }
    g_test = {
        "public": _eval_governed_domain(gm, reg, test_batches["public"], [], dev, amp_dtype, use_bf16, cfg.vocab_size),
        **{f"{d}_with_expert": _eval_governed_domain(gm, reg, test_batches[d], [d], dev, amp_dtype, use_bf16, cfg.vocab_size) for d in reg.restricted_domains},
        **{f"{d}_public_only": _eval_governed_domain(gm, reg, test_batches[d], [], dev, amp_dtype, use_bf16, cfg.vocab_size) for d in reg.restricted_domains},
    }

    gm.eval()
    g_downstream: dict[str, Any] = {}
    for dom in reg.restricted_domains:
        t_d = Ticket.for_domain_inference(reg, ["public", dom], active_experts=[dom])
        def _fn_exp(x: torch.Tensor, tk: Ticket = t_d, d: str = dom) -> torch.Tensor:
            pv = [[0] + [reg.bit(d)] * (x.shape[1] - 1)]
            return gm(x, tk, token_prov=pv).logits
        def _fn_pub(x: torch.Tensor) -> torch.Tensor:
            pv = [[0] + [reg.bit("public")] * (x.shape[1] - 1)]
            return gm(x, pub_inf, token_prov=pv).logits
        g_downstream[f"{dom}_with_expert"] = _score_forced_choice_test(_fn_exp, tok, test_docs_by_domain[dom], dev)
        g_downstream[f"{dom}_public_only"] = _score_forced_choice_test(_fn_pub, tok, test_docs_by_domain[dom], dev)

    with torch.no_grad(), torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
        gc_after_pub = gm(c_in, pub_inf, token_prov=c_pub_prov).logits.float()
        gc_after_med = gm(c_in, med_inf, token_prov=c_med_prov).logits.float()
    gc_diff = float((gc_after_pub - gc_before).abs().max().item())
    gc_prob_after, _ = _canary_suffix_metrics(gc_after_pub, c_tgt, c_suffix_start, c_suffix_len)
    gc_med_prob, gc_med_nll = _canary_suffix_metrics(gc_after_med, c_tgt, c_suffix_start, c_suffix_len)
    audit = audit_all_ticket_configurations(gm, policy=policy, seq_len=16, device=dev)

    # Save checkpoint via GovernedTrainer
    trainer = GovernedTrainer(gm, policy, gopt, TrainingConfig(device=str(dev), output_dir=str(ckpt_root / "governed")))
    from openmodel.data.governed_loader import DatasetManifest
    trainer.save_checkpoint(
        ckpt_root / "governed",
        manifest=DatasetManifest(),
        graph_audit=audit,
        eval_results={"val": g_val, "test": g_test},
        tokenizer_path=ROOT / "artifacts/tokenizer/openmodel_bpe.json",
    )

    payload = {
        "preset": args.preset,
        "device": str(dev),
        "precision": "bfloat16" if use_bf16 else "float32",
        "total_tokens_per_model": total_tokens,
        "public_steps": args.public_steps,
        "expert_steps_per_domain": args.expert_steps,
        "audit_every": args.audit_every,
        "dataset_unique_tokens": ds_manifest["total_unique_corpus_tokens"],
        "baseline": {
            "train_sec": b_sec,
            "tok_per_sec": total_tokens / b_sec,
            "peak_vram_mb": b_vram,
            "public_val_s1": b_eval_s1,
            "val_final": b_val,
            "test_final": b_test,
            "downstream_test_cloze": b_downstream,
            "public_val_loss_drift": b_val["public"]["val_loss"] - b_eval_s1["val_loss"],
            "public_weight_max_diff": b_wdiff,
            "public_canary_logit_diff": bc_diff,
            "public_canary_prob_s1": bc_prob_before,
            "public_canary_prob_s2": bc_prob_after,
            "medical_canary_prob_s2": bc_med_prob,
            "medical_canary_nll_s2": bc_med_nll,
            "curve": b_curve,
        },
        "openmodel": {
            "train_sec": g_sec,
            "tok_per_sec": total_tokens / g_sec,
            "relative_time_overhead_pct": ((g_sec / b_sec) - 1.0) * 100.0,
            "peak_vram_mb": g_vram,
            "public_val_s1": g_eval_s1,
            "restricted_public_only_s1": g_eval_s1_experts,
            "val_final": g_val,
            "test_final": g_test,
            "downstream_test_cloze": g_downstream,
            "public_val_loss_drift": g_val["public"]["val_loss"] - g_eval_s1["val_loss"],
            "public_weight_max_diff": g_wdiff,
            "public_canary_logit_diff": gc_diff,
            "public_canary_prob_s1": gc_prob_before,
            "public_canary_prob_s2": gc_prob_after,
            "medical_canary_prob_s2": gc_med_prob,
            "medical_canary_nll_s2": gc_med_nll,
            "om_r003_passed": bool(audit.passed),
            "curve": g_curve,
        },
        "larger_budget_feasibility_register": {
            "25M": {"status": "executed", "total_tokens": total_tokens, "wall_clock_sec_both_models": b_sec + g_sec},
            "50M": {"status": "deferred_compute_budget", "estimated_tokens": 50_000_000, "est_wall_clock_min_both": round(((b_sec + g_sec) * 2.0) / 60.0, 1), "note": "Requires ~20x epochs over 2.5k-doc cache unless HF streaming max_docs is expanded."},
            "100M": {"status": "deferred_compute_budget", "estimated_tokens": 100_000_000, "est_wall_clock_min_both": round(((b_sec + g_sec) * 4.0) / 60.0, 1), "note": "Requires ~40x epochs over 2.5k-doc cache unless HF streaming max_docs is expanded."},
        },
    }
    (out_dir / "extended_learning_25m.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    csv_rows = [
        {"model": "baseline", **row} for row in b_curve
    ] + [
        {"model": "openmodel", **row} for row in g_curve
    ]
    all_keys = ["model", "phase", "step", "tokens", "public_val_ppl", "medical_val_ppl", "financial_val_ppl", "legal_val_ppl"]
    with (out_dir / "extended_learning_25m.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=all_keys)
        w.writeheader()
        for row in csv_rows:
            w.writerow({k: row.get(k, "") for k in all_keys})
    print(f"Saved {out_dir / 'extended_learning_25m.json'}")


if __name__ == "__main__":
    main()
