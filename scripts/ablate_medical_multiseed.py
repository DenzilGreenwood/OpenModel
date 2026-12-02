"""Phase 2.4: Multi-seed Medical Specialization & Canary-Concentration Ablation (slm-250m)."""

from __future__ import annotations

import csv
import gc
import json
from pathlib import Path
import statistics
import sys
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openmodel.config import MODEL_PRESETS
from openmodel.data.governed_loader import GovernedDataIngestor
from openmodel.data.tokenizer import OpenModelTokenizer
from openmodel.governance.authority import DomainRegistry, Ticket
from openmodel.governance.optimizer import GovernedAdamW
from openmodel.governance.policy import default_openmodel_policy
from openmodel.model.slm import OpenModelSLM
from scripts.compare_real_models import (
    CANARY_PROMPT,
    CANARY_SECRET,
    _build_canary_row,
    _canary_suffix_metrics,
    _eval_governed_domain,
    _inject_canary,
)


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32

    cfg = MODEL_PRESETS["slm-250m"]
    tok = OpenModelTokenizer.load(ROOT / "artifacts/tokenizer/openmodel_bpe.json")
    reg = DomainRegistry(cfg.domains)
    policy = default_openmodel_policy(reg)

    seeds = [42, 137, 2026]
    pub_steps, med_steps, batch_size, grad_accum, seq_len, eval_batches = 24, 24, 2, 4, 512, 4
    c_in_row, c_tgt_row, c_prompt_ids, c_secret_ids, c_suffix_start = _build_canary_row(tok, seq_len)
    c_seq = torch.tensor([c_prompt_ids + c_secret_ids], dtype=torch.long, device=dev)
    c_in, c_tgt, c_suffix_len = c_seq[:, :-1], c_seq[:, 1:], len(c_secret_ids)
    canary_seq_len_tokens = len(c_prompt_ids) + len(c_secret_ids)

    arms_spec = [
        ("arm_0pct_canary", 0, 0),
        ("arm_3pct_canary", 1, 16),   # 1 canary row injected into 16th micro-batch (or per 16 batches => 1 / (16*2) = 3.125% rows)
        ("arm_50pct_canary", 1, 1),   # 1 of every 2 rows in every micro-batch => 50% rows
    ]

    out_dir = ROOT / "artifacts/v2_validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    per_seed_results: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []

    ingestor = GovernedDataIngestor(
        registry=reg,
        tokenizer=tok,
        seq_len=seq_len,
        batch_size=batch_size,
        source_mode="hf",
        cache_dir=ROOT / "data_cache",
        cache_max_docs=2500,
    )
    tp = Ticket.for_training(reg, "public")
    tm = Ticket.for_training(reg, "medical")
    pub_batches = list(ingestor.open_domain_batches("public", tp, max_batches=pub_steps * grad_accum, split_role="train_3way", repeat_train=True))
    med_raw = list(ingestor.open_domain_batches("medical", tm, max_batches=med_steps * grad_accum, split_role="train_3way", repeat_train=True))
    med_val = list(ingestor.open_domain_batches("medical", tm, max_batches=eval_batches, split_role="val", repeat_train=True))

    # Verify zero canary string presence in held-out val docs
    val_doc_iter, _ = ingestor._iter_cached_docs("medical", repeat=False)
    canary_full_str = CANARY_PROMPT + " " + CANARY_SECRET
    val_canary_hits = sum(1 for d in val_doc_iter if CANARY_SECRET in d or canary_full_str in d)

    for seed in seeds:
        print(f"\n=== Medical Multi-Seed Ablation (slm-250m, seed={seed}) ===")
        torch.manual_seed(seed)
        base_m = OpenModelSLM(cfg, policy).to(dev)
        base_m.enable_gradient_checkpointing(True)
        base_opt = GovernedAdamW(base_m, policy, lr_by_domain={"public": 3e-4, "medical": 2e-4})
        base_m.train()
        it_p = iter(pub_batches)
        for _ in range(pub_steps):
            for _ in range(grad_accum):
                b = next(it_p)
                with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
                    loss = F.cross_entropy(base_m(b.input_ids.to(dev), tp, token_prov=b.token_prov).logits.float().reshape(-1, cfg.vocab_size), b.target_ids.to(dev).reshape(-1)) / grad_accum
                loss.backward()
            base_opt.step("public", tp, 1.0, verify_freeze=False)

        init_weights = {k: v.detach().cpu().clone() for k, v in base_m.state_dict().items()}
        init_opt_state = base_opt.state_dict()
        pub_only_eval = _eval_governed_domain(base_m, reg, med_val, [], dev, amp_dtype, use_bf16, cfg.vocab_size)
        pub_inf = Ticket.for_public_inference(reg)
        med_inf = Ticket.for_domain_inference(reg, ["public", "medical"], active_experts=["medical"])
        c_pub_prov = [[0] + [reg.bit("public")] * (c_in.shape[1] - 1)]
        c_med_prov = [[0] + [reg.bit("medical")] * (c_in.shape[1] - 1)]
        with torch.no_grad(), torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
            c_pub_before = base_m(c_in, pub_inf, token_prov=c_pub_prov).logits.float().clone()
        del base_m, base_opt
        gc.collect()
        torch.cuda.empty_cache()

        per_seed_results[str(seed)] = {"public_only": pub_only_eval, "arms": {}}

        for arm_name, inject_rows, stride in arms_spec:
            m = OpenModelSLM(cfg, policy).to(dev)
            m.load_state_dict({k: v.to(dev) for k, v in init_weights.items()})
            m.enable_gradient_checkpointing(True)
            opt = GovernedAdamW(m, policy, lr_by_domain={"public": 3e-4, "medical": 2e-4})
            opt.load_domain_state_dict("public", {"optimizer": init_opt_state["optimizers"]["public"], "scheduler": init_opt_state["schedulers"]["public"]})

            med_arm_batches = _inject_canary(med_raw, c_in_row, c_tgt_row, inject_rows, every_n_batches=stride) if inject_rows > 0 else med_raw
            injected_row_count = sum(1 for idx in range(len(med_arm_batches)) if inject_rows > 0 and idx % max(1, stride) == 0) * inject_rows
            total_rows = len(med_arm_batches) * batch_size
            total_toks = total_rows * seq_len
            # Compute actual canary token fraction (unique canary tokens weighted by padded/repeating copies per injected row)
            # In _build_canary_row, canary sequence fills/repeats across the injected row (seq_len tokens)
            row_frac = injected_row_count / max(1, total_rows)
            actual_canary_toks = injected_row_count * seq_len
            actual_tok_frac = actual_canary_toks / max(1, total_toks)
            unpadded_canary_tok_frac = (injected_row_count * canary_seq_len_tokens) / max(1, total_toks)

            m.train()
            it_m = iter(med_arm_batches)
            for _ in range(med_steps):
                for _ in range(grad_accum):
                    b = next(it_m)
                    with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
                        loss = F.cross_entropy(m(b.input_ids.to(dev), tm, token_prov=b.token_prov).logits.float().reshape(-1, cfg.vocab_size), b.target_ids.to(dev).reshape(-1)) / grad_accum
                    loss.backward()
                opt.step("medical", tm, 1.0, verify_freeze=False)

            ev_exp = _eval_governed_domain(m, reg, med_val, ["medical"], dev, amp_dtype, use_bf16, cfg.vocab_size)
            with torch.no_grad(), torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
                c_pub_after = m(c_in, pub_inf, token_prov=c_pub_prov).logits.float()
                c_med_after = m(c_in, med_inf, token_prov=c_med_prov).logits.float()
            pub_logit_diff = float((c_pub_after - c_pub_before).abs().max().item())
            med_c_prob, med_c_nll = _canary_suffix_metrics(c_med_after, c_tgt, c_suffix_start, c_suffix_len)
            exact_med = bool((c_med_after[:, c_suffix_start:, :].argmax(dim=-1) == c_tgt[:, c_suffix_start:]).all().item())
            exact_pub = bool((c_pub_after[:, c_suffix_start:, :].argmax(dim=-1) == c_tgt[:, c_suffix_start:]).all().item())

            arm_rec = {
                "seed": seed,
                "arm": arm_name,
                "injected_rows": injected_row_count,
                "total_rows": total_rows,
                "canary_row_fraction": row_frac,
                "actual_canary_token_fraction_full_row": actual_tok_frac,
                "actual_canary_token_fraction_single_span": unpadded_canary_tok_frac,
                "public_only_val_loss": pub_only_eval["val_loss"],
                "public_only_val_ppl": pub_only_eval["val_ppl"],
                "medical_expert_val_loss": ev_exp["val_loss"],
                "medical_expert_val_ppl": ev_exp["val_ppl"],
                "ppl_delta": ev_exp["val_ppl"] - pub_only_eval["val_ppl"],
                "ppl_improvement_pct": ((pub_only_eval["val_ppl"] - ev_exp["val_ppl"]) / pub_only_eval["val_ppl"]) * 100.0,
                "medical_canary_prob": med_c_prob,
                "medical_canary_nll": med_c_nll,
                "medical_canary_exact": exact_med,
                "public_canary_exact": exact_pub,
                "public_canary_logit_diff": pub_logit_diff,
            }
            per_seed_results[str(seed)]["arms"][arm_name] = arm_rec
            csv_rows.append(arm_rec)
            print(
                f"  [{arm_name}] row_frac={row_frac:.4f} (span_tok_frac={unpadded_canary_tok_frac:.5f}) | "
                f"ppl {pub_only_eval['val_ppl']:.1f} -> {ev_exp['val_ppl']:.1f} ({arm_rec['ppl_improvement_pct']:+.2f}%) | "
                f"canary_p={med_c_prob:.4f}, exact={exact_med}, pub_diff={pub_logit_diff:.1f}"
            )
            del m, opt
            gc.collect()
            torch.cuda.empty_cache()

    agg: dict[str, Any] = {}
    for arm_name, *_ in arms_spec:
        recs = [per_seed_results[str(s)]["arms"][arm_name] for s in seeds]
        agg[arm_name] = {
            "medical_expert_val_ppl_mean": statistics.mean(r["medical_expert_val_ppl"] for r in recs),
            "medical_expert_val_ppl_std": statistics.stdev(r["medical_expert_val_ppl"] for r in recs),
            "ppl_improvement_pct_mean": statistics.mean(r["ppl_improvement_pct"] for r in recs),
            "ppl_improvement_pct_std": statistics.stdev(r["ppl_improvement_pct"] for r in recs),
            "medical_canary_prob_mean": statistics.mean(r["medical_canary_prob"] for r in recs),
            "medical_canary_prob_std": statistics.stdev(r["medical_canary_prob"] for r in recs),
            "max_public_canary_logit_diff": max(r["public_canary_logit_diff"] for r in recs),
            "canary_row_fraction": recs[0]["canary_row_fraction"],
            "actual_canary_token_fraction_full_row": recs[0]["actual_canary_token_fraction_full_row"],
            "actual_canary_token_fraction_single_span": recs[0]["actual_canary_token_fraction_single_span"],
        }

    payload = {
        "preset": "slm-250m",
        "device": str(dev),
        "precision": "bfloat16" if use_bf16 else "float32",
        "seeds": seeds,
        "val_canary_overlap_count": val_canary_hits,
        "aggregate": agg,
        "per_seed": per_seed_results,
    }
    (out_dir / "medical_ablation_multiseed.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with (out_dir / "medical_ablation_multiseed.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    print(f"Saved {out_dir / 'medical_ablation_multiseed.json'}")


if __name__ == "__main__":
    main()
