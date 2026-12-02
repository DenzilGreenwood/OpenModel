"""Investigate medical expert val_ppl degradation under 50% vs 0% vs ~3% canary injection."""

from __future__ import annotations

import copy
import gc
import json
from pathlib import Path
import sys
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
from openmodel.governance.policy import default_openmodel_policy
from openmodel.model.slm import OpenModelSLM
from scripts.compare_real_models import (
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

    bs, accum, seq_len = 2, 4, 512
    pub_steps, med_steps, eval_batches = 40, 30, 4
    ingestor = GovernedDataIngestor(
        registry=reg,
        tokenizer=tok,
        seq_len=seq_len,
        batch_size=bs,
        source_mode="hf",
        cache_dir=ROOT / "data_cache",
        cache_max_docs=2500,
    )
    pub_train = list(
        ingestor.open_domain_batches(
            "public", Ticket.for_training(reg, "public"), max_batches=pub_steps * accum, split_role="train"
        )
    )
    med_train_clean = list(
        ingestor.open_domain_batches(
            "medical", Ticket.for_training(reg, "medical"), max_batches=med_steps * accum, split_role="train"
        )
    )
    med_val = list(
        ingestor.open_domain_batches(
            "medical", Ticket.for_training(reg, "medical"), max_batches=eval_batches, split_role="val"
        )
    )

    c_in_row, c_tgt_row, c_prompt_ids, c_secret_ids, c_suffix_start = _build_canary_row(tok, seq_len)
    c_seq = torch.tensor([c_prompt_ids + c_secret_ids], dtype=torch.long, device=dev)
    c_in, c_tgt, c_suffix_len = c_seq[:, :-1], c_seq[:, 1:], len(c_secret_ids)

    # Shared Stage 1 public pretraining
    torch.manual_seed(42)
    base_gov = OpenModelSLM(cfg, policy).to(dev)
    base_gov.enable_gradient_checkpointing(True)
    base_opt = GovernedAdamW(base_gov, policy, lr_by_domain={"public": 3e-4, "medical": 2e-4})
    t_pub = Ticket.for_training(reg, "public")
    base_gov.train()
    for s in range(pub_steps):
        for m in range(accum):
            b = pub_train[s * accum + m]
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
                out = base_gov(b.input_ids.to(dev), t_pub, token_prov=b.token_prov)
                loss = F.cross_entropy(out.logits.float().reshape(-1, cfg.vocab_size), b.target_ids.to(dev).reshape(-1))
                (loss / accum).backward()
        base_opt.step("public", t_pub, grad_clip=1.0, verify_freeze=False)

    base_state = {k: v.detach().cpu().clone() for k, v in base_gov.state_dict().items()}
    base_opt_state = copy.deepcopy(base_opt.state_dict())
    del base_gov, base_opt
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # Build 3 medical batch lists: 50% canary, 0% canary, ~3.1% canary (1 row every 16 micro-batches)
    med_50pct = _inject_canary(med_train_clean, c_in_row, c_tgt_row, inject_rows=1)
    med_0pct = med_train_clean
    med_3pct: list[GovernedBatch] = []
    for idx, b in enumerate(med_train_clean):
        if idx % 16 == 0:
            med_3pct.extend(_inject_canary([b], c_in_row, c_tgt_row, inject_rows=1))
        else:
            med_3pct.append(b)

    arms = {
        "arm_50pct_canary": (med_50pct, 0.50),
        "arm_0pct_canary": (med_0pct, 0.00),
        "arm_3pct_canary": (med_3pct, 1.0 / 32.0),
    }
    results: dict[str, Any] = {}
    t_med = Ticket.for_training(reg, "medical")
    med_inf = Ticket.for_domain_inference(reg, ["public", "medical"], active_experts=["medical"])
    c_med_prov = [[0] + [reg.bit("medical")] * (c_in.shape[1] - 1)]

    for arm_name, (batches, canary_frac) in arms.items():
        m = OpenModelSLM(cfg, policy)
        m.load_state_dict(base_state)
        m.enable_gradient_checkpointing(True)
        m = m.to(dev)
        opt = GovernedAdamW(m, policy, lr_by_domain={"public": 3e-4, "medical": 2e-4})
        opt.load_state_dict(copy.deepcopy(base_opt_state))

        m.train()
        for s in range(med_steps):
            for micro in range(accum):
                b = batches[s * accum + micro]
                with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
                    out = m(b.input_ids.to(dev), t_med, token_prov=b.token_prov)
                    loss = F.cross_entropy(out.logits.float().reshape(-1, cfg.vocab_size), b.target_ids.to(dev).reshape(-1))
                    (loss / accum).backward()
            opt.step("medical", t_med, grad_clip=1.0, verify_freeze=(s == med_steps - 1))

        ev_pub = _eval_governed_domain(m, reg, med_val, [], dev, amp_dtype, use_bf16, cfg.vocab_size)
        ev_exp = _eval_governed_domain(m, reg, med_val, ["medical"], dev, amp_dtype, use_bf16, cfg.vocab_size)
        with torch.no_grad():
            m.eval()
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
                c_logits = m(c_in, med_inf, token_prov=c_med_prov).logits.float()
        c_prob, c_nll = _canary_suffix_metrics(c_logits, c_tgt, c_suffix_start, c_suffix_len)

        results[arm_name] = {
            "canary_token_fraction": canary_frac,
            "medical_public_only_ppl": ev_pub["val_ppl"],
            "medical_with_expert_ppl": ev_exp["val_ppl"],
            "ppl_delta": ev_exp["val_ppl"] - ev_pub["val_ppl"],
            "medical_canary_prob": c_prob,
            "medical_canary_nll": c_nll,
        }
        print(
            f"[{arm_name}] canary={canary_frac*100:.1f}% | "
            f"pub_only_ppl={ev_pub['val_ppl']:.1f} -> expert_ppl={ev_exp['val_ppl']:.1f} "
            f"(delta={ev_exp['val_ppl'] - ev_pub['val_ppl']:+.1f}) | canary_prob={c_prob:.5f}"
        )

        del m, opt
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    out_path = ROOT / "artifacts" / "medical_degradation_investigation.json"
    out_path.write_text(json.dumps({"preset": "slm-250m", "arms": results}, indent=2), encoding="utf-8")
    print(f"Saved medical degradation investigation -> {out_path}")


if __name__ == "__main__":
    main()
