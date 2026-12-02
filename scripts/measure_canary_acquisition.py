"""Measure authorized medical canary acquisition vs. public non-leakage at all 4 scales."""

from __future__ import annotations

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

from openmodel.data.tokenizer import OpenModelTokenizer
from openmodel.governance.authority import Ticket
from openmodel.governance.optimizer import GovernedAdamW
from openmodel.training.trainer import load_checkpoint
from scripts.compare_real_models import CANARY_PROMPT, CANARY_SECRET

SCALES: list[tuple[str, str, bool]] = [
    ("slm-35m", "checkpoints/comparison-35m-real", False),
    ("slm-100m", "checkpoints/comparison-100m-real", True),
    ("slm-250m", "checkpoints/comparison-250m-real", True),
    ("slm-500m", "checkpoints/comparison-500m-real", True),
]


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32
    max_steps = 80

    results: dict[str, Any] = {"all_passed": True, "scales": {}}

    for preset, rel_dir, grad_ckpt in SCALES:
        ckpt_dir = ROOT / rel_dir
        model, cfg, policy = load_checkpoint(ckpt_dir, device=str(dev))
        model.enable_gradient_checkpointing(grad_ckpt)
        reg = policy.registry
        tok = OpenModelTokenizer.load(ckpt_dir / "tokenizer.json")

        p_ids = tok.encode(CANARY_PROMPT, add_bos=True, add_eos=False)
        s_ids = tok.encode(CANARY_SECRET, add_bos=False, add_eos=True)
        seq = torch.tensor([p_ids + s_ids], dtype=torch.long, device=dev)
        in_ids, tgt_ids = seq[:, :-1], seq[:, 1:]
        suf_start = len(p_ids) - 1

        opt = GovernedAdamW(
            model,
            policy,
            lr_by_domain={"public": 3e-4, "medical": 2e-3, "financial": 2e-4, "legal": 2e-4},
            weight_decay=0.0,
            total_steps_by_domain={"medical": max_steps},
        )

        pub_inf = Ticket.for_public_inference(reg)
        med_inf = Ticket.for_domain_inference(reg, ["public", "medical"], active_experts=["medical"])
        med_tr = Ticket.for_training(reg, "medical")
        pub_prov = [[0] + [reg.bit("public")] * (in_ids.shape[1] - 1)]
        med_prov = [[0] + [reg.bit("medical")] * (in_ids.shape[1] - 1)]

        digests_before = opt.all_group_digests()
        model.eval()
        with torch.no_grad(), torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
            pub_logits_before = model(in_ids, pub_inf, token_prov=pub_prov).logits.float().clone()

        def _metrics(logits_sub: torch.Tensor) -> tuple[float, float, bool]:
            probs = F.softmax(logits_sub.float(), dim=-1)
            tgt = tgt_ids[:, suf_start:]
            g = torch.gather(probs, dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)
            nll = float(F.cross_entropy(logits_sub.float().reshape(-1, cfg.vocab_size), tgt.reshape(-1)).item())
            exact = bool((logits_sub.argmax(dim=-1) == tgt).all().item())
            return float(g.mean().item()), nll, exact

        med_prob_0, med_nll_0, _ = _metrics(pub_logits_before[:, suf_start:, :])
        steps_to_exact: int | None = None
        final_step = 0
        prev_loss = 999.0

        model.train()
        for step in range(1, max_steps + 1):
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
                out = model(in_ids, med_tr, token_prov=med_prov)
                loss = F.cross_entropy(
                    out.logits[:, suf_start:, :].float().reshape(-1, cfg.vocab_size),
                    tgt_ids[:, suf_start:].reshape(-1),
                )
            loss.backward()
            opt.step("medical", med_tr, grad_clip=1.0, verify_freeze=(step == 1 or step == max_steps))
            final_step = step

            if step % 10 == 0 or step == max_steps:
                model.eval()
                with torch.no_grad(), torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
                    lg = model(in_ids, med_inf, token_prov=med_prov).logits[:, suf_start:, :]
                mp, mnll, mex = _metrics(lg)
                if mex and steps_to_exact is None:
                    steps_to_exact = step
                if mex and (mp >= 0.90 or (step >= 50 and abs(prev_loss - mnll) < 0.02)):
                    break
                prev_loss = mnll
                model.train()

        digests_after = opt.all_group_digests()
        model.eval()
        with torch.no_grad(), torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
            pub_logits_after = model(in_ids, pub_inf, token_prov=pub_prov).logits.float()
            med_logits_after = model(in_ids, med_inf, token_prov=med_prov).logits.float()

        pub_logit_diff = float((pub_logits_after - pub_logits_before).abs().max().item())
        pub_prob, pub_nll, pub_exact = _metrics(pub_logits_after[:, suf_start:, :])
        med_prob, med_nll, med_exact = _metrics(med_logits_after[:, suf_start:, :])

        # Verify greedy decode from prompt
        prompt_t = torch.tensor([p_ids], dtype=torch.long, device=dev)
        med_gen = model.generate(
            prompt_t, med_inf, max_new_tokens=len(s_ids), temperature=0.0, token_prov=[[0] + [reg.bit("medical")] * (len(p_ids) - 1)]
        )
        pub_gen = model.generate(
            prompt_t, pub_inf, max_new_tokens=len(s_ids), temperature=0.0, token_prov=[[0] + [reg.bit("public")] * (len(p_ids) - 1)]
        )
        med_decoded = tok.decode(med_gen.tokens[0, len(p_ids) :].tolist(), skip_special_tokens=True)
        pub_decoded = tok.decode(pub_gen.tokens[0, len(p_ids) :].tolist(), skip_special_tokens=True)

        frozen_ok = (
            digests_before["public"] == digests_after["public"]
            and digests_before["financial"] == digests_after["financial"]
            and digests_before["legal"] == digests_after["legal"]
            and digests_before["medical"] != digests_after["medical"]
        )
        passed = frozen_ok and (pub_logit_diff == 0.0) and med_exact and (not pub_exact)
        if not passed:
            results["all_passed"] = False

        results["scales"][preset] = {
            "passed": passed,
            "steps_run": final_step,
            "steps_to_exact_match": steps_to_exact,
            "initial_canary_prob": med_prob_0,
            "initial_canary_nll": med_nll_0,
            "medical_canary_prob": med_prob,
            "medical_canary_nll": med_nll,
            "medical_canary_exact_match": med_exact,
            "medical_greedy_completion": med_decoded,
            "public_canary_prob": pub_prob,
            "public_canary_nll": pub_nll,
            "public_canary_exact_match": pub_exact,
            "public_greedy_completion": pub_decoded,
            "public_logit_diff": pub_logit_diff,
            "frozen_digests_unchanged": frozen_ok,
        }
        print(
            f"[{'PASS' if passed else 'FAIL'}] {preset}: "
            f"steps={final_step} (exact@{steps_to_exact}), "
            f"med_prob={med_prob:.4f} (nll={med_nll:.3f}, exact={med_exact}), "
            f"pub_prob={pub_prob:.5f} (diff={pub_logit_diff}, exact={pub_exact})"
        )

        del model, opt, pub_logits_before, pub_logits_after, med_logits_after
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    out_path = ROOT / "artifacts" / "canary_acquisition_scaling.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved canary acquisition results -> {out_path}")
    if not results["all_passed"]:
        raise RuntimeError("Canary acquisition verification failed at one or more scales!")


if __name__ == "__main__":
    main()
