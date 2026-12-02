"""Phase 1.4: Softmax Margin, Competing Logit, and Embedding Norm Analysis across 4 scales."""

from __future__ import annotations

import csv
import gc
import json
import math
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

SCALES: list[tuple[str, str, str, bool, int]] = [
    ("slm-35m", "checkpoints/comparison-35m-real", "checkpoints/scaling-study/slm-35m/governed", False, 50),
    ("slm-100m", "checkpoints/comparison-100m-real", "checkpoints/scaling-study/slm-100m/governed", True, 40),
    ("slm-250m", "checkpoints/comparison-250m-real", "checkpoints/scaling-study/slm-250m/governed", True, 20),
    ("slm-500m", "checkpoints/comparison-500m-real", "checkpoints/scaling-study/slm-500m/governed", True, 20),
]


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32

    out_dir = ROOT / "artifacts/v2_validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"device": str(dev), "scales": {}}
    csv_rows: list[dict[str, Any]] = []

    for preset, primary_rel, fallback_rel, grad_ckpt, steps in SCALES:
        ckpt_dir = ROOT / primary_rel
        if not (ckpt_dir / "weights_public.safetensors").exists():
            ckpt_dir = ROOT / fallback_rel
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
            total_steps_by_domain={"medical": steps},
        )
        med_tr = Ticket.for_training(reg, "medical")
        med_inf = Ticket.for_domain_inference(reg, ["public", "medical"], active_experts=["medical"])
        med_prov = [[0] + [reg.bit("medical")] * (in_ids.shape[1] - 1)]

        model.train()
        for step in range(1, steps + 1):
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
                out = model(in_ids, med_tr, token_prov=med_prov)
                loss = F.cross_entropy(
                    out.logits[:, suf_start:, :].float().reshape(-1, cfg.vocab_size),
                    tgt_ids[:, suf_start:].reshape(-1),
                )
            loss.backward()
            opt.step("medical", med_tr, grad_clip=1.0, verify_freeze=(step == steps))

        # Hook final_norm output to extract actual h_t vectors
        captured_h: list[torch.Tensor] = []
        hook = model.final_norm.register_forward_hook(lambda _m, _i, out_h: captured_h.append(out_h.detach().float()))
        model.eval()
        with torch.no_grad(), torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
            logits_all = model(in_ids, med_inf, token_prov=med_prov).logits.float()
        hook.remove()

        h_suf = captured_h[0][0, suf_start:, :]  # [L_suf, d_model]
        logits_suf = logits_all[0, suf_start:, :]  # [L_suf, vocab]
        tgt_suf = tgt_ids[0, suf_start:]  # [L_suf]

        emb_w = model.tok_embeddings.emb.weight.detach().float()  # [vocab, d_model]
        emb_norms_all = emb_w.norm(dim=-1)
        gamma = model.final_norm.weight.detach().float()
        gamma_inf = float(gamma.abs().max().item())
        gamma_l2 = float(gamma.norm().item())
        sqrt_d = math.sqrt(cfg.d_model)
        h_max_theory = sqrt_d * gamma_inf

        probs_suf = F.softmax(logits_suf, dim=-1)
        per_token: list[dict[str, float]] = []
        for idx in range(int(tgt_suf.numel())):
            tok_id = int(tgt_suf[idx].item())
            w_v_norm = float(emb_norms_all[tok_id].item())
            h_norm = float(h_suf[idx].norm().item())
            z_row = logits_suf[idx]
            z_v = float(z_row[tok_id].item())

            mask = torch.ones_like(z_row, dtype=torch.bool)
            mask[tok_id] = False
            comp_logits = z_row[mask]
            max_comp = float(comp_logits.max().item())
            lse_comp = float(torch.logsumexp(comp_logits, dim=0).item())
            p_v = float(probs_suf[idx, tok_id].item())
            per_token.append(
                {
                    "token_id": float(tok_id),
                    "w_v_l2": w_v_norm,
                    "h_l2": h_norm,
                    "cs_actual_bound": w_v_norm * h_norm,
                    "cs_theory_bound": w_v_norm * h_max_theory,
                    "z_v": z_v,
                    "max_competing_z": max_comp,
                    "margin_z_v_minus_max_comp": z_v - max_comp,
                    "logsumexp_competing": lse_comp,
                    "p_v": p_v,
                }
            )

        def _mean(key: str) -> float:
            return sum(r[key] for r in per_token) / len(per_token)

        summary = {
            "d_model": cfg.d_model,
            "steps_trained": steps,
            "mean_vocab_emb_l2": float(emb_norms_all.mean().item()),
            "max_vocab_emb_l2": float(emb_norms_all.max().item()),
            "mean_target_emb_l2": _mean("w_v_l2"),
            "gamma_linf": gamma_inf,
            "gamma_l2": gamma_l2,
            "sqrt_d_gamma_linf": h_max_theory,
            "mean_h_l2": _mean("h_l2"),
            "mean_cs_actual_bound": _mean("cs_actual_bound"),
            "mean_cs_theory_bound": _mean("cs_theory_bound"),
            "mean_z_v": _mean("z_v"),
            "mean_max_competing_z": _mean("max_competing_z"),
            "mean_margin": _mean("margin_z_v_minus_max_comp"),
            "mean_logsumexp_competing": _mean("logsumexp_competing"),
            "mean_p_v": _mean("p_v"),
            "per_token": per_token,
        }
        report["scales"][preset] = summary
        csv_rows.append({k: v for k, v in summary.items() if k != "per_token"})
        csv_rows[-1] = {"preset": preset, **csv_rows[-1]}
        print(
            f"{preset} (d={cfg.d_model}): ||w_v||={summary['mean_target_emb_l2']:.4f}, "
            f"||h||={summary['mean_h_l2']:.2f} (sqrt(d)*gamma_inf={h_max_theory:.2f}), "
            f"CS_bound={summary['mean_cs_actual_bound']:.2f}, z_v={summary['mean_z_v']:.2f}, "
            f"max_comp={summary['mean_max_competing_z']:.2f}, margin={summary['mean_margin']:.2f}, "
            f"p_v={summary['mean_p_v']:.4f}"
        )

        del model, opt, emb_w, logits_all
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    (out_dir / "canary_margin_analysis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (out_dir / "canary_margin_analysis.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"Saved {out_dir / 'canary_margin_analysis.json'}")


if __name__ == "__main__":
    main()
