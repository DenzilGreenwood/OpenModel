"""Factorial ablation isolating gradient checkpointing and gradient accumulation on slm-100m."""

from __future__ import annotations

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

from openmodel.config import MODEL_PRESETS
from openmodel.data.governed_loader import GovernedDataIngestor
from openmodel.data.tokenizer import OpenModelTokenizer
from openmodel.governance.authority import DomainRegistry, Ticket
from openmodel.governance.optimizer import GovernedAdamW
from openmodel.governance.policy import default_openmodel_policy
from openmodel.model.baseline import UngovernedBaselineSLM, copy_governed_weights_to_baseline
from openmodel.model.slm import OpenModelSLM


CELLS: list[tuple[int, int, bool]] = [
    (8, 1, False),
    (8, 1, True),
    (4, 2, False),
    (4, 2, True),
    (2, 4, True),
]


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32

    cfg = MODEL_PRESETS["slm-100m"]
    tok = OpenModelTokenizer.load(ROOT / "artifacts/tokenizer/openmodel_bpe.json")
    reg = DomainRegistry(cfg.domains)
    policy = default_openmodel_policy(reg)
    seq_len = 512
    warmup_steps, timed_steps = 3, 20

    # Preload effective batch=8 sequences (4096 tokens/step) from cached HF public
    ingestor = GovernedDataIngestor(
        registry=reg,
        tokenizer=tok,
        seq_len=seq_len,
        batch_size=8,
        source_mode="hf",
        cache_dir=ROOT / "data_cache",
        cache_max_docs=2500,
    )
    eff_batches = list(
        ingestor.open_domain_batches(
            "public",
            Ticket.for_training(reg, "public"),
            max_batches=warmup_steps + timed_steps,
            split_role="train",
        )
    )

    t_pub = Ticket.for_training(reg, "public")
    rows: list[dict[str, Any]] = []

    for bs, accum, ckpt in CELLS:
        assert bs * accum == 8

        def _run(governed: bool) -> dict[str, Any]:
            torch.manual_seed(42)
            gm = OpenModelSLM(cfg, policy)
            if governed:
                gm.enable_gradient_checkpointing(ckpt)
                m: torch.nn.Module = gm.to(dev)
                gopt = GovernedAdamW(m, policy, lr_by_domain={"public": 3e-4})
                bopt = None
            else:
                bm = UngovernedBaselineSLM(cfg)
                copy_governed_weights_to_baseline(gm, bm)
                bm.enable_gradient_checkpointing(ckpt)
                m = bm.to(dev)
                bopt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=0.01)
                gopt = None

            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)
            m.train()
            t0 = 0.0
            for step_i, big_b in enumerate(eff_batches):
                if step_i == warmup_steps:
                    _sync(dev)
                    t0 = time.perf_counter()
                for micro in range(accum):
                    s, e = micro * bs, (micro + 1) * bs
                    inp = big_b.input_ids[s:e].to(dev)
                    tgt = big_b.target_ids[s:e].to(dev)
                    with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
                        if governed:
                            logits = m(inp, ticket=t_pub, token_prov=big_b.token_prov[s:e]).logits
                        else:
                            logits = m(inp, active_experts=())
                        loss = F.cross_entropy(
                            logits.float().reshape(-1, cfg.vocab_size), tgt.reshape(-1)
                        )
                        (loss / accum).backward()
                if governed:
                    assert gopt is not None
                    gopt.step("public", t_pub, grad_clip=1.0, verify_freeze=False)
                else:
                    assert bopt is not None
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                    bopt.step()
                    bopt.zero_grad(set_to_none=True)

            _sync(dev)
            sec = time.perf_counter() - t0
            vram = torch.cuda.max_memory_allocated(dev) / (1024 * 1024) if dev.type == "cuda" else 0.0
            tok_s = (timed_steps * 8 * seq_len) / sec

            del m, gm, gopt, bopt
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

            return {
                "ms_per_step": (sec / timed_steps) * 1000.0,
                "tok_per_sec": tok_s,
                "peak_vram_mb": vram,
            }

        base_res = _run(governed=False)
        gov_res = _run(governed=True)
        overhead_pct = ((gov_res["ms_per_step"] - base_res["ms_per_step"]) / base_res["ms_per_step"]) * 100.0
        rows.append(
            {
                "batch_size": bs,
                "grad_accum": accum,
                "grad_checkpoint": ckpt,
                "baseline": base_res,
                "governed": gov_res,
                "governance_time_overhead_pct": overhead_pct,
                "vram_delta_mb": gov_res["peak_vram_mb"] - base_res["peak_vram_mb"],
            }
        )
        print(
            f"[bs={bs}, accum={accum}, ckpt={ckpt}] "
            f"base={base_res['tok_per_sec']:.0f} tok/s ({base_res['peak_vram_mb']:.0f} MB) | "
            f"gov={gov_res['tok_per_sec']:.0f} tok/s ({gov_res['peak_vram_mb']:.0f} MB) | "
            f"overhead={overhead_pct:+.2f}%"
        )

    out_path = ROOT / "artifacts" / "ckpt_accum_ablation.json"
    out_path.write_text(json.dumps({"preset": "slm-100m", "cells": rows}, indent=2), encoding="utf-8")
    print(f"Saved checkpoint/accum ablation -> {out_path}")


if __name__ == "__main__":
    main()
