"""Profile GPU governance overhead by component across OpenModel scales."""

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


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _profile_preset(
    preset_name: str,
    tok: OpenModelTokenizer,
    batch_size: int,
    seq_len: int,
    grad_ckpt: bool,
    warmup: int = 5,
    timed: int = 25,
) -> dict[str, Any]:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32

    cfg = MODEL_PRESETS[preset_name]
    reg = DomainRegistry(cfg.domains)
    policy = default_openmodel_policy(reg)

    ingestor = GovernedDataIngestor(
        registry=reg,
        tokenizer=tok,
        seq_len=seq_len,
        batch_size=batch_size,
        source_mode="hf",
        cache_dir=ROOT / "data_cache",
        cache_max_docs=2500,
    )
    batches = list(
        ingestor.open_domain_batches(
            "medical", Ticket.for_training(reg, "medical"), max_batches=warmup + timed, split_role="train"
        )
    )

    t_med = Ticket.for_training(reg, "medical")
    results: dict[str, Any] = {}

    def _run_mode(mode_name: str) -> dict[str, Any]:
        torch.manual_seed(42)
        gm = OpenModelSLM(cfg, policy)
        if mode_name == "A_baseline":
            m: torch.nn.Module = UngovernedBaselineSLM(cfg)
            copy_governed_weights_to_baseline(gm, m)  # type: ignore[arg-type]
            m.enable_gradient_checkpointing(grad_ckpt)  # type: ignore[operator]
            m = m.to(dev)
            single_opt = torch.optim.AdamW(m.parameters(), lr=2e-4, weight_decay=0.01)
            gov_opt = None
        else:
            gm.enable_gradient_checkpointing(grad_ckpt)
            m = gm.to(dev)
            if mode_name == "B_gates_and_prov_single_opt":
                single_opt = torch.optim.AdamW(m.parameters(), lr=2e-4, weight_decay=0.01)
                gov_opt = None
            else:
                single_opt = None
                gov_opt = GovernedAdamW(m, policy, lr_by_domain={"public": 3e-4, "medical": 2e-4})

        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        m.train()
        t0 = 0.0
        for idx, b in enumerate(batches):
            if idx == warmup:
                _sync(dev)
                t0 = time.perf_counter()
            inp, tgt = b.input_ids.to(dev), b.target_ids.to(dev)
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
                if mode_name == "A_baseline":
                    logits = m(inp, active_experts=("medical",))
                else:
                    logits = m(inp, ticket=t_med, token_prov=b.token_prov).logits
                loss = F.cross_entropy(logits.float().reshape(-1, cfg.vocab_size), tgt.reshape(-1))
            loss.backward()
            if single_opt is not None:
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                single_opt.step()
                single_opt.zero_grad(set_to_none=True)
            else:
                assert gov_opt is not None
                do_audit = (
                    mode_name == "E_audit_every_1"
                    or (mode_name == "D_audit_every_25" and ((idx + 1) % 25 == 0))
                )
                gov_opt.step("medical", t_med, grad_clip=1.0, verify_freeze=do_audit)

        _sync(dev)
        sec = time.perf_counter() - t0
        vram = torch.cuda.max_memory_allocated(dev) / (1024 * 1024) if dev.type == "cuda" else 0.0
        tok_s = (timed * batch_size * seq_len) / sec

        del m, single_opt, gov_opt, gm
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        return {
            "elapsed_sec": sec,
            "ms_per_step": (sec / timed) * 1000.0,
            "tok_per_sec": tok_s,
            "peak_vram_mb": vram,
        }

    for mode in (
        "A_baseline",
        "B_gates_and_prov_single_opt",
        "C_disjoint_opt_no_audit",
        "D_audit_every_25",
        "E_audit_every_1",
    ):
        results[mode] = _run_mode(mode)

    base_ms = results["A_baseline"]["ms_per_step"]
    for mode, stats in results.items():
        stats["overhead_vs_baseline_pct"] = ((stats["ms_per_step"] - base_ms) / base_ms) * 100.0

    # Incremental component breakdown
    b_ms = results["B_gates_and_prov_single_opt"]["ms_per_step"]
    c_ms = results["C_disjoint_opt_no_audit"]["ms_per_step"]
    e_ms = results["E_audit_every_1"]["ms_per_step"]
    breakdown = {
        "forward_backward_gates_and_prov_ms": b_ms - base_ms,
        "disjoint_optimizer_and_freeze_ms": c_ms - b_ms,
        "sha256_freeze_audit_per_step_ms": e_ms - c_ms,
    }
    return {
        "preset": preset_name,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "grad_ckpt": grad_ckpt,
        "modes": results,
        "component_breakdown_ms_per_step": breakdown,
    }


def _measure_digest_latencies(dev: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for preset_name in ("slm-35m", "slm-100m", "slm-250m", "slm-500m"):
        cfg = MODEL_PRESETS[preset_name]
        reg = DomainRegistry(cfg.domains)
        policy = default_openmodel_policy(reg)
        m = OpenModelSLM(cfg, policy).to(dev)
        opt = GovernedAdamW(m, policy)
        # Take 1 tiny step on public so AdamW moments are populated on GPU
        ids = torch.randint(4, cfg.vocab_size, (1, 16), device=dev)
        ids[:, 0] = 1
        t_pub = Ticket.for_training(reg, "public")
        loss = F.cross_entropy(
            m(ids, t_pub, token_prov=[[0] + [1] * 15]).logits.float().reshape(-1, cfg.vocab_size),
            ids.reshape(-1),
        )
        loss.backward()
        opt.step("public", t_pub)

        _sync(dev)
        t0 = time.perf_counter()
        for _ in range(3):
            _ = opt.group_state_digest("public")
        _sync(dev)
        pub_ms = ((time.perf_counter() - t0) / 3.0) * 1000.0

        t1 = time.perf_counter()
        for _ in range(3):
            _ = opt.all_group_digests()
        _sync(dev)
        all_ms = ((time.perf_counter() - t1) / 3.0) * 1000.0

        out[preset_name] = {
            "public_digest_ms": pub_ms,
            "all_groups_digest_ms": all_ms,
        }
        del m, opt
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    return out


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = OpenModelTokenizer.load(ROOT / "artifacts/tokenizer/openmodel_bpe.json")

    profiles = {
        "slm-35m": _profile_preset("slm-35m", tok, batch_size=8, seq_len=512, grad_ckpt=False),
        "slm-100m": _profile_preset("slm-100m", tok, batch_size=4, seq_len=512, grad_ckpt=True),
        "slm-250m": _profile_preset("slm-250m", tok, batch_size=2, seq_len=512, grad_ckpt=True),
    }
    digest_latencies = _measure_digest_latencies(dev)

    payload = {
        "device": str(dev),
        "profiles": profiles,
        "sha256_digest_latency_ms": digest_latencies,
    }
    out_path = ROOT / "artifacts" / "governance_overhead_profile.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved governance overhead profile -> {out_path}")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
