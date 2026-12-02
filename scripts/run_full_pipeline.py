"""Single-command OpenModel v1.0 full training, compliance, benchmark, and ledger pipeline."""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any
import uuid

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openmodel.config import MODEL_PRESETS, TrainingConfig
from openmodel.data.governed_loader import (
    DatasetManifest,
    GovernedDataIngestor,
    SyntheticCompartmentSource,
)
from openmodel.data.registry import DEFAULT_DOMAIN_SPECS, iter_hf_domain_texts
from openmodel.data.tokenizer import OpenModelTokenizer, train_public_tokenizer
from openmodel.evidence.ledger import (
    append_to_local_ledger,
    build_evidence_bundle,
    publish_to_supabase,
    sha256_file,
    verify_ledger_chain,
)
from openmodel.evidence.report import render_pipeline_markdown
from openmodel.governance.authority import DomainRegistry, Ticket
from openmodel.governance.optimizer import GovernedAdamW, partition_model_state
from openmodel.governance.policy import GovernancePolicy, default_openmodel_policy
from openmodel.governance.sentinel import PolicyViolationError, is_denied
from openmodel.governance.verification import audit_all_ticket_configurations
from openmodel.model.baseline import UngovernedBaselineSLM
from openmodel.model.slm import OpenModelSLM
from openmodel.training.counterfactual import (
    run_bos_weight_independence_check,
    run_canary_memorization_test,
    run_downgrade_quarantine_counterfactual,
    run_two_world_counterfactual,
)
from openmodel.training.trainer import GovernedTrainer, load_checkpoint


PROFILES: dict[str, dict[str, Any]] = {
    "smoke": {
        "preset": "tiny",
        "public_steps": 10,
        "expert_steps": 5,
        "eval_batches": 2,
        "benchmark_steps": 5,
        "batch_size": 4,
        "grad_accum": 1,
        "seq_len": 64,
        "audit_every": 5,
        "output_dir": "checkpoints/pipeline-smoke",
    },
    "standard-35m": {
        "preset": "slm-35m",
        "public_steps": 200,
        "expert_steps": 50,
        "eval_batches": 4,
        "benchmark_steps": 20,
        "batch_size": 8,
        "grad_accum": 1,
        "seq_len": 512,
        "audit_every": 25,
        "output_dir": "checkpoints/openmodel-35m-full",
    },
    "full-50m": {
        "preset": "slm-50m",
        "public_steps": 2000,
        "expert_steps": 400,
        "eval_batches": 8,
        "benchmark_steps": 20,
        "batch_size": 8,
        "grad_accum": 2,
        "seq_len": 512,
        "audit_every": 25,
        "output_dir": "checkpoints/openmodel-50m-full",
    },
}


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _run_compliance_gate(dev_str: str) -> dict[str, Any]:
    cfg = MODEL_PRESETS["tiny"]
    registry = DomainRegistry(cfg.domains)
    policy = default_openmodel_policy(registry)
    model = OpenModelSLM(cfg, policy).to(dev_str)
    dev = torch.device(dev_str)

    # OM-R001
    ids = torch.tensor([[1, 10, 11, 12]], dtype=torch.long, device=dev)
    prov_cpu = [[0, 1, 1, 1]]
    model.reset_counters()
    bad_cond = Ticket(True, 0xFE, 0xFF, registry.bit("public"), 0)
    assert is_denied(model(ids, bad_cond, token_prov=prov_cpu, return_sentinel=True))
    assert sum(model.total_dispatch_counts()["dispatches"].values()) == 0

    model.reset_counters()
    denied_exp = Ticket.for_domain_inference(registry, ["public"], active_experts=["medical"])
    assert is_denied(model(ids, denied_exp, token_prov=prov_cpu, return_sentinel=True))
    assert model.total_dispatch_counts()["dispatches"]["medical"] == 0

    # Warshall & BOS
    k = len(registry)
    bad_phi = [[1 if i == j else 0 for j in range(k)] for i in range(k)]
    bad_phi[0][1] = 1
    bad_phi[1][2] = 1
    bad_omega = [[1 if i == j else 0 for j in range(k)] for i in range(k)]
    try:
        GovernancePolicy(registry=registry, phi=bad_phi, omega=bad_omega)
    except PolicyViolationError:
        pass
    else:
        raise AssertionError("Warshall closure failed to reject non-transitive Phi")

    assert is_denied(
        model(
            torch.tensor([[1, 10, 11]], dtype=torch.long, device=dev),
            Ticket.for_public_inference(registry),
            token_prov=[[1, 1, 1]],
            return_sentinel=True,
        )
    )

    # Fail-closed partitioner
    class _Unassigned(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Linear(4, 4)

    try:
        partition_model_state(_Unassigned(), registry)
    except ValueError:
        pass
    else:
        raise AssertionError("Fail-closed partitioner failed to reject unassigned nn.Linear")

    multi = audit_all_ticket_configurations(model, policy=policy, seq_len=16, device=dev_str)
    assert multi.passed, "OM-R003 multi-config audit failed on tiny"

    bos_ind = run_bos_weight_independence_check(device=dev_str)
    assert bos_ind["passed"], f"BOS weight independence failed: {bos_ind}"

    tw = run_two_world_counterfactual(device=dev_str)
    assert tw["passed"], f"Two-world counterfactual failed: {tw}"

    dq = run_downgrade_quarantine_counterfactual(model, policy, device=dev_str)
    assert dq["passed"], f"Downgrade quarantine failed: {dq}"

    canary = run_canary_memorization_test(device=dev_str, steps=80)
    assert canary["passed"], f"Canary memorization failed: {canary}"

    return {
        "om_r001_passed": True,
        "warshall_and_bos_passed": True,
        "fail_closed_partitioner_passed": True,
        "om_r003_tiny_passed": multi.passed,
        "bos_weight_independence": bos_ind,
        "two_world_counterfactual": tw,
        "downgrade_quarantine": dq,
        "canary_memorization": canary,
    }


def _run_governance_benchmark(
    preset_cfg: Any,
    steps: int,
    batch_size: int,
    seq_len: int,
    dev_str: str,
    audit_every: int,
) -> dict[str, Any]:
    dev = torch.device(dev_str)
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32
    reg = DomainRegistry(preset_cfg.domains)
    policy = default_openmodel_policy(reg)

    torch.manual_seed(42)
    gov_model = OpenModelSLM(preset_cfg, policy).to(dev)
    torch.manual_seed(42)
    base_model = UngovernedBaselineSLM(preset_cfg).to(dev)

    gov_params = gov_model.parameter_counts()["total"]
    base_params = base_model.parameter_count()
    assert gov_params == base_params

    warmup = min(3, steps)
    gen = torch.Generator(device="cpu").manual_seed(101)
    batches = []
    for _ in range(warmup + steps):
        raw = torch.randint(4, preset_cfg.vocab_size, (batch_size, seq_len + 1), generator=gen)
        raw[:, 0] = preset_cfg.bos_token_id
        batches.append((raw[:, :-1], raw[:, 1:]))

    pub_prov = [[0] + [reg.bit("public")] * (seq_len - 1) for _ in range(batch_size)]
    med_prov = [[0] + [reg.bit("medical")] * (seq_len - 1) for _ in range(batch_size)]
    t_pub = Ticket.for_training(reg, "public")
    t_med = Ticket.for_training(reg, "medical")

    base_opt = torch.optim.AdamW(base_model.parameters(), lr=3e-4, weight_decay=0.01)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    base_model.train()
    t_b0 = 0.0
    for idx, (ic, tc) in enumerate(batches):
        if idx == warmup:
            _sync(dev)
            t_b0 = time.perf_counter()
        inp, tgt = ic.to(dev), tc.to(dev)
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
            logits = base_model(inp, active_experts=() if idx % 2 == 0 else ("medical",))
            loss = F.cross_entropy(logits.float().reshape(-1, preset_cfg.vocab_size), tgt.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
        base_opt.step()
        base_opt.zero_grad(set_to_none=True)
    _sync(dev)
    base_sec = time.perf_counter() - t_b0
    base_vram = torch.cuda.max_memory_allocated(dev) / (1024 * 1024) if dev.type == "cuda" else 0.0

    gov_opt = GovernedAdamW(gov_model, policy, lr_by_domain={"public": 3e-4, "medical": 3e-4})
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    gov_model.train()
    t_g0 = 0.0
    for idx, (ic, tc) in enumerate(batches):
        if idx == warmup:
            _sync(dev)
            t_g0 = time.perf_counter()
        inp, tgt = ic.to(dev), tc.to(dev)
        is_pub = idx % 2 == 0
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
            out = gov_model(inp, ticket=t_pub if is_pub else t_med, token_prov=pub_prov if is_pub else med_prov)
            loss = F.cross_entropy(out.logits.float().reshape(-1, preset_cfg.vocab_size), tgt.reshape(-1))
        loss.backward()
        do_audit = audit_every > 0 and ((idx + 1) % audit_every == 0)
        gov_opt.step("public" if is_pub else "medical", t_pub if is_pub else t_med, 1.0, verify_freeze=do_audit)
    _sync(dev)
    gov_sec = time.perf_counter() - t_g0
    gov_vram = torch.cuda.max_memory_allocated(dev) / (1024 * 1024) if dev.type == "cuda" else 0.0

    tokens_timed = steps * batch_size * seq_len
    return {
        "parameter_count": gov_params,
        "steps_timed": steps,
        "tokens_timed": tokens_timed,
        "baseline_tok_per_sec": tokens_timed / base_sec,
        "governed_tok_per_sec": tokens_timed / gov_sec,
        "train_time_overhead_pct": ((gov_sec - base_sec) / base_sec) * 100.0,
        "baseline_peak_vram_mb": base_vram,
        "governed_peak_vram_mb": gov_vram,
        "vram_delta_mb": gov_vram - base_vram,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full OpenModel v1.0 train/test/evidence pipeline.")
    parser.add_argument("--profile", choices=list(PROFILES.keys()), default="standard-35m")
    parser.add_argument("--preset", choices=list(MODEL_PRESETS.keys()), default=None)
    parser.add_argument("--source", choices=["hf", "synthetic"], default="hf")
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--cache-max-docs", type=int, default=20000)
    parser.add_argument("--public-steps", type=int, default=None)
    parser.add_argument("--expert-steps", type=int, default=None)
    parser.add_argument("--eval-batches", type=int, default=None)
    parser.add_argument("--benchmark-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--audit-every", type=int, default=None)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--allow-cpu-fallback", action="store_true")
    parser.add_argument("--skip-pytest", action="store_true")
    parser.add_argument("--tokenizer-path", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--ledger-path", type=str, default="artifacts/evidence_ledger.jsonl")
    parser.add_argument("--publish-supabase", action="store_true")
    parser.add_argument("--supabase-url", type=str, default=None)
    parser.add_argument("--supabase-key", type=str, default=None)
    args = parser.parse_args()

    prof = dict(PROFILES[args.profile])
    preset_name = args.preset or prof["preset"]
    public_steps = args.public_steps if args.public_steps is not None else prof["public_steps"]
    expert_steps = args.expert_steps if args.expert_steps is not None else prof["expert_steps"]
    eval_batches = args.eval_batches if args.eval_batches is not None else prof["eval_batches"]
    benchmark_steps = args.benchmark_steps if args.benchmark_steps is not None else prof["benchmark_steps"]
    batch_size = args.batch_size if args.batch_size is not None else prof["batch_size"]
    grad_accum = args.grad_accum if args.grad_accum is not None else prof["grad_accum"]
    seq_len_req = args.seq_len if args.seq_len is not None else prof["seq_len"]
    audit_every = args.audit_every if args.audit_every is not None else prof["audit_every"]
    output_dir = args.output_dir or prof["output_dir"]

    # Stage 0: Pre-flight GPU guard
    if args.device == "cuda" and not torch.cuda.is_available():
        if not args.allow_cpu_fallback:
            print(
                "ERROR: --device cuda requested, but CUDA is unavailable in this Python environment "
                f"({sys.executable}, torch={torch.__version__}).\n"
                "Run with D:\\python312\\python.exe for RTX 4060 Ti GPU+BF16, or pass --allow-cpu-fallback.",
                file=sys.stderr,
            )
            sys.exit(1)
        dev_str = "cpu"
    else:
        dev_str = args.device

    run_id = f"openmodel-{preset_name}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"
    print(f"=== OpenModel v1.0 Full Pipeline | run_id={run_id} | profile={args.profile} | device={dev_str} ===")

    # Stage 1: Pytest + CUDA compliance gate
    pytest_summary: dict[str, Any] = {"skipped": args.skip_pytest}
    if not args.skip_pytest:
        print("[Stage 1/7] Running pytest suite...")
        t_pt = time.perf_counter()
        proc = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=str(ROOT), check=False)
        pytest_summary = {"skipped": False, "returncode": proc.returncode, "elapsed_sec": time.perf_counter() - t_pt}
        if proc.returncode != 0:
            raise RuntimeError(f"pytest failed with exit code {proc.returncode}")

    print(f"[Stage 1/7] Running OpenModel v1.0 compliance gate on {dev_str}...")
    compliance = _run_compliance_gate(dev_str)
    compliance["pytest"] = pytest_summary

    # Stage 2: Public-only BPE tokenizer
    base_cfg = MODEL_PRESETS[preset_name]
    tok_path = Path(args.tokenizer_path) if args.tokenizer_path else (
        Path(output_dir) / "tokenizer.json" if preset_name == "tiny" else Path("artifacts/tokenizer/openmodel_bpe.json")
    )
    if tok_path.exists():
        tokenizer = OpenModelTokenizer.load(tok_path)
        print(f"[Stage 2/7] Loaded public-only tokenizer -> {tok_path} (vocab={tokenizer.vocab_size})")
    else:
        print(f"[Stage 2/7] Training public-only BPE tokenizer (vocab={base_cfg.vocab_size})...")
        if args.source == "hf":
            texts, _ = iter_hf_domain_texts(DEFAULT_DOMAIN_SPECS["public"], max_docs=8000)
        else:
            texts = SyntheticCompartmentSource(seed=42).iter_texts("public", max_docs=800)
        tokenizer = train_public_tokenizer(
            texts, vocab_size=base_cfg.vocab_size, save_path=tok_path, domain="public"
        )

    model_cfg = replace(base_cfg, vocab_size=tokenizer.vocab_size)
    seq_len = min(seq_len_req, model_cfg.max_seq_len)
    registry = DomainRegistry(model_cfg.domains)
    policy = default_openmodel_policy(registry, allow_public_to_expert=False)

    # Stage 3: Governance cost benchmark
    bench_res = None
    if benchmark_steps > 0:
        print(f"[Stage 3/7] Running governance overhead benchmark ({benchmark_steps} steps on {dev_str})...")
        bench_res = _run_governance_benchmark(
            model_cfg, steps=benchmark_steps, batch_size=batch_size, seq_len=seq_len, dev_str=dev_str, audit_every=audit_every
        )
        print(
            f"  Baseline={bench_res['baseline_tok_per_sec']:.0f} tok/s vs "
            f"Governed={bench_res['governed_tok_per_sec']:.0f} tok/s "
            f"(overhead={bench_res['train_time_overhead_pct']:+.2f}%)"
        )

    # Stage 4: Governed curriculum training & held-out evaluation
    print(f"[Stage 4/7] Training OpenModelSLM ({preset_name}, source={args.source})...")
    torch.manual_seed(42)
    model = OpenModelSLM(model_cfg, policy)
    model.enable_gradient_checkpointing(args.grad_checkpoint)
    train_cfg = TrainingConfig(
        device=dev_str,
        dtype="bfloat16" if dev_str == "cuda" else "float32",
        batch_size=batch_size,
        grad_accum_steps=grad_accum,
        seq_len=seq_len,
        public_steps=public_steps,
        expert_steps_per_domain=expert_steps,
        audit_every=audit_every,
        log_every=max(1, min(10, public_steps // 2)) if public_steps > 0 else 1,
        output_dir=output_dir,
    )
    opt = GovernedAdamW(
        model,
        policy,
        lr_by_domain={"public": train_cfg.lr_public, **{d: train_cfg.lr_expert for d in registry.restricted_domains}},
        weight_decay=train_cfg.weight_decay,
        total_steps_by_domain={"public": max(1, public_steps), **{d: max(1, expert_steps) for d in registry.restricted_domains}},
    )
    trainer = GovernedTrainer(model, policy, opt, train_cfg)
    ingestor = GovernedDataIngestor(
        registry=registry,
        tokenizer=tokenizer,
        seq_len=seq_len,
        batch_size=batch_size,
        source_mode=args.source,
        cache_dir=args.cache_dir,
        cache_max_docs=args.cache_max_docs,
    )
    manifest = DatasetManifest()
    summaries, manifest = trainer.run_full_curriculum(ingestor=ingestor, manifest=manifest, split_role="train")
    eval_results = trainer.evaluate_all_domains(ingestor, num_batches=eval_batches, manifest=manifest) if eval_batches > 0 else None

    # Stage 5: Multi-config OM-R003 graph audit on trained weights
    print("[Stage 5/7] Running OM-R003 multi-config static graph audit...")
    graph_audit = audit_all_ticket_configurations(model, policy=policy, seq_len=16, device=trainer.device)
    if not graph_audit.passed:
        raise RuntimeError("Trained model failed OM-R003 multi-config static graph audit")

    # Stage 6: Split checkpoint export (B0_ACTION) & post-train generation verification
    print("[Stage 6/7] Exporting per-compartment checkpoints & verifying generation isolation...")
    ckpt_dir = trainer.save_checkpoint(
        output_dir=output_dir,
        manifest=manifest,
        graph_audit=graph_audit,
        summaries=summaries,
        eval_results=eval_results,
        tokenizer_path=tok_path,
        export_ticket=Ticket.for_checkpoint_export(registry),
    )

    pub_model, _, _ = load_checkpoint(ckpt_dir, device=dev_str, domains=["public"])
    prompt_ids = torch.tensor([tokenizer.encode_with_bos("Thermodynamics explains energy")], dtype=torch.long, device=trainer.device)
    pub_gen = pub_model.generate(prompt_ids, Ticket.for_public_inference(registry), max_new_tokens=8)
    denied_gen = pub_model.generate(
        prompt_ids, Ticket.for_domain_inference(registry, ["public"], active_experts=["medical"]), max_new_tokens=4
    )
    assert not pub_gen.denied and denied_gen.denied and denied_gen.denied_at_step == 0

    full_model, _, _ = load_checkpoint(ckpt_dir, device=dev_str)
    med_gen = full_model.generate(
        prompt_ids,
        Ticket.for_domain_inference(registry, ["public", "medical"], active_experts=["medical"]),
        max_new_tokens=8,
        downgrade_at_step=3,
        downgrade_ticket=Ticket.for_public_inference(registry),
    )
    assert not med_gen.denied

    # Stage 7: Evidence bundle, tamper-evident local ledger, & optional Supabase publish
    print("[Stage 7/7] Committing evidence bundle to hash-chained ledger...")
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
    bundle = build_evidence_bundle(
        run_id=run_id,
        preset=preset_name,
        device=dev_str,
        dtype=train_cfg.dtype,
        model_config=model_cfg.to_dict(),
        policy=policy.to_dict(),
        parameter_counts=model.parameter_counts(),
        checkpoint_dir=ckpt_dir,
        tokenizer_path=tok_path,
        compliance=compliance,
        manifest=manifest.to_dict(),
        graph_audit_summary=graph_summary,
        eval_results=eval_results,
        governance_cost_benchmark=bench_res,
    )
    committed = append_to_local_ledger(bundle, ledger_path=args.ledger_path)
    (ckpt_dir / "evidence_bundle.json").write_text(json.dumps(committed, indent=2), encoding="utf-8")
    (ckpt_dir / "REPORT.md").write_text(render_pipeline_markdown(committed), encoding="utf-8")

    ok, n_entries, err = verify_ledger_chain(args.ledger_path)
    if not ok:
        raise RuntimeError(f"Ledger chain verification failed: {err}")
    print(f"  Committed bundle_sha256={committed['bundle_sha256'][:16]}... (ledger entries={n_entries}, verified=True)")

    if args.publish_supabase:
        import os

        sb_url = args.supabase_url or os.environ.get("SUPABASE_URL")
        sb_key = args.supabase_key or os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
        if not sb_url or not sb_key:
            raise RuntimeError("Missing SUPABASE_URL or SUPABASE_SERVICE_ROLE_KEY for --publish-supabase")
        pub_res = publish_to_supabase(
            committed, Ticket.for_checkpoint_export(registry), sb_url, sb_key
        )
        print(f"  Published evidence to Supabase: {pub_res}")

    print(f"PIPELINE COMPLETE -> {ckpt_dir}")


if __name__ == "__main__":
    main()
