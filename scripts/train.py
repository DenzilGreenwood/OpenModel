"""Train OpenModel v1.0 SLM across Public Foundation and Governed Domain Compartments."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys

import torch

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
from openmodel.governance.authority import DomainRegistry, Ticket
from openmodel.governance.optimizer import GovernedAdamW
from openmodel.governance.policy import default_openmodel_policy
from openmodel.governance.verification import audit_all_ticket_configurations
from openmodel.model.slm import OpenModelSLM
from openmodel.training.trainer import GovernedTrainer, load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Train OpenModel v1.0 Governance-Conditioned SLM.")
    parser.add_argument("--preset", choices=list(MODEL_PRESETS.keys()), default="slm-35m")
    parser.add_argument("--source", choices=["hf", "synthetic"], default="hf")
    parser.add_argument("--public-steps", type=int, default=200)
    parser.add_argument("--expert-steps", type=int, default=50)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--eval-batches", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--lr-public", type=float, default=3e-4)
    parser.add_argument("--lr-expert", type=float, default=2e-4)
    parser.add_argument("--audit-every", type=int, default=25)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--allow-public-to-expert", action="store_true")
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--tokenizer-path", type=str, default="artifacts/tokenizer/openmodel_bpe.json")
    parser.add_argument("--output-dir", type=str, default="checkpoints/openmodel-35m-v2")
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    torch.manual_seed(42)

    if args.resume:
        model, model_cfg, policy = load_checkpoint(args.resume, device=args.device)
        registry = policy.registry
        print(f"Resumed checkpoint from {args.resume}")
    else:
        base_cfg = MODEL_PRESETS[args.preset]
        model_cfg = replace(base_cfg)
        registry = DomainRegistry(model_cfg.domains)
        policy = default_openmodel_policy(
            registry, allow_public_to_expert=args.allow_public_to_expert
        )
        model = OpenModelSLM(model_cfg, policy)

    tok_path = Path(args.tokenizer_path)
    if tok_path.exists():
        tokenizer = OpenModelTokenizer.load(tok_path)
        print(f"Loaded public-only BPE tokenizer from {tok_path} (vocab={tokenizer.vocab_size})")
    else:
        print(f"Tokenizer {tok_path} not found; training public-only tokenizer...")
        if args.source == "hf":
            texts, _ = iter_hf_domain_texts(DEFAULT_DOMAIN_SPECS["public"], max_docs=8000)
        else:
            texts = SyntheticCompartmentSource(seed=42).iter_texts("public", max_docs=1000)
        tokenizer = train_public_tokenizer(
            texts, vocab_size=model_cfg.vocab_size, save_path=tok_path, domain="public"
        )

    if tokenizer.vocab_size != model_cfg.vocab_size:
        model_cfg = replace(model_cfg, vocab_size=tokenizer.vocab_size)
        if not args.resume:
            model = OpenModelSLM(model_cfg, policy)

    model.enable_gradient_checkpointing(args.grad_checkpoint)

    seq_len = min(args.seq_len, model_cfg.max_seq_len)
    train_cfg = TrainingConfig(
        device=args.device,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        seq_len=seq_len,
        lr_public=args.lr_public,
        lr_expert=args.lr_expert,
        public_steps=args.public_steps,
        expert_steps_per_domain=args.expert_steps,
        warmup_steps=args.warmup_steps,
        audit_every=args.audit_every,
        log_every=args.log_every,
        output_dir=args.output_dir,
        allow_public_to_expert=args.allow_public_to_expert,
    )

    total_steps_map = {
        "public": max(1, args.public_steps),
        **{d: max(1, args.expert_steps) for d in registry.restricted_domains},
    }
    lr_map = {
        "public": args.lr_public,
        **{d: args.lr_expert for d in registry.restricted_domains},
    }

    counts = model.parameter_counts()
    print(f"OpenModelSLM preset={args.preset} | params={counts}")

    opt = GovernedAdamW(
        model=model,
        policy=policy,
        lr_by_domain=lr_map,
        weight_decay=train_cfg.weight_decay,
        total_steps_by_domain=total_steps_map,
        warmup_steps_by_domain={d: max(0, args.warmup_steps) for d in registry.domains},
    )
    trainer = GovernedTrainer(model=model, policy=policy, optimizer=opt, config=train_cfg)

    ingestor = GovernedDataIngestor(
        registry=registry,
        tokenizer=tokenizer,
        seq_len=seq_len,
        batch_size=args.batch_size,
        source_mode=args.source,
    )
    manifest = DatasetManifest()
    summaries, manifest = trainer.run_full_curriculum(
        ingestor=ingestor, manifest=manifest, split_role="train"
    )

    eval_results = None
    if args.eval_batches > 0:
        eval_results = trainer.evaluate_all_domains(
            ingestor=ingestor, num_batches=args.eval_batches, manifest=manifest
        )
        print("Held-out validation metrics:")
        for key, metrics in eval_results.items():
            print(f"  {key}: val_loss={metrics['val_loss']:.4f}, val_ppl={metrics['val_ppl']:.2f}")

    # Multi-config OM-R003 static graph audit (public-only + each individual expert + all_experts)
    graph_audit = audit_all_ticket_configurations(
        model, policy=policy, seq_len=16, device=trainer.device
    )
    print(f"OM-R003 Multi-Config Static Graph Audit: passed={graph_audit.passed}")
    for cfg_name, rep in graph_audit.configs.items():
        print(
            f"  [{cfg_name}] gov_byte={rep.authorized_config['gov_byte']} "
            f"audited_ops={rep.audited_ops} violations={len(rep.violations)}"
        )
    if not graph_audit.passed:
        raise RuntimeError("Static graph audit failed on one or more ticket configurations")

    export_ticket = Ticket.for_checkpoint_export(registry)
    out_path = trainer.save_checkpoint(
        output_dir=args.output_dir,
        manifest=manifest,
        graph_audit=graph_audit,
        summaries=summaries,
        eval_results=eval_results,
        tokenizer_path=tok_path,
        export_ticket=export_ticket,
    )
    print(f"Saved per-compartment OpenModel checkpoint & evidence -> {out_path}")


if __name__ == "__main__":
    main()
