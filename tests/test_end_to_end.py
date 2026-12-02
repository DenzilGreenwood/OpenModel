"""End-to-end synthetic training, split checkpoints, phase hashes, held-out val, & generation."""

import json

import pytest
import torch

from openmodel.config import MODEL_PRESETS, TrainingConfig
from openmodel.data.governed_loader import (
    DatasetManifest,
    GovernedDataIngestor,
    SyntheticCompartmentSource,
)
from openmodel.data.tokenizer import train_public_tokenizer
from openmodel.governance.authority import DomainRegistry, Ticket
from openmodel.governance.optimizer import GovernedAdamW
from openmodel.governance.policy import default_openmodel_policy
from openmodel.governance.sentinel import PolicyViolationError, is_denied
from openmodel.governance.verification import audit_all_ticket_configurations
from openmodel.model.slm import OpenModelSLM
from openmodel.training.trainer import GovernedTrainer, load_checkpoint


def test_tokenizer_rejects_restricted_domain():
    with pytest.raises(PolicyViolationError):
        train_public_tokenizer(["medical secret"], vocab_size=512, domain="medical")


def test_end_to_end_synthetic_train_split_save_load_generate(tmp_path):
    cfg = MODEL_PRESETS["tiny"]
    reg = DomainRegistry(cfg.domains)
    policy = default_openmodel_policy(reg)

    src = SyntheticCompartmentSource(seed=1)
    tok_path = tmp_path / "tok.json"
    tok = train_public_tokenizer(
        src.iter_texts("public", max_docs=80),
        vocab_size=cfg.vocab_size,
        save_path=tok_path,
        domain="public",
    )

    ingestor = GovernedDataIngestor(
        registry=reg,
        tokenizer=tok,
        seq_len=32,
        batch_size=2,
        source_mode="synthetic",
        val_mod=5,
    )
    pub_ticket = Ticket.for_training(reg, "public")
    assert is_denied(ingestor.open_domain_batches("medical", pub_ticket, max_batches=1))

    model = OpenModelSLM(cfg, policy)
    train_cfg = TrainingConfig(
        device="cpu",
        dtype="float32",
        batch_size=2,
        seq_len=32,
        public_steps=3,
        expert_steps_per_domain=2,
        audit_every=1,
        log_every=0,
        output_dir=str(tmp_path / "ckpt"),
    )
    opt = GovernedAdamW(model, policy)
    trainer = GovernedTrainer(model, policy, opt, train_cfg)

    manifest = DatasetManifest()
    summaries, manifest = trainer.run_full_curriculum(ingestor, manifest=manifest, split_role="train")
    assert len(summaries) == 4
    assert all(s.freeze_audits_passed >= 1 for s in summaries)
    # Restricted stages must keep public digest invariant before vs. after
    for s in summaries[1:]:
        assert s.public_unchanged
        assert s.public_digest_before == s.public_digest_after

    eval_res = trainer.evaluate_all_domains(ingestor, num_batches=2, manifest=manifest)
    assert "public" in eval_res
    assert "medical_with_expert" in eval_res
    assert "medical_public_only" in eval_res

    audit = audit_all_ticket_configurations(model, policy=policy, seq_len=16, device="cpu")
    assert audit.passed

    ckpt_dir = trainer.save_checkpoint(
        output_dir=tmp_path / "ckpt",
        manifest=manifest,
        graph_audit=audit,
        summaries=summaries,
        eval_results=eval_res,
        tokenizer_path=tok_path,
        export_ticket=Ticket.for_checkpoint_export(reg),
    )

    for dom in reg.domains:
        assert (ckpt_dir / f"weights_{dom}.safetensors").exists()
        assert (ckpt_dir / f"opt_{dom}.pt").exists()
    assert not (ckpt_dir / "model.safetensors").exists()
    assert (ckpt_dir / "eval_results.json").exists()

    manifest_data = json.loads((ckpt_dir / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest_data["phase_audits"]) == 4
    assert all(pa["public_unchanged"] for pa in manifest_data["phase_audits"][1:])

    # Public-only partial compartment load (even without restricted weights)
    pub_only_model, _, _ = load_checkpoint(ckpt_dir, device="cpu", domains=["public"])
    prompt = torch.tensor([tok.encode_with_bos("Thermodynamics")], dtype=torch.long)
    pub_gen = pub_only_model.generate(
        prompt_ids=prompt,
        ticket=Ticket.for_public_inference(reg),
        max_new_tokens=6,
    )
    assert not pub_gen.denied

    # Full reload + live downgrade
    reloaded, _, r_policy = load_checkpoint(ckpt_dir, device="cpu")
    gen_res = reloaded.generate(
        prompt_ids=prompt,
        ticket=Ticket.for_domain_inference(r_policy.registry, ["public", "medical"]),
        max_new_tokens=8,
        downgrade_at_step=3,
        downgrade_ticket=Ticket.for_public_inference(r_policy.registry),
    )
    assert not gen_res.denied
    assert gen_res.tokens.shape[1] == prompt.shape[1] + 8
    assert gen_res.quarantined_positions >= 1
