"""UngovernedBaselineSLM parameter parity (up to 500M+), grad-checkpointing, & disjoint splits."""

import torch
import torch.nn.functional as F

from openmodel.config import MODEL_PRESETS
from openmodel.data.governed_loader import SyntheticCompartmentSource, doc_belongs_to_split
from openmodel.governance.authority import DomainRegistry, Ticket
from openmodel.governance.policy import default_openmodel_policy
from openmodel.model.baseline import UngovernedBaselineSLM, copy_governed_weights_to_baseline
from openmodel.model.slm import OpenModelSLM


def test_baseline_exact_parameter_parity_all_scales():
    for preset_name, min_params in (
        ("tiny", 500_000),
        ("slm-35m", 30_000_000),
        ("slm-100m", 100_000_000),
        ("slm-250m", 250_000_000),
        ("slm-500m", 500_000_000),
    ):
        cfg = MODEL_PRESETS[preset_name]
        reg = DomainRegistry(cfg.domains)
        policy = default_openmodel_policy(reg)
        # Construct large presets on meta device so pytest verifies exact counts in milliseconds
        with torch.device("meta"):
            gov = OpenModelSLM(cfg, policy)
            base = UngovernedBaselineSLM(cfg)
            gov_total = sum(p.numel() for p in gov.parameters())
            base_total = base.parameter_count()
        assert gov_total == base_total
        assert gov_total >= min_params


def test_gradient_checkpointing_gradient_parity():
    cfg = MODEL_PRESETS["tiny"]
    reg = DomainRegistry(cfg.domains)
    policy = default_openmodel_policy(reg)
    torch.manual_seed(7)
    gov_ref = OpenModelSLM(cfg, policy)
    torch.manual_seed(7)
    gov_ckpt = OpenModelSLM(cfg, policy)
    gov_ckpt.enable_gradient_checkpointing(True)

    base_ref = UngovernedBaselineSLM(cfg)
    base_ckpt = UngovernedBaselineSLM(cfg)
    copy_governed_weights_to_baseline(gov_ref, base_ref)
    copy_governed_weights_to_baseline(gov_ref, base_ckpt)
    base_ckpt.enable_gradient_checkpointing(True)

    ids = torch.randint(4, cfg.vocab_size, (2, 16))
    ids[:, 0] = 1
    tgts = torch.randint(4, cfg.vocab_size, (2, 16))
    t_med = Ticket.for_training(reg, "medical")
    prov = [[0] + [reg.bit("medical")] * 15 for _ in range(2)]

    # Governed gradient parity
    gov_ref.train()
    gov_ckpt.train()
    F.cross_entropy(gov_ref(ids, t_med, token_prov=prov).logits.reshape(-1, cfg.vocab_size), tgts.reshape(-1)).backward()
    F.cross_entropy(gov_ckpt(ids, t_med, token_prov=prov).logits.reshape(-1, cfg.vocab_size), tgts.reshape(-1)).backward()
    for (n1, p1), (n2, p2) in zip(gov_ref.named_parameters(), gov_ckpt.named_parameters()):
        if p1.grad is not None:
            assert float((p1.grad - p2.grad).abs().max().item()) < 1e-5, f"Grad mismatch at {n1}"

    # Baseline gradient parity
    base_ref.train()
    base_ckpt.train()
    F.cross_entropy(base_ref(ids, active_experts=("medical",)).reshape(-1, cfg.vocab_size), tgts.reshape(-1)).backward()
    F.cross_entropy(base_ckpt(ids, active_experts=("medical",)).reshape(-1, cfg.vocab_size), tgts.reshape(-1)).backward()
    for (n1, p1), (n2, p2) in zip(base_ref.named_parameters(), base_ckpt.named_parameters()):
        if p1.grad is not None:
            assert float((p1.grad - p2.grad).abs().max().item()) < 1e-5, f"Base grad mismatch at {n1}"


def test_heldout_document_split_is_disjoint():
    src = SyntheticCompartmentSource(seed=42)
    docs = list(src.iter_texts("public", max_docs=200))
    train_docs = {d for d in docs if doc_belongs_to_split(d, "train", val_mod=10)}
    val_docs = {d for d in docs if doc_belongs_to_split(d, "val", val_mod=10)}
    assert len(train_docs) > 0
    assert len(val_docs) > 0
    assert train_docs.isdisjoint(val_docs)
    assert len(train_docs) + len(val_docs) == len(set(docs))
