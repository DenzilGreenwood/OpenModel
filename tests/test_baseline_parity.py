"""UngovernedBaselineSLM exact parameter parity & document-level held-out split disjointness."""

import torch
import torch.nn.functional as F

from openmodel.config import MODEL_PRESETS
from openmodel.data.governed_loader import SyntheticCompartmentSource, doc_belongs_to_split
from openmodel.governance.authority import DomainRegistry
from openmodel.governance.policy import default_openmodel_policy
from openmodel.model.baseline import UngovernedBaselineSLM
from openmodel.model.slm import OpenModelSLM


def test_baseline_exact_parameter_parity():
    for preset_name in ("tiny", "slm-35m"):
        cfg = MODEL_PRESETS[preset_name]
        reg = DomainRegistry(cfg.domains)
        policy = default_openmodel_policy(reg)
        gov = OpenModelSLM(cfg, policy)
        base = UngovernedBaselineSLM(cfg)
        assert gov.parameter_counts()["total"] == base.parameter_count()


def test_baseline_forward_and_backward_smoke():
    cfg = MODEL_PRESETS["tiny"]
    base = UngovernedBaselineSLM(cfg)
    ids = torch.randint(4, cfg.vocab_size, (2, 16))
    tgts = torch.randint(4, cfg.vocab_size, (2, 16))
    logits = base(ids, active_experts=("medical",))
    loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), tgts.reshape(-1))
    loss.backward()
    assert logits.shape == (2, 16, cfg.vocab_size)


def test_heldout_document_split_is_disjoint():
    src = SyntheticCompartmentSource(seed=42)
    docs = list(src.iter_texts("public", max_docs=200))
    train_docs = {d for d in docs if doc_belongs_to_split(d, "train", val_mod=10)}
    val_docs = {d for d in docs if doc_belongs_to_split(d, "val", val_mod=10)}
    assert len(train_docs) > 0
    assert len(val_docs) > 0
    assert train_docs.isdisjoint(val_docs)
    assert len(train_docs) + len(val_docs) == len(set(docs))
