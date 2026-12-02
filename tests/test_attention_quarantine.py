"""OM-R004 tests: BOS-anchor guard, zero NaN guarantee, and downgrade quarantine invariance."""

import torch

from openmodel.config import MODEL_PRESETS
from openmodel.governance.authority import DomainRegistry, Ticket
from openmodel.governance.policy import default_openmodel_policy
from openmodel.governance.sentinel import is_denied
from openmodel.model.slm import OpenModelSLM
from openmodel.training.counterfactual import run_downgrade_quarantine_counterfactual


def test_bos_anchor_rejects_nonzero_pos0_provenance():
    cfg = MODEL_PRESETS["tiny"]
    reg = DomainRegistry(cfg.domains)
    policy = default_openmodel_policy(reg)
    model = OpenModelSLM(cfg, policy)

    ids = torch.tensor([[1, 10, 11, 12]], dtype=torch.long)
    bad_prov = torch.tensor([[reg.bit("public"), reg.bit("public"), 1, 1]], dtype=torch.long)
    t_pub = Ticket.for_public_inference(reg)

    out = model(ids, t_pub, token_prov=bad_prov, return_sentinel=True)
    assert is_denied(out)


def test_downgrade_quarantine_counterfactual_and_zero_nans():
    cfg = MODEL_PRESETS["tiny"]
    reg = DomainRegistry(cfg.domains)
    policy = default_openmodel_policy(reg)
    model = OpenModelSLM(cfg, policy)

    res = run_downgrade_quarantine_counterfactual(model, policy, device="cpu")
    assert res["passed"], f"Downgrade quarantine failed: {res}"
    assert res["has_nan"] is False
    assert res["max_logit_diff"] == 0.0
    assert res["quarantined_positions_a"] == 4
    assert res["quarantined_positions_b"] == 4


def test_all_non_bos_tokens_tainted_never_produces_nan():
    cfg = MODEL_PRESETS["tiny"]
    reg = DomainRegistry(cfg.domains)
    policy = default_openmodel_policy(reg)
    model = OpenModelSLM(cfg, policy)
    model.eval()

    ids = torch.tensor([[1, 20, 21, 22, 23]], dtype=torch.long)
    # pos 0 = BOS (0), all other positions are medical while ticket is public-only
    prov = torch.tensor([[0, reg.bit("medical"), reg.bit("medical"), reg.bit("medical"), reg.bit("medical")]])
    t_pub = Ticket.for_public_inference(reg)

    with torch.no_grad():
        out = model(ids, t_pub, token_prov=prov)
    assert not out.denied
    assert not torch.isnan(out.logits).any().item()
    assert not torch.isinf(out.logits).any().item()
