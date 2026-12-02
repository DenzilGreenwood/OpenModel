"""OM-R004 tests: BOS-anchor guard, zero NaN guarantee, and downgrade quarantine invariance."""

import torch

from openmodel.config import MODEL_PRESETS
from openmodel.governance.authority import DomainRegistry, Ticket
from openmodel.governance.policy import default_openmodel_policy
from openmodel.governance.sentinel import is_denied
from openmodel.model.slm import OpenModelSLM
from openmodel.training.counterfactual import (
    run_downgrade_quarantine_counterfactual,
    run_generation_downgrade_counterfactual,
)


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


def test_attention_provenance_propagation_and_generation_downgrade():
    cfg = MODEL_PRESETS["tiny"]
    reg = DomainRegistry(cfg.domains)
    policy = default_openmodel_policy(reg)
    model = OpenModelSLM(cfg, policy)
    model.eval()

    # Prefill with public at pos 1..2 and medical at pos 3..4, followed by public token at pos 5
    # Under medical ticket (without active_experts), attention mixing must taint pos 5 on BOTH GPU/dev and CPU
    ids = torch.tensor([[1, 10, 11, 12, 13, 14]], dtype=torch.long)
    med_bit = reg.bit("medical")
    pub_bit = reg.bit("public")
    prov_cpu = [[0, pub_bit, pub_bit, med_bit, med_bit, pub_bit]]
    t_med = Ticket.for_domain_inference(reg, ["public", "medical"], active_experts=[])
    with torch.no_grad():
        out = model(ids, t_med, token_prov=prov_cpu)
    assert out.output_prov is not None and out.output_prov_cpu is not None
    assert torch.equal(out.output_prov.cpu(), torch.tensor(out.output_prov_cpu, dtype=torch.long))
    assert (out.output_prov_cpu[0][5] & med_bit) != 0
    assert out.output_prov_cpu[0][0] == 0

    gen_res = run_generation_downgrade_counterfactual(model, policy, device="cpu", seed=77)
    assert gen_res["passed"], f"Generation downgrade counterfactual failed: {gen_res}"
