"""OM-R001 tests: canonical GovBit masks, DENIED absorption, cond_byte 0x7F, absent vs denied."""

import torch

from openmodel.config import MODEL_PRESETS
from openmodel.governance.authority import (
    COND_OK,
    DomainRegistry,
    GovBit,
    INFERENCE_EXPERT_MASK,
    INFERENCE_PUBLIC_MASK,
    OP_MASK_REGISTRY,
    TRAIN_MASK,
    Ticket,
)
from openmodel.governance.policy import default_openmodel_policy
from openmodel.governance.primitives import GovernedLinear
from openmodel.governance.sentinel import DENIED, is_denied
from openmodel.model.slm import OpenModelSLM


def test_canonical_masks_exclude_b0_from_train_and_inference():
    assert INFERENCE_PUBLIC_MASK == 0xF6
    assert INFERENCE_EXPERT_MASK == 0xFE
    assert TRAIN_MASK == 0xF6
    assert (TRAIN_MASK & GovBit.B0_ACTION) == 0
    assert (INFERENCE_PUBLIC_MASK & GovBit.B0_ACTION) == 0
    assert (INFERENCE_EXPERT_MASK & GovBit.B0_ACTION) == 0
    assert OP_MASK_REGISTRY["attn_proj"] == 0xF2
    assert OP_MASK_REGISTRY["attn_compute"] == 0x72
    assert OP_MASK_REGISTRY["shared_ffn"] == 0xD2
    assert OP_MASK_REGISTRY["expert_ffn"] == 0xDA
    assert OP_MASK_REGISTRY["rmsnorm"] == 0xD2
    assert OP_MASK_REGISTRY["residual_add"] == 0x52
    assert OP_MASK_REGISTRY["embedding"] == 0xC6
    assert OP_MASK_REGISTRY["lm_head"] == 0xC6
    assert OP_MASK_REGISTRY["token_select"] == 0x06


def test_denied_sentinel_and_linear_non_eager_gate():
    lin = GovernedLinear(
        8,
        4,
        req_mask=OP_MASK_REGISTRY["shared_ffn"],
        req_domains_mask=1,
        op_name="shared_ffn",
    )
    x = torch.randn(2, 8)

    ok = Ticket(valid=True, cond_byte=COND_OK, gov_byte=INFERENCE_PUBLIC_MASK, capabilities=1)
    out = lin(x, ok)
    assert not is_denied(out)
    assert out.shape == (2, 4)
    assert lin.dispatch_count == 1
    assert lin.denial_count == 0

    lin.reset_counters()
    assert is_denied(lin(DENIED, ok))
    assert lin.dispatch_count == 0
    assert lin.denial_count == 1

    for bad_cond in (0xFF, 0x7E, 0x00):
        lin.reset_counters()
        bad = Ticket(valid=True, cond_byte=bad_cond, gov_byte=0xFF, capabilities=1)
        assert is_denied(lin(x, bad))
        assert lin.dispatch_count == 0
        assert lin.denial_count == 1

    for bad_t in (
        Ticket(valid=False, cond_byte=COND_OK, gov_byte=0xFF, capabilities=1),
        Ticket(valid=True, cond_byte=COND_OK, gov_byte=int(GovBit.B4_LAYER), capabilities=1),
        Ticket(valid=True, cond_byte=COND_OK, gov_byte=0xFF, capabilities=0),
    ):
        lin.reset_counters()
        assert is_denied(lin(x, bad_t))
        assert lin.dispatch_count == 0


def test_absent_vs_denied_expert_branches():
    cfg = MODEL_PRESETS["tiny"]
    registry = DomainRegistry(cfg.domains)
    policy = default_openmodel_policy(registry)
    model = OpenModelSLM(cfg, policy)

    ids = torch.tensor([[1, 10, 11, 12]], dtype=torch.long)
    prov = [[0, 1, 1, 1]]

    model.reset_counters()
    t_pub = Ticket.for_public_inference(registry)
    assert t_pub.gov_byte == 0xF6
    out_pub = model(ids, t_pub, token_prov=prov)
    assert not out_pub.denied
    counts_pub = model.total_dispatch_counts()
    assert counts_pub["dispatches"]["public"] > 0
    assert counts_pub["dispatches"]["medical"] == 0
    assert counts_pub["denials"]["medical"] == 0

    model.reset_counters()
    t_denied = Ticket(
        valid=True,
        cond_byte=COND_OK,
        gov_byte=INFERENCE_EXPERT_MASK,
        capabilities=registry.bit("public"),
        active_experts=registry.bit("medical"),
    )
    out_denied = model(ids, t_denied, token_prov=prov, return_sentinel=True)
    assert is_denied(out_denied)
    counts_denied = model.total_dispatch_counts()
    assert counts_denied["dispatches"]["medical"] == 0
    assert counts_denied["denials"]["medical"] > 0

    model.reset_counters()
    t_med = Ticket.for_domain_inference(registry, ["public", "medical"], active_experts=["medical"])
    assert t_med.gov_byte == 0xFE
    out_med = model(ids, t_med, token_prov=prov)
    assert not out_med.denied
    counts_med = model.total_dispatch_counts()
    assert counts_med["dispatches"]["medical"] > 0
