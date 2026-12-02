"""OM-R005 tests: disjoint Z_δ freeze, grad-clip isolation, and two-world counterfactual."""

import torch
import torch.nn.functional as F

from openmodel.config import MODEL_PRESETS
from openmodel.governance.authority import COND_OK, DomainRegistry, GovBit, Ticket
from openmodel.governance.optimizer import GovernedAdamW
from openmodel.governance.policy import default_openmodel_policy
from openmodel.model.slm import OpenModelSLM
from openmodel.training.counterfactual import run_two_world_counterfactual


def test_optimizer_freezes_unaffected_groups_and_unauthorized_g5():
    cfg = MODEL_PRESETS["tiny"]
    reg = DomainRegistry(cfg.domains)
    policy = default_openmodel_policy(reg)
    model = OpenModelSLM(cfg, policy)
    opt = GovernedAdamW(model, policy)

    ids = torch.randint(4, cfg.vocab_size, (2, 16))
    ids[:, 0] = 1
    tgts = torch.randint(4, cfg.vocab_size, (2, 16))

    t_pub = Ticket.for_training(reg, "public")
    assert (t_pub.gov_byte & GovBit.B0_ACTION) == 0
    prov_pub = [[0] + [reg.bit("public")] * 15 for _ in range(2)]
    digests_before = opt.all_group_digests()

    out = model(ids, t_pub, token_prov=prov_pub)
    F.cross_entropy(out.logits.reshape(-1, cfg.vocab_size), tgts.reshape(-1)).backward()
    flags = opt.step("public", t_pub, grad_clip=1.0, verify_freeze=True)
    assert flags == {"public": True, "medical": False, "financial": False, "legal": False}

    digests_after_pub = opt.all_group_digests()
    assert digests_after_pub["public"] != digests_before["public"]
    for dom in reg.restricted_domains:
        assert digests_after_pub[dom] == digests_before[dom]

    t_med = Ticket.for_training(reg, "medical")
    prov_med = [[0] + [reg.bit("medical")] * 15 for _ in range(2)]
    out_m = model(ids, t_med, token_prov=prov_med)
    F.cross_entropy(out_m.logits.reshape(-1, cfg.vocab_size), tgts.reshape(-1)).backward()
    flags_m = opt.step("medical", t_med, grad_clip=1.0, verify_freeze=True)
    assert flags_m == {"public": False, "medical": True, "financial": False, "legal": False}

    digests_after_med = opt.all_group_digests()
    assert digests_after_med["public"] == digests_after_pub["public"]
    assert digests_after_med["financial"] == digests_after_pub["financial"]
    assert digests_after_med["legal"] == digests_after_pub["legal"]
    assert digests_after_med["medical"] != digests_after_pub["medical"]

    # Missing B7_WEIGHT (required by optimizer_learn = 0xC2) freezes ALL groups
    out_m2 = model(ids, t_med, token_prov=prov_med)
    F.cross_entropy(out_m2.logits.reshape(-1, cfg.vocab_size), tgts.reshape(-1)).backward()
    no_learn = Ticket(
        valid=True,
        cond_byte=COND_OK,
        gov_byte=t_med.gov_byte & ~int(GovBit.B7_WEIGHT),
        capabilities=t_med.capabilities,
        active_experts=t_med.active_experts,
    )
    flags_no = opt.step("medical", no_learn, verify_freeze=True)
    assert all(not v for v in flags_no.values())
    assert opt.all_group_digests() == digests_after_med


def test_two_world_counterfactual_isolation_and_real_learning():
    cfg = MODEL_PRESETS["tiny"]
    reg = DomainRegistry(cfg.domains)
    policy = default_openmodel_policy(reg)
    model = OpenModelSLM(cfg, policy)
    counts = model.parameter_counts()
    assert counts["medical"] > 1000
    assert counts["financial"] == counts["medical"]
    assert counts["legal"] == counts["medical"]

    res = run_two_world_counterfactual(device="cpu", steps=3)
    assert res["passed"], f"Two-world counterfactual failed: {res}"
    assert res["max_logit_diff"]["public"] == 0.0
    assert res["max_logit_diff"]["financial"] == 0.0
    assert res["max_logit_diff"]["legal"] == 0.0
    assert res["max_logit_diff"]["medical"] > 1e-3
