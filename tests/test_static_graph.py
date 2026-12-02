"""OM-R003 tests: multi-config torch.export graph audit and op-mask registry enforcement."""

from openmodel.config import MODEL_PRESETS
from openmodel.governance.authority import DomainRegistry, Ticket
from openmodel.governance.policy import default_openmodel_policy
from openmodel.governance.verification import audit_all_ticket_configurations, audit_static_graph
from openmodel.model.slm import OpenModelSLM


def test_multi_config_static_graph_audit_and_mask_records():
    cfg = MODEL_PRESETS["tiny"]
    reg = DomainRegistry(cfg.domains)
    policy = default_openmodel_policy(reg)
    model = OpenModelSLM(cfg, policy)

    multi = audit_all_ticket_configurations(model, policy=policy, seq_len=16, device="cpu")
    assert multi.passed
    assert set(multi.configs.keys()) == {
        "public_only",
        "expert_medical",
        "expert_financial",
        "expert_legal",
        "all_experts",
    }
    assert multi.configs["public_only"].authorized_config["gov_byte"] == "0xf6"
    assert multi.configs["all_experts"].authorized_config["gov_byte"] == "0xfe"
    assert all(rec["mask_matches"] for rec in multi.configs["all_experts"].op_mask_records)
    assert multi.configs["all_experts"].audited_ops > multi.configs["public_only"].audited_ops


def test_static_graph_audit_detects_mask_mismatch():
    cfg = MODEL_PRESETS["tiny"]
    reg = DomainRegistry(cfg.domains)
    policy = default_openmodel_policy(reg)
    model = OpenModelSLM(cfg, policy)

    # Tamper q_proj req_mask away from 0xF2
    model.blocks[0].attn.q_proj.req_mask = 0x9D
    rep = audit_static_graph(model, ticket=Ticket.for_public_inference(reg), seq_len=16, device="cpu")
    assert not rep.passed
    assert any("0x9d" in v for v in rep.violations)
