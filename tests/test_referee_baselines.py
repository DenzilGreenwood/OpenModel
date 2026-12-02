"""Tests for Referee Baselines: Arm E (Frozen + App-Layer RBAC Wrapper) & Tiwari et al. (2024) Modular IFC."""

import torch

from openmodel.config import MODEL_PRESETS
from openmodel.governance.authority import DomainRegistry, Ticket
from openmodel.governance.policy import default_openmodel_policy
from openmodel.governance.sentinel import is_denied
from openmodel.governance.verification import _check_module_hierarchy_and_masks, audit_static_graph
from openmodel.model.baseline import UngovernedBaselineSLM, copy_governed_weights_to_baseline
from openmodel.model.baselines_referee import (
    BaselineKVCache,
    FrozenAppLayerWrapper,
    TiwariModularIFCSLM,
    copy_governed_weights_to_tiwari,
    forward_baseline_with_kv,
)
from openmodel.model.slm import OpenModelSLM


def test_arm_e_app_wrapper_retain_leaks_and_strict_flush_isolates():
    cfg = MODEL_PRESETS["tiny"]
    reg = DomainRegistry(cfg.domains)
    policy = default_openmodel_policy(reg)
    torch.manual_seed(7)
    gov = OpenModelSLM(cfg, policy)
    base = UngovernedBaselineSLM(cfg)
    copy_governed_weights_to_baseline(gov, base)
    gov.eval()
    base.eval()

    wrapper = FrozenAppLayerWrapper(base, reg)
    wrapper.freeze_shared_parameters()
    for name, p in base.named_parameters():
        if ".experts." not in name:
            assert not p.requires_grad

    # 1. Outer RBAC rejects unauthorized expert invocation cleanly
    pub_t = Ticket.for_public_inference(reg)
    med_t = Ticket.for_domain_inference(reg, ["public", "medical"], active_experts=["medical"])
    probe = torch.randint(4, cfg.vocab_size, (1, 6))
    assert is_denied(wrapper.forward_guarded(probe, pub_t, requested_experts=("medical",)))

    # 2. World A vs World B mid-session privilege downgrade counterfactual
    bos = torch.tensor([[cfg.bos_token_id]], dtype=torch.long)
    pub_pre = torch.randint(4, cfg.vocab_size, (1, 4))
    med_a = torch.randint(4, cfg.vocab_size, (1, 4))
    med_b = torch.randint(4, cfg.vocab_size, (1, 4)) + 1
    med_b = med_b.clamp(max=cfg.vocab_size - 1)
    query = torch.randint(4, cfg.vocab_size, (1, 3))

    prefill_a = torch.cat([bos, pub_pre, med_a], dim=1)
    prefill_b = torch.cat([bos, pub_pre, med_b], dim=1)
    clean_pub = torch.cat([bos, pub_pre], dim=1)

    # Arm E1 (cache-retain) LEAKS restricted KV / BOS states across worlds!
    e1_a, reprefill_e1 = wrapper.downgrade_and_continue(
        prefill_a, clean_pub, query, med_t, pub_t, ("medical",), strict_cache_flush=False
    )
    e1_b, _ = wrapper.downgrade_and_continue(
        prefill_b, clean_pub, query, med_t, pub_t, ("medical",), strict_cache_flush=False
    )
    assert reprefill_e1 == 0
    assert float((e1_a - e1_b).abs().max().item()) > 1e-4

    # Arm E2 (strict flush + re-prefill) achieves 0.0 world diff, at O(L_pub) re-prefill cost
    e2_a, reprefill_e2 = wrapper.downgrade_and_continue(
        prefill_a, clean_pub, query, med_t, pub_t, ("medical",), strict_cache_flush=True
    )
    e2_b, _ = wrapper.downgrade_and_continue(
        prefill_b, clean_pub, query, med_t, pub_t, ("medical",), strict_cache_flush=True
    )
    assert reprefill_e2 == int(clean_pub.shape[1])
    assert float((e2_a - e2_b).abs().max().item()) == 0.0

    # 3. Structural graph check: bare UngovernedBaselineSLM fails module hierarchy / OM-R003
    #    whereas OpenModelSLM passes OM-R003 with verified op-mask Aten ops
    gov_audit = audit_static_graph(gov, pub_t, seq_len=6, device="cpu")
    assert gov_audit.passed and gov_audit.audited_ops > 0
    base_violations, _ = _check_module_hierarchy_and_masks(base)
    assert len(base_violations) > 0


def test_tiwari_modular_ifc_parity_and_bos_gap():
    cfg = MODEL_PRESETS["tiny"]
    reg = DomainRegistry(cfg.domains)
    policy = default_openmodel_policy(reg)
    torch.manual_seed(11)
    gov = OpenModelSLM(cfg, policy)
    tiwari = TiwariModularIFCSLM(cfg, reg)
    copy_governed_weights_to_tiwari(gov, tiwari)
    gov.eval()
    tiwari.eval()

    ids = torch.tensor([[cfg.bos_token_id, 12, 18, 25]], dtype=torch.long)
    pub_mask = reg.bit("public")
    med_mask = reg.bit("public") | reg.bit("medical")

    # Step-0 exact parity on public-only path
    t_pub = Ticket.for_public_inference(reg)
    with torch.no_grad():
        g_logits = gov(ids, t_pub, token_prov=[[0, pub_mask, pub_mask, pub_mask]]).logits
        t_logits = tiwari(ids, clearance_mask=pub_mask, requested_experts=())
    assert float((g_logits - t_logits).abs().max().item()) < 1e-5

    # Unauthorized medical clearance denied
    assert is_denied(tiwari(ids, clearance_mask=pub_mask, requested_experts=("medical",)))

    # Perturb medical expert weights: OpenModel isolates <BOS> K/V (0.0 diff), whereas
    # Tiwari-style modular IFC without non_bos_mask shifts <BOS> K/V (> 0.0) under medical session!
    kv_before = BaselineKVCache(len(tiwari.backbone.blocks))
    with torch.no_grad():
        _ = forward_baseline_with_kv(tiwari.backbone, ids, active_experts=("medical",), kv_cache=kv_before)
        bos_k_before = kv_before.entries[-1].k[:, :, :1, :].clone()

        for n, p in tiwari.backbone.named_parameters():
            if ".experts.medical." in n:
                p.add_(0.25)

        kv_after = BaselineKVCache(len(tiwari.backbone.blocks))
        _ = forward_baseline_with_kv(tiwari.backbone, ids, active_experts=("medical",), kv_cache=kv_after)
        bos_k_after = kv_after.entries[-1].k[:, :, :1, :].clone()

    assert float((bos_k_after - bos_k_before).abs().max().item()) > 1e-4
