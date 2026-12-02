"""Tests for OM-R005 Tiered Freeze Auditor: Merkle separation, 4 tamper scenarios, and async stream."""

import math
import pytest
import torch

from openmodel.config import MODEL_PRESETS
from openmodel.governance.auditor import (
    TieredFreezeAuditor,
    calibrate_shard_mb,
    compute_merkle_root,
    gpu_noncrypto_fingerprint,
    merkle_inclusion_proof,
    verify_merkle_inclusion_proof,
)
from openmodel.governance.authority import DomainRegistry, Ticket
from openmodel.governance.optimizer import GovernedAdamW
from openmodel.governance.policy import default_openmodel_policy
from openmodel.model.slm import OpenModelSLM


def test_merkle_domain_separation_and_inclusion_proofs():
    leaves = [f"{i:064x}" for i in range(1, 8)]
    root = compute_merkle_root(leaves)
    for idx, leaf in enumerate(leaves):
        proof = merkle_inclusion_proof(leaves, idx)
        assert verify_merkle_inclusion_proof(leaf, proof, root)
        # Tampered leaf fails
        bad_leaf = "f" * 64 if leaf != "f" * 64 else "0" * 64
        assert not verify_merkle_inclusion_proof(bad_leaf, proof, root)

    # Second preimage check: hashing (bytes(h0) + bytes(h1)) as a leaf (0x00) vs internal node (0x01) must differ
    from openmodel.governance.auditor import _sha256_leaf
    concat_payload = bytes.fromhex(leaves[0]) + bytes.fromhex(leaves[1])
    assert _sha256_leaf("public", 0, len(concat_payload), concat_payload) != compute_merkle_root(leaves[:2])
    assert 1.0 <= calibrate_shard_mb(step_ms=326.0, target_overhead_pct=3.0, measured_gbps=6.0) <= 64.0


def _build_small_auditor(
    device: str = "cpu",
    shard_mb: float = 0.05,
    async_mode: bool = False,
    spot_check_shards: int = 0,
):
    cfg = MODEL_PRESETS["tiny"]
    reg = DomainRegistry(cfg.domains)
    policy = default_openmodel_policy(reg)
    model = OpenModelSLM(cfg, policy).to(device)
    opt = GovernedAdamW(model, policy, lr_by_domain={"public": 1e-3, "medical": 1e-3})
    aud = opt.create_tiered_auditor(
        shard_mb=shard_mb,
        shards_per_audit=1,
        spot_check_shards=spot_check_shards,
        num_workers=2,
        async_mode=async_mode,
        seed=42,
    )
    return cfg, reg, model, opt, aud


def test_four_tamper_scenarios_separated():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    _, reg, model, opt, aud = _build_small_auditor(device=dev, shard_mb=0.05)
    try:
        # 1. In-place under no_grad -> caught IMMEDIATELY at step 1 by Tier 1 _version (and Tier 2)
        aud.seal_frozen_domains(["public"])
        with torch.no_grad():
            opt.partitions["public"].params[0].add_(1e-4)
        res = aud.audit_step(["public"], run_tier1=True, run_tier2=True, raise_on_violation=False)
        assert not res["passed"]
        assert not res["tier1_passed"]

        # 2. Raw `.data` write -> Tier 1 `_version` explicitly MISSES it; Tier 2 rolling sweep + boundary CATCHES it!
        aud.seal_frozen_domains(["public"])
        cov = aud.coverage_stats("public", audit_every=1)
        m_shards = cov["shard_count_M"]
        assert m_shards >= 6, f"Expected >= 6 shards for tiny public compartment, got {m_shards}"

        # Mutate the last param via `.data` (does not bump _version!)
        opt.partitions["public"].params[-1].data.add_(1e-3)
        t1_only = aud.audit_step(["public"], run_tier1=True, run_tier2=False, raise_on_violation=False)
        assert t1_only["tier1_passed"], "Raw .data write unexpectedly bumped _version"

        # Rolling sweep over <= M audits guaranteed to hit the mutated shard
        caught_sweep = False
        for _ in range(m_shards):
            r = aud.audit_step(["public"], run_tier1=False, run_tier2=True, raise_on_violation=False)
            if not r["tier2_passed"]:
                caught_sweep = True
                break
        assert caught_sweep, "Tier 2 round-robin sweep failed to catch .data mutation within M audits"
        b_res = aud.verify_boundary(["public"], raise_on_violation=False)
        assert not b_res["passed"]

        # 3. Mutate-then-restore under no_grad -> Tier 2 hashes match (misses it!), Tier 1 `_version` CATCHES it!
        aud.seal_frozen_domains(["public"])
        p_test = opt.partitions["public"].params[1]
        orig = p_test.detach().clone()
        with torch.no_grad():
            p_test.add_(0.25)
            p_test.copy_(orig)  # exact same bytes restored!
        t2_only = aud.audit_step(["public"], run_tier1=False, run_tier2=True, raise_on_violation=False)
        assert t2_only["tier2_passed"], "Tier 2 bytes differed after exact restore"
        t1_res = aud.audit_step(["public"], run_tier1=True, run_tier2=False, raise_on_violation=False)
        assert not t1_res["tier1_passed"], "Tier 1 should catch mutate-then-restore via _version"

        # 4. Benign in-place no-op increments _version (documented Tier 1 false-alarm sensitivity)
        aud.seal_frozen_domains(["public"])
        with torch.no_grad():
            opt.partitions["public"].params[2].add_(0.0)
        noop_res = aud.audit_step(["public"], run_tier1=True, run_tier2=False, raise_on_violation=False)
        assert not noop_res["tier1_passed"]

        # Non-cryptographic GPU fingerprint helper sanity check
        fp1 = gpu_noncrypto_fingerprint(opt.partitions["public"])
        assert fp1["non_cryptographic"] is True
        assert fp1["fingerprint"] > 0.0
    finally:
        aud.close()


def test_single_shard_spot_check_probability_and_double_buffered_async():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    async_ok = torch.cuda.is_available()
    _, reg, model, opt, aud = _build_small_auditor(
        device=dev, shard_mb=0.05, async_mode=async_ok, spot_check_shards=1
    )
    try:
        frozen = ["public", "financial", "legal"]
        aud.seal_frozen_domains(frozen)
        cov = aud.coverage_stats("public", audit_every=1)
        m = cov["shard_count_M"]
        analytical = TieredFreezeAuditor.spot_check_detection_probability(1.0 / m, num_spot_audits=m, spot_shards_per_audit=1)
        assert math.isclose(analytical, 1.0 - (1.0 - 1.0 / m) ** m, rel_tol=1e-9)

        # Run 20 clean async/sync steps while training medical -> zero errors, buffers stay valid
        med_t = Ticket.for_training(reg, "medical")
        ids = torch.randint(4, 2000, (1, 16), device=dev)
        ids[:, 0] = 1
        prov = [[0] + [reg.bit("medical")] * 15]
        model.train()
        for _ in range(20):
            out = model(ids, med_t, token_prov=prov)
            out.logits.sum().backward()
            opt.step("medical", med_t, grad_clip=1.0, tiered_audit=True)
        b_clean = aud.verify_boundary(frozen, raise_on_violation=False)
        assert b_clean["passed"], f"Clean boundary seal failed: {b_clean}"

        # Now inject mid-run `.data` tamper in async mode and ensure flush_async / verify_boundary raises!
        opt.partitions["public"].params[-1].data.add_(1e-2)
        with pytest.raises(RuntimeError, match="VIOLATION"):
            for _ in range(m + 2):
                out = model(ids, med_t, token_prov=prov)
                out.logits.sum().backward()
                opt.step("medical", med_t, grad_clip=1.0, tiered_audit=True)
            aud.flush_async()
            aud.verify_boundary(frozen, raise_on_violation=True)
    finally:
        aud.close()


def test_slm_1b_preset_config():
    cfg = MODEL_PRESETS["slm-1b"]
    assert cfg.d_model == 1536
    assert cfg.n_layers == 24
    assert cfg.n_heads == 24
    assert cfg.d_ff == 3328
    assert cfg.expert_d_ff == 1280
    assert cfg.head_dim == 64
    assert cfg.vocab_size == 16384


def test_offload_frozen_optimizer_states_preserves_digest_and_resumes():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = MODEL_PRESETS["tiny"]
    reg = DomainRegistry(cfg.domains)
    policy = default_openmodel_policy(reg)
    model = OpenModelSLM(cfg, policy).to(dev)
    opt = GovernedAdamW(model, policy, lr_by_domain={"public": 1e-3, "medical": 1e-3})

    # 1. Run 1 public step to populate public AdamW moments
    pub_t = Ticket.for_training(reg, "public")
    ids = torch.randint(4, cfg.vocab_size, (1, 16), device=dev)
    ids[:, 0] = 1
    pub_prov = [[0] + [reg.bit("public")] * 15]
    model.train()
    opt.set_requires_grad_for_stage("public")
    out = model(ids, pub_t, token_prov=pub_prov)
    out.logits.sum().backward()
    opt.step("public", pub_t, grad_clip=1.0)

    dig_before = opt.group_state_digest("public")
    moved = opt.offload_frozen_optimizer_states("medical")
    if dev == "cuda":
        assert moved["public"] > 0
        for p in opt.partitions["public"].params:
            st = opt.optimizers["public"].state.get(p, {})
            if "exp_avg" in st:
                assert st["exp_avg"].device.type == "cpu"
                assert st["exp_avg_sq"].device.type == "cpu"
    assert opt.group_state_digest("public") == dig_before

    # 2. Run 2 medical steps with async TieredFreezeAuditor while public moments live on CPU
    aud = opt.create_tiered_auditor(
        shard_mb=0.05,
        shards_per_audit=1,
        num_workers=2,
        async_mode=(dev == "cuda"),
    )
    try:
        frozen = ["public", "financial", "legal"]
        aud.seal_frozen_domains(frozen)
        med_t = Ticket.for_training(reg, "medical")
        med_prov = [[0] + [reg.bit("medical")] * 15]
        opt.set_requires_grad_for_stage("medical")
        for _ in range(2):
            out = model(ids, med_t, token_prov=med_prov)
            out.logits.sum().backward()
            opt.step("medical", med_t, grad_clip=1.0, verify_freeze=True, tiered_audit=True)
        aud.flush_async()
        b_res = aud.verify_boundary(["public"])
        assert b_res["passed"]
        assert opt.group_state_digest("public") == dig_before
    finally:
        aud.close()

    # 3. Reload public optimizer state and resume public training cleanly
    reloaded = opt.reload_optimizer_state("public")
    if dev == "cuda":
        assert reloaded > 0
        for p in opt.partitions["public"].params:
            st = opt.optimizers["public"].state.get(p, {})
            if "exp_avg" in st:
                assert st["exp_avg"].device.type == "cuda"
            if "step" in st and isinstance(st["step"], torch.Tensor):
                assert st["step"].device.type == "cpu"

    opt.set_requires_grad_for_stage("public")
    out2 = model(ids, pub_t, token_prov=pub_prov)
    out2.logits.sum().backward()
    opt.step("public", pub_t, grad_clip=1.0)

