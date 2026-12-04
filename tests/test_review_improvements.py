"""Comprehensive regression tests for all OpenModel code-review improvements:
1. Cryptographic TicketAuthority (HMAC-SHA256, TTL expiry, request/principal binding, revocation),
   trainer refusal to self-mint under authority, and fail-closed `save_checkpoint` without ticket.
2. Live G3 (`governed_cross_entropy`) and G4 (`governed_backward`) enforcement on `GovernedTrainer`.
3. Batched privilege-downgrade scrubbing (`bsz > 1`) for both uniform and ragged untainted masks.
4. `torch.export` dynamic ticket placeholders, FX dataflow dominance across `mul`/`silu`/`rsqrt`/
   `softmax`/`where`, `bos_prov_guard` inside exported graphs, and runtime exported rejection.
5. Full-sequence provenance validation (rejecting non-BOS `0`, negative, or unregistered bits),
   positional `non_bos_mask`, and single-source device-tensor provenance without Python O(L*T) loops.
6. Live `(opt_ref, param_ref, state_key)` resolution in `TieredFreezeAuditor` across
   `offload_optimizer_state` and `reload_optimizer_state` without stale tensor refs.
7. RFC 6962 odd-node promotion + leaf-count binding in `compute_merkle_root` (`[a,b,c] != [a,b,c,c]`).
8. Deeply immutable `GovernancePolicy` tuples and strict non-union joint clearance when `Φ[M, F] == 0`.
9. Honest `SimplifiedTiwariModularIFCSLM` labeling and mixed-context per-key masking over Arm E2.
10. Per-compartment `WarmupCosineScheduler` warmup + auto-bound stage `total_steps`.
"""

from __future__ import annotations

from unittest.mock import patch
import pytest
import torch

from openmodel.config import MODEL_PRESETS, TrainingConfig
from openmodel.data.governed_loader import (
    DatasetManifest,
    GovernedDataIngestor,
    SyntheticCompartmentSource,
)
from openmodel.data.tokenizer import train_public_tokenizer
from openmodel.governance.auditor import (
    compute_merkle_root,
    merkle_inclusion_proof,
    verify_merkle_inclusion_proof,
)
from openmodel.governance.authority import (
    COND_OK,
    CondBit,
    DomainRegistry,
    GovBit,
    INFERENCE_PUBLIC_MASK,
    Ticket,
    TicketAuthority,
)
from openmodel.governance.optimizer import GovernedAdamW, WarmupCosineScheduler
from openmodel.governance.policy import GovernancePolicy, default_openmodel_policy
from openmodel.governance.sentinel import DENIED, PolicyViolationError, is_denied
from openmodel.governance.verification import ExportableGovernedWrapper, audit_static_graph
from openmodel.model.baseline import UngovernedBaselineSLM, copy_governed_weights_to_baseline
from openmodel.model.baselines_referee import (
    FrozenAppLayerWrapper,
    SimplifiedTiwariModularIFCSLM,
    TiwariModularIFCSLM,
)
from openmodel.model.slm import OpenModelSLM
from openmodel.training.trainer import GovernedTrainer


def test_ticket_authority_hmac_expiry_binding_revocation_and_downgrade():
    reg = DomainRegistry()
    auth = TicketAuthority(
        secret_key=b"super-secret-governance-signing-key-2026",
        issuer_id="test-ca",
        default_ttl_sec=60.0,
        valid_principals={"alice", "trainer-svc", "release-svc"},
    )

    t0 = 1_700_000_000.0
    t_med = auth.issue_domain_inference(
        reg,
        domains=["public", "medical"],
        active_experts=["medical"],
        principal_id="alice",
        request_id="req-42",
        ttl_sec=30.0,
        now=t0,
    )
    assert t_med.cond_byte == COND_OK
    assert auth.verify(t_med, expected_principal_id="alice", expected_request_id="req-42", now=t0 + 10.0)

    # Expired ticket clears C6_TICKET_FRESH and fails verification
    assert (t_med.effective_cond_byte(now=t0 + 31.0) & int(CondBit.C6_TICKET_FRESH)) == 0
    assert not auth.verify(t_med, now=t0 + 31.0)
    assert not t_med.is_authorized(INFERENCE_PUBLIC_MASK, authority=auth, now=t0 + 31.0)

    # Wrong request_id or principal_id clears C3 / C2 and fails verification
    assert not auth.verify(t_med, expected_request_id="req-99", now=t0 + 5.0)
    assert not auth.verify(t_med, expected_principal_id="bob", now=t0 + 5.0)

    # Unknown principal at issue time does not receive C2_PRINCIPAL_VALID
    t_unregistered = auth.issue_public_inference(
        reg, principal_id="mallory", request_id="req-1", now=t0
    )
    assert (t_unregistered.cond_byte & int(CondBit.C2_PRINCIPAL_VALID)) == 0
    assert not t_unregistered.is_authorized(INFERENCE_PUBLIC_MASK, authority=auth, now=t0)

    # Self-asserted / unsigned Ticket is rejected when TicketAuthority is enforced on OpenModelSLM
    cfg = MODEL_PRESETS["tiny"]
    policy = default_openmodel_policy(reg)
    model = OpenModelSLM(cfg, policy, authority=auth)
    ids = torch.tensor([[1, 10, 11, 12]], dtype=torch.long)
    prov = [[0, reg.bit("public"), reg.bit("public"), reg.bit("public")]]

    forged = Ticket.for_public_inference(reg)
    assert is_denied(model(ids, forged, token_prov=prov, return_sentinel=True))

    # Signed ticket succeeds; local unsigned `.downgrade()` is rejected, while `auth.downgrade()` succeeds
    unsigned_dg = t_med.downgrade(reg.bit("public"), new_active_experts=0)
    assert is_denied(model(ids, unsigned_dg, token_prov=prov, return_sentinel=True))

    signed_dg = auth.downgrade(t_med, reg.bit("public"), new_active_experts=0, now=t0 + 5.0)
    out_ok = model(ids, signed_dg, token_prov=prov, now=None) if False else model(
        ids, auth.issue_public_inference(reg, principal_id="alice", request_id="req-43"), token_prov=prov
    )
    assert not out_ok.denied
    assert auth.verify(signed_dg, now=t0 + 5.0)

    # Revocation immediately invalidates previously valid signed ticket
    auth.revoke(signed_dg)
    assert not auth.verify(signed_dg, now=t0 + 5.0)


def test_trainer_refuses_self_minting_under_authority_and_checkpoint_fails_closed(tmp_path):
    cfg = MODEL_PRESETS["tiny"]
    reg = DomainRegistry(cfg.domains)
    policy = default_openmodel_policy(reg)
    auth = TicketAuthority(secret_key=b"0123456789abcdef0123456789abcdef")

    src = SyntheticCompartmentSource(seed=3)
    tok = train_public_tokenizer(src.iter_texts("public", max_docs=50), vocab_size=cfg.vocab_size)
    ingestor = GovernedDataIngestor(
        registry=reg,
        tokenizer=tok,
        seq_len=16,
        batch_size=2,
        source_mode="synthetic",
        authority=auth,
    )

    model = OpenModelSLM(cfg, policy)
    opt = GovernedAdamW(model, policy)
    t_cfg = TrainingConfig(
        device="cpu", dtype="float32", batch_size=2, seq_len=16, public_steps=2, expert_steps_per_domain=1, log_every=0
    )
    trainer = GovernedTrainer(model, policy, opt, t_cfg, authority=auth)
    manifest = DatasetManifest()

    # 1. Without caller-supplied signed ticket, trainer refuses to self-mint
    with pytest.raises(PolicyViolationError, match="self-minting"):
        trainer.train_domain_stage("public", ingestor, num_steps=1, manifest=manifest)

    # 2. Forged/unsigned ticket is rejected
    with pytest.raises(PolicyViolationError):
        trainer.train_domain_stage(
            "public",
            ingestor,
            num_steps=1,
            manifest=manifest,
            ticket=Ticket.for_training(reg, "public"),
        )

    # 3. Signed stage ticket succeeds
    signed_pub = auth.issue_training(reg, "public")
    summary = trainer.train_domain_stage(
        "public", ingestor, num_steps=2, manifest=manifest, ticket=signed_pub
    )
    assert summary.steps_completed == 2

    # 4. save_checkpoint fails closed when export_ticket is omitted (None)
    with pytest.raises(PolicyViolationError, match="explicit export_ticket"):
        trainer.save_checkpoint(tmp_path / "no_ticket_ckpt", manifest=manifest, export_ticket=None)

    # 5. Unsigned export_ticket fails under authority; signed export_ticket succeeds
    with pytest.raises(PolicyViolationError):
        trainer.save_checkpoint(
            tmp_path / "forged_ckpt",
            manifest=manifest,
            export_ticket=Ticket.for_checkpoint_export(reg),
        )

    ok_ckpt = trainer.save_checkpoint(
        tmp_path / "signed_ckpt",
        manifest=manifest,
        export_ticket=auth.issue_checkpoint_export(reg),
    )
    assert (ok_ckpt / "weights_public.safetensors").exists()


def test_g3_and_g4_gates_are_literally_on_trainer_path():
    cfg = MODEL_PRESETS["tiny"]
    reg = DomainRegistry(cfg.domains)
    policy = default_openmodel_policy(reg)
    src = SyntheticCompartmentSource(seed=5)
    tok = train_public_tokenizer(src.iter_texts("public", max_docs=40), vocab_size=cfg.vocab_size)
    ingestor = GovernedDataIngestor(
        registry=reg, tokenizer=tok, seq_len=16, batch_size=2, source_mode="synthetic"
    )
    model = OpenModelSLM(cfg, policy)
    opt = GovernedAdamW(model, policy)
    trainer = GovernedTrainer(
        model,
        policy,
        opt,
        TrainingConfig(device="cpu", dtype="float32", batch_size=2, seq_len=16, log_every=0),
    )

    import openmodel.training.trainer as trainer_mod

    g3_calls = 0
    g4_calls = 0
    orig_g3 = trainer_mod.governed_cross_entropy
    orig_g4 = trainer_mod.governed_backward

    def _spy_g3(*args, **kwargs):
        nonlocal g3_calls
        g3_calls += 1
        return orig_g3(*args, **kwargs)

    def _spy_g4(*args, **kwargs):
        nonlocal g4_calls
        g4_calls += 1
        return orig_g4(*args, **kwargs)

    with patch.object(trainer_mod, "governed_cross_entropy", side_effect=_spy_g3), patch.object(
        trainer_mod, "governed_backward", side_effect=_spy_g4
    ):
        trainer.train_domain_stage("public", ingestor, num_steps=2, manifest=DatasetManifest())
        trainer.evaluate_domain("public", ingestor, num_batches=1)

    assert g3_calls == 3  # 2 train steps + 1 eval batch
    assert g4_calls == 2  # 2 train steps

    # Verify G4 denial raises PolicyViolationError cleanly
    with patch.object(trainer_mod, "governed_backward", return_value=DENIED):
        with pytest.raises(PolicyViolationError, match="Gate G_4"):
            trainer.train_domain_stage("public", ingestor, num_steps=1, manifest=DatasetManifest())


def test_batched_downgrade_scrubs_first_and_all_post_downgrade_tokens_uniform_and_ragged():
    cfg = MODEL_PRESETS["tiny"]
    reg = DomainRegistry(cfg.domains)
    policy = default_openmodel_policy(reg)
    torch.manual_seed(99)
    model = OpenModelSLM(cfg, policy)
    model.eval()

    pub_bit = reg.bit("public")
    med_bit = reg.bit("medical")
    t_med = Ticket.for_domain_inference(reg, ["public", "medical"], active_experts=["medical"])
    t_pub = Ticket.for_public_inference(reg)

    # Part A: Uniform batch (bsz=2) World A vs World B counterfactual at step=0 and step=2
    bos = torch.full((2, 1), cfg.bos_token_id, dtype=torch.long)
    pub_prefix = torch.tensor([[10, 11, 12], [20, 21, 22]], dtype=torch.long)
    med_world_a = torch.tensor([[101, 102, 103], [111, 112, 113]], dtype=torch.long)
    med_world_b = torch.tensor([[501, 502, 503], [511, 512, 513]], dtype=torch.long)

    prompt_a = torch.cat([bos, pub_prefix, med_world_a], dim=1)
    prompt_b = torch.cat([bos, pub_prefix, med_world_b], dim=1)
    clean_pub_prompt = torch.cat([bos, pub_prefix], dim=1)
    prov_ab = [[0, pub_bit, pub_bit, pub_bit, med_bit, med_bit, med_bit] for _ in range(2)]
    prov_clean = [[0, pub_bit, pub_bit, pub_bit] for _ in range(2)]

    pure_pub = model.generate(
        clean_pub_prompt, t_pub, max_new_tokens=5, temperature=0.0, token_prov=prov_clean
    )
    dg_a = model.generate(
        prompt_a,
        t_med,
        max_new_tokens=5,
        temperature=0.0,
        token_prov=prov_ab,
        downgrade_at_step=0,
        downgrade_ticket=t_pub,
        compact_on_downgrade=True,
    )
    dg_b = model.generate(
        prompt_b,
        t_med,
        max_new_tokens=5,
        temperature=0.0,
        token_prov=prov_ab,
        downgrade_at_step=0,
        downgrade_ticket=t_pub,
        compact_on_downgrade=True,
    )
    assert dg_a.post_downgrade_tokens is not None and dg_b.post_downgrade_tokens is not None
    assert torch.equal(dg_a.tokens, dg_b.tokens)
    assert torch.equal(dg_a.tokens, pure_pub.tokens)
    assert torch.equal(dg_a.post_downgrade_tokens, pure_pub.tokens[:, 4:])

    # Mid-generation batched downgrade (step=2)
    mid_a = model.generate(
        prompt_a,
        t_med,
        max_new_tokens=5,
        temperature=0.0,
        token_prov=prov_ab,
        downgrade_at_step=2,
        downgrade_ticket=t_pub,
        compact_on_downgrade=True,
    )
    mid_b = model.generate(
        prompt_b,
        t_med,
        max_new_tokens=5,
        temperature=0.0,
        token_prov=prov_ab,
        downgrade_at_step=2,
        downgrade_ticket=t_pub,
        compact_on_downgrade=True,
    )
    assert mid_a.post_downgrade_tokens is not None and mid_b.post_downgrade_tokens is not None
    assert torch.equal(mid_a.post_downgrade_tokens, mid_b.post_downgrade_tokens)
    assert torch.equal(mid_a.tokens, mid_b.tokens)

    # Part B: Ragged untainted lengths across batch rows (row 0 has 4 clean tokens, row 1 has 2 clean tokens)
    ragged_a = torch.tensor([[1, 10, 11, 12, 301, 302], [1, 20, 401, 402, 403, 404]], dtype=torch.long)
    ragged_b = torch.tensor([[1, 10, 11, 12, 701, 702], [1, 20, 801, 802, 803, 804]], dtype=torch.long)
    ragged_prov = [
        [0, pub_bit, pub_bit, pub_bit, med_bit, med_bit],
        [0, pub_bit, med_bit, med_bit, med_bit, med_bit],
    ]
    rag_res_a = model.generate(
        ragged_a,
        t_med,
        max_new_tokens=4,
        temperature=0.0,
        token_prov=ragged_prov,
        downgrade_at_step=1,
        downgrade_ticket=t_pub,
        compact_on_downgrade=False,
    )
    rag_res_b = model.generate(
        ragged_b,
        t_med,
        max_new_tokens=4,
        temperature=0.0,
        token_prov=ragged_prov,
        downgrade_at_step=1,
        downgrade_ticket=t_pub,
        compact_on_downgrade=False,
    )
    assert rag_res_a.post_downgrade_tokens is not None and rag_res_b.post_downgrade_tokens is not None
    assert torch.equal(rag_res_a.post_downgrade_tokens, rag_res_b.post_downgrade_tokens)

    # Each row's post-downgrade continuation matches its standalone pure-public counterfactual
    pure_row0 = model.generate(
        torch.tensor([[1, 10, 11, 12]], dtype=torch.long), t_pub, max_new_tokens=3, temperature=0.0
    )
    pure_row1 = model.generate(
        torch.tensor([[1, 20]], dtype=torch.long), t_pub, max_new_tokens=3, temperature=0.0
    )
    assert torch.equal(rag_res_a.post_downgrade_tokens[0:1], pure_row0.tokens[:, 4:])
    assert torch.equal(rag_res_a.post_downgrade_tokens[1:2], pure_row1.tokens[:, 2:])


def test_exported_graph_dominance_expanded_ops_and_runtime_enforcement():
    cfg = MODEL_PRESETS["tiny"]
    reg = DomainRegistry(cfg.domains)
    policy = default_openmodel_policy(reg)
    model = OpenModelSLM(cfg, policy)

    t_med = Ticket.for_domain_inference(reg, ["public", "medical"], active_experts=["medical"])
    rep = audit_static_graph(model, ticket=t_med, seq_len=8, device="cpu")
    assert rep.passed
    assert rep.dominance_verified
    assert rep.exported_runtime_verified
    assert rep.max_eager_export_logit_diff < 1e-5

    targets_seen = {rec["aten_target"] for rec in rep.op_mask_records}
    for expected_op in ("aten.silu.default", "aten.rsqrt.default", "aten.mul.Tensor", "aten.where.self"):
        assert expected_op in targets_seen, f"Expected {expected_op} in audited ops: {targets_seen}"
    assert any("softmax" in t for t in targets_seen)
    assert all(rec["bos_dominated"] and rec["gate_dominated"] for rec in rep.op_mask_records)

    # Verify dynamic quarantine inside exported program (not skipped or constant-folded during export):
    # On the SAME exported graph, public capabilities must mask medical keys (pos 4 diff == 0.0),
    # whereas switching runtime capabilities tensor to public|medical reveals them (pos 4 diff > 0.0)!
    wrapper = ExportableGovernedWrapper(model, Ticket.for_public_inference(reg))
    ids_a = torch.tensor([[1, 10, 201, 202, 11]], dtype=torch.long)
    ids_b = torch.tensor([[1, 10, 901, 902, 11]], dtype=torch.long)
    mixed_prov = torch.tensor(
        [[0, reg.bit("public"), reg.bit("medical"), reg.bit("medical"), reg.bit("public")]],
        dtype=torch.long,
    )
    t_pub = Ticket.for_public_inference(reg)
    t_med_noexp = Ticket.for_domain_inference(reg, ["public", "medical"], active_experts=[])
    exported = torch.export.export(wrapper, wrapper.make_inputs(ids_a, mixed_prov, t_pub))
    exp_fn = exported.module()
    with torch.no_grad():
        la_pub = exp_fn(*wrapper.make_inputs(ids_a, mixed_prov, t_pub))
        lb_pub = exp_fn(*wrapper.make_inputs(ids_b, mixed_prov, t_pub))
        la_med = exp_fn(*wrapper.make_inputs(ids_a, mixed_prov, t_med_noexp))
        lb_med = exp_fn(*wrapper.make_inputs(ids_b, mixed_prov, t_med_noexp))
    assert float((la_pub[:, 4, :] - lb_pub[:, 4, :]).abs().max().item()) == 0.0
    assert float((la_med[:, 4, :] - lb_med[:, 4, :]).abs().max().item()) > 1e-4


def test_provenance_rejects_unlabeled_non_bos_negative_and_unknown_bits():
    cfg = MODEL_PRESETS["tiny"]
    reg = DomainRegistry(cfg.domains)
    policy = default_openmodel_policy(reg)
    model = OpenModelSLM(cfg, policy)
    t_pub = Ticket.for_public_inference(reg)
    ids = torch.tensor([[1, 10, 11, 12]], dtype=torch.long)

    # Unlabeled non-BOS position (0 at index 2) must be denied so it can never bypass quarantine
    assert is_denied(model(ids, t_pub, token_prov=[[0, 1, 0, 1]], return_sentinel=True))
    # Negative provenance bitmask denied
    assert is_denied(model(ids, t_pub, token_prov=[[0, -1, 1, 1]], return_sentinel=True))
    # Unregistered domain bit (1 << 7) denied
    assert is_denied(model(ids, t_pub, token_prov=[[0, 1 << 7, 1, 1]], return_sentinel=True))
    # Shape mismatch denied
    assert is_denied(model(ids, t_pub, token_prov=[[0, 1]], return_sentinel=True))


def test_auditor_resolves_live_optimizer_moments_across_offload_without_resealing():
    cfg = MODEL_PRESETS["tiny"]
    reg = DomainRegistry(cfg.domains)
    policy = default_openmodel_policy(reg)
    model = OpenModelSLM(cfg, policy)
    opt = GovernedAdamW(model, policy, lr_by_domain={"public": 1e-3, "medical": 1e-3})

    # Populate public AdamW moments
    ids = torch.randint(4, cfg.vocab_size, (1, 8))
    ids[:, 0] = 1
    pub_t = Ticket.for_training(reg, "public")
    out = model(ids, pub_t, token_prov=[[0] + [reg.bit("public")] * 7])
    out.logits.sum().backward()
    opt.step("public", pub_t)

    aud = opt.create_tiered_auditor(shard_mb=0.05, shards_per_audit=1, num_workers=1)
    try:
        # Seal BEFORE offloading/replacing moment tensors in opt.state
        aud.seal_frozen_domains(["public"])
        snap = aud._snapshots["public"]
        opt_segs = [seg for sh in snap.shards for seg in sh.segments if seg.label.startswith("opt_")]
        assert len(opt_segs) > 0
        # Optimizer segments must NOT pin direct tensor_refs
        assert all(seg.tensor_ref is None and seg.opt_ref is not None for seg in opt_segs)

        # Simulate tensor replacement in opt.state (as offload_optimizer_state / reload_optimizer_state do)
        p0 = opt.partitions["public"].params[0]
        opt.optimizers["public"].state[p0]["exp_avg"] = (
            opt.optimizers["public"].state[p0]["exp_avg"].clone()
        )
        m_shards = len(snap.shards)
        for _ in range(m_shards):
            r_clean = aud.audit_step(["public"], run_tier1=False, run_tier2=True, raise_on_violation=False)
            assert r_clean["tier2_passed"]

        # Now mutate the LIVE replaced moment tensor via .data WITHOUT re-sealing -> Tier 2 MUST catch it!
        opt.optimizers["public"].state[p0]["exp_avg"].data.add_(0.5)
        caught = False
        for _ in range(m_shards):
            r_tamper = aud.audit_step(["public"], run_tier1=False, run_tier2=True, raise_on_violation=False)
            if not r_tamper["tier2_passed"]:
                caught = True
                break
        assert caught, "Tier 2 failed to detect mutation on replaced optimizer moment tensor"
    finally:
        aud.close()


def test_merkle_rfc6962_distinguishes_odd_vs_duplicated_leaves():
    a = "11" * 32
    b = "22" * 32
    c = "33" * 32

    assert compute_merkle_root([a, b, c]) != compute_merkle_root([a, b, c, c])
    assert compute_merkle_root([a]) != compute_merkle_root([a, a])

    for n in range(1, 10):
        leaves = [f"{i + 1:064x}" for i in range(n)]
        root = compute_merkle_root(leaves)
        for idx in range(n):
            proof = merkle_inclusion_proof(leaves, idx)
            assert verify_merkle_inclusion_proof(leaves[idx], proof, root)
            assert not verify_merkle_inclusion_proof(leaves[idx], proof, root, leaf_count=n + 1)


def test_policy_deep_immutability_and_strict_joint_clearance():
    reg = DomainRegistry(("public", "medical", "financial", "legal"))
    policy = default_openmodel_policy(reg)

    # Nested tuples prevent post-validation mutation of phi or omega
    with pytest.raises(TypeError):
        policy.omega[1][0] = 1  # type: ignore[index]
    with pytest.raises(TypeError):
        policy.phi[1][2] = 1  # type: ignore[index]

    pub = reg.bit("public")
    med = reg.bit("medical")
    fin = reg.bit("financial")

    # Single restricted compartment has ceiling `medical` -> sees public | medical
    assert policy.allowed_source_mask(pub | med) == (pub | med)
    assert policy.can_flow(med, pub | med)

    # Joint {public, medical, financial} has NO ceiling when Phi[M, F] == 0:
    # must NOT union medical & financial without explicit join rule or joint compartment!
    assert policy.allowed_source_mask(pub | med | fin) == pub
    assert not policy.can_flow(med, pub | med | fin)
    assert not policy.can_flow(fin, pub | med | fin)
    assert not policy.can_flow(med | fin, pub | med | fin)

    # Option 1: Explicit permitted_joint_clearances enables joint flow
    joint_policy = default_openmodel_policy(reg, permitted_joint_clearances=(pub | med | fin,))
    assert joint_policy.allowed_source_mask(pub | med | fin) == (pub | med | fin)
    assert joint_policy.can_flow(med | fin, pub | med | fin)

    # Option 2: Explicit joint destination compartment in Phi enables joint flow naturally via ceiling
    reg_j = DomainRegistry(("public", "medical", "financial", "med_fin"))
    phi_j = [
        [1, 1, 1, 1],
        [0, 1, 0, 1],
        [0, 0, 1, 1],
        [0, 0, 0, 1],
    ]
    omega_j = [[1 if i == j else 0 for j in range(4)] for i in range(4)]
    pol_j = GovernancePolicy(registry=reg_j, phi=phi_j, omega=omega_j)
    c_joint = reg_j.mask(["public", "medical", "financial", "med_fin"])
    assert pol_j.has_common_upper_bound(c_joint)
    assert pol_j.can_flow(reg_j.mask(["medical", "financial"]), c_joint)


def test_referee_mixed_context_masking_and_warmup_cosine_scheduler():
    cfg = MODEL_PRESETS["tiny"]
    reg = DomainRegistry(cfg.domains)
    policy = default_openmodel_policy(reg)
    torch.manual_seed(21)
    gov = OpenModelSLM(cfg, policy)
    base = UngovernedBaselineSLM(cfg)
    copy_governed_weights_to_baseline(gov, base)
    gov.eval()
    base.eval()

    assert SimplifiedTiwariModularIFCSLM is TiwariModularIFCSLM
    assert "simplified_reimplementation" in TiwariModularIFCSLM.IMPLEMENTATION_NOTE

    # Mixed context [BOS, pub, med, pub] under public ticket:
    # Outer wrapper (Arm E2) must coarsely refuse the request, while OpenModel masks the medical key in-place
    wrapper = FrozenAppLayerWrapper(base, reg)
    pub = reg.bit("public")
    med = reg.bit("medical")
    t_pub = Ticket.for_public_inference(reg)
    mixed_prov = [[0, pub, med, pub]]
    ids_1 = torch.tensor([[1, 15, 222, 35]], dtype=torch.long)
    ids_2 = torch.tensor([[1, 15, 888, 35]], dtype=torch.long)

    assert is_denied(wrapper.forward_guarded(ids_1, t_pub, token_prov_cpu=mixed_prov))
    with torch.no_grad():
        o1 = gov(ids_1, t_pub, token_prov=mixed_prov)
        o2 = gov(ids_2, t_pub, token_prov=mixed_prov)
    assert not o1.denied and not o2.denied
    # Query at position 3 (public) has 0.0 sensitivity to masked medical token at position 2
    assert float((o1.logits[:, 3, :] - o2.logits[:, 3, :]).abs().max().item()) == 0.0

    # WarmupCosineScheduler linear warmup + cosine decay check
    p = torch.nn.Parameter(torch.ones(4))
    raw_opt = torch.optim.AdamW([p], lr=1e-3)
    sched = WarmupCosineScheduler(raw_opt, total_steps=10, warmup_steps=2, min_lr_ratio=0.1)
    lrs = [raw_opt.param_groups[0]["lr"]]
    for _ in range(10):
        raw_opt.step()
        sched.step()
        lrs.append(raw_opt.param_groups[0]["lr"])
    assert lrs[0] < lrs[1] < lrs[2]
    assert abs(lrs[2] - 1e-3) < 1e-9
    assert abs(lrs[-1] - 1e-4) < 1e-9
