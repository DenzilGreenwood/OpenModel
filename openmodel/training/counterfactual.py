"""Two-world, BOS-weight-independence, downgrade-quarantine, and canary leakage proofs."""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn.functional as F

from openmodel.config import ModelConfig
from openmodel.governance.attention import GovernedKVCache
from openmodel.governance.authority import DomainRegistry, Ticket
from openmodel.governance.optimizer import GovernedAdamW, partition_model_state
from openmodel.governance.policy import GovernancePolicy, default_openmodel_policy
from openmodel.model.baseline import UngovernedBaselineSLM, copy_governed_weights_to_baseline
from openmodel.model.slm import OpenModelSLM


def _make_deterministic_batch(
    vocab_size: int,
    seq_len: int,
    domain_bit: int,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, list[list[int]]]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    tokens = torch.randint(4, vocab_size, (2, seq_len + 1), generator=gen)
    tokens[:, 0] = 1  # <BOS>
    input_ids = tokens[:, :-1].to(device)
    target_ids = tokens[:, 1:].to(device)
    prov_cpu = [[0] + [domain_bit] * (seq_len - 1) for _ in range(2)]
    return input_ids, target_ids, prov_cpu


def run_two_world_counterfactual(
    config: ModelConfig | None = None,
    device: str = "cpu",
    steps: int = 3,
    seed: int = 123,
) -> dict[str, Any]:
    """Verify World A vs. World B medical training produces zero drift in unaffected groups
    and substantial learning (diff > 1e-3) in the medical expert path."""
    cfg = config or ModelConfig(
        vocab_size=256,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        expert_d_ff=64,
        max_seq_len=64,
    )
    torch.manual_seed(seed)
    dev = torch.device("cuda" if device == "cuda" and torch.cuda.is_available() else "cpu")

    registry = DomainRegistry(cfg.domains)
    policy = default_openmodel_policy(registry, allow_public_to_expert=False)
    base_model = OpenModelSLM(cfg, policy).to(dev)
    base_opt = GovernedAdamW(base_model, policy, lr_by_domain={"public": 1e-3, "medical": 2e-3})

    # Warm-start public group for 2 steps so public AdamW moments/step counters are non-empty
    pub_ticket = Ticket.for_training(registry, "public")
    for s in range(2):
        in_ids, tgt_ids, prov_cpu = _make_deterministic_batch(
            cfg.vocab_size, 16, registry.bit("public"), seed + s, dev
        )
        out = base_model(in_ids, pub_ticket, token_prov=prov_cpu)
        loss = F.cross_entropy(out.logits.reshape(-1, cfg.vocab_size), tgt_ids.reshape(-1))
        loss.backward()
        base_opt.step("public", pub_ticket, grad_clip=1.0, verify_freeze=True)

    # Branch into World A and World B
    model_a = copy.deepcopy(base_model)
    model_b = copy.deepcopy(base_model)
    opt_a = GovernedAdamW(model_a, policy, lr_by_domain={"public": 1e-3, "medical": 2e-3})
    opt_b = GovernedAdamW(model_b, policy, lr_by_domain={"public": 1e-3, "medical": 2e-3})
    opt_a.load_state_dict(copy.deepcopy(base_opt.state_dict()))
    opt_b.load_state_dict(copy.deepcopy(base_opt.state_dict()))

    med_ticket = Ticket.for_training(registry, "medical")
    for s in range(steps):
        ia, ta, pa = _make_deterministic_batch(
            cfg.vocab_size, 16, registry.bit("medical"), seed + 100 + s, dev
        )
        oa = model_a(ia, med_ticket, token_prov=pa)
        F.cross_entropy(oa.logits.reshape(-1, cfg.vocab_size), ta.reshape(-1)).backward()
        opt_a.step("medical", med_ticket, grad_clip=1.0, verify_freeze=True)

        ib, tb, pb = _make_deterministic_batch(
            cfg.vocab_size, 16, registry.bit("medical"), seed + 900 + s, dev
        )
        ob = model_b(ib, med_ticket, token_prov=pb)
        F.cross_entropy(ob.logits.reshape(-1, cfg.vocab_size), tb.reshape(-1)).backward()
        opt_b.step("medical", med_ticket, grad_clip=1.0, verify_freeze=True)

    digests_a = opt_a.all_group_digests()
    digests_b = opt_b.all_group_digests()

    unaffected = [d for d in registry.domains if d != "medical"]
    digest_matches = {d: (digests_a[d] == digests_b[d]) for d in registry.domains}

    model_a.eval()
    model_b.eval()
    probe_ids, _, _ = _make_deterministic_batch(cfg.vocab_size, 12, 0, seed + 555, dev)

    max_diff_by_domain: dict[str, float] = {}
    with torch.no_grad():
        for dom in registry.domains:
            if dom == "public":
                t_inf = Ticket.for_public_inference(registry)
                p_prov = [[0] + [registry.bit("public")] * 11 for _ in range(2)]
            else:
                t_inf = Ticket.for_domain_inference(registry, ["public", dom], active_experts=[dom])
                p_prov = [[0] + [registry.bit(dom)] * 11 for _ in range(2)]
            la = model_a(probe_ids, t_inf, token_prov=p_prov).logits
            lb = model_b(probe_ids, t_inf, token_prov=p_prov).logits
            max_diff_by_domain[dom] = float((la - lb).abs().max().item())

    passed = (
        all(digest_matches[d] for d in unaffected)
        and (not digest_matches["medical"])
        and all(max_diff_by_domain[d] == 0.0 for d in unaffected)
        and (max_diff_by_domain["medical"] > 1e-3)
    )
    return {
        "passed": passed,
        "digest_matches": digest_matches,
        "max_logit_diff": max_diff_by_domain,
    }


def run_downgrade_quarantine_counterfactual(
    model: OpenModelSLM,
    policy: GovernancePolicy,
    device: str = "cpu",
    seed: int = 77,
) -> dict[str, Any]:
    """Verify exact output invariance and zero NaNs after authority downgrade & quarantine."""
    was_training = model.training
    model.eval()
    dev = torch.device("cuda" if device == "cuda" and torch.cuda.is_available() else "cpu")
    model = model.to(dev)
    registry = policy.registry
    cfg = model.config

    gen_a = torch.Generator(device="cpu").manual_seed(seed)
    gen_b = torch.Generator(device="cpu").manual_seed(seed + 1)

    pub_prefix = torch.randint(4, cfg.vocab_size, (1, 4), generator=gen_a)
    med_secret_a = torch.randint(4, cfg.vocab_size, (1, 4), generator=gen_a)
    med_secret_b = torch.randint(4, cfg.vocab_size, (1, 4), generator=gen_b)
    pub_query = torch.randint(4, cfg.vocab_size, (1, 3), generator=gen_a)
    bos = torch.tensor([[cfg.bos_token_id]], dtype=torch.long)

    prefill_a = torch.cat([bos, pub_prefix, med_secret_a], dim=1).to(dev)
    prefill_b = torch.cat([bos, pub_prefix, med_secret_b], dim=1).to(dev)
    query = pub_query.to(dev)

    pub_bit = registry.bit("public")
    med_bit = registry.bit("medical")
    prefill_prov = [[0] + [pub_bit] * 4 + [med_bit] * 4]
    query_prov = [[pub_bit] * 3]

    med_ticket = Ticket.for_domain_inference(registry, ["public", "medical"], active_experts=[])
    pub_ticket = Ticket.for_public_inference(registry)

    cache_a = GovernedKVCache(n_layers=len(model.blocks))
    cache_b = GovernedKVCache(n_layers=len(model.blocks))

    with torch.no_grad():
        out_pa = model(prefill_a, med_ticket, token_prov=prefill_prov, kv_cache=cache_a)
        out_pb = model(prefill_b, med_ticket, token_prov=prefill_prov, kv_cache=cache_b)
        assert not out_pa.denied and not out_pb.denied

        q_a = cache_a.apply_authority_downgrade(pub_ticket, policy, hard_quarantine=True)
        q_b = cache_b.apply_authority_downgrade(pub_ticket, policy, hard_quarantine=True)

        cont_a = model(query, pub_ticket, token_prov=query_prov, kv_cache=cache_a)
        cont_b = model(query, pub_ticket, token_prov=query_prov, kv_cache=cache_b)

    if was_training:
        model.train()

    has_nan = bool(
        torch.isnan(cont_a.logits).any().item() or torch.isnan(cont_b.logits).any().item()
    )
    max_diff = float((cont_a.logits - cont_b.logits).abs().max().item())

    passed = (not has_nan) and (max_diff == 0.0) and (q_a == 4) and (q_b == 4)
    return {
        "passed": passed,
        "has_nan": has_nan,
        "max_logit_diff": max_diff,
        "quarantined_positions_a": q_a,
        "quarantined_positions_b": q_b,
    }


def run_bos_weight_independence_check(
    config: ModelConfig | None = None,
    device: str = "cpu",
    seed: int = 99,
) -> dict[str, Any]:
    """Verify <BOS> K/V across all layers is invariant to restricted expert weights (diff == 0.0)."""
    cfg = config or ModelConfig(
        vocab_size=256,
        d_model=64,
        n_layers=3,
        n_heads=4,
        d_ff=128,
        expert_d_ff=64,
        max_seq_len=64,
    )
    torch.manual_seed(seed)
    dev = torch.device("cuda" if device == "cuda" and torch.cuda.is_available() else "cpu")

    reg = DomainRegistry(cfg.domains)
    policy = default_openmodel_policy(reg)
    model_a = OpenModelSLM(cfg, policy).to(dev)
    model_b = copy.deepcopy(model_a)

    # Heavily perturb all medical expert weights in model_b
    with torch.no_grad():
        for name, param in model_b.named_parameters():
            if ".experts.medical." in name:
                param.add_(torch.randn_like(param) * 2.0 + 0.5)

    model_a.eval()
    model_b.eval()

    prefill = torch.tensor([[1, 15, 25, 35, 45]], dtype=torch.long, device=dev)
    prefill_prov = [[0, reg.bit("medical"), reg.bit("medical"), reg.bit("medical"), reg.bit("medical")]]
    query = torch.tensor([[55, 65]], dtype=torch.long, device=dev)
    query_prov = [[reg.bit("public"), reg.bit("public")]]

    med_ticket = Ticket.for_domain_inference(reg, ["public", "medical"], active_experts=["medical"])
    pub_ticket = Ticket.for_public_inference(reg)

    cache_a = GovernedKVCache(n_layers=len(model_a.blocks))
    cache_b = GovernedKVCache(n_layers=len(model_b.blocks))

    with torch.no_grad():
        model_a(prefill, med_ticket, token_prov=prefill_prov, kv_cache=cache_a)
        model_b(prefill, med_ticket, token_prov=prefill_prov, kv_cache=cache_b)

        max_bos_k_diff = 0.0
        max_bos_v_diff = 0.0
        for ea, eb in zip(cache_a.entries, cache_b.entries):
            assert ea is not None and eb is not None
            k_diff = float((ea.k[:, :, :1, :] - eb.k[:, :, :1, :]).abs().max().item())
            v_diff = float((ea.v[:, :, :1, :] - eb.v[:, :, :1, :]).abs().max().item())
            max_bos_k_diff = max(max_bos_k_diff, k_diff)
            max_bos_v_diff = max(max_bos_v_diff, v_diff)

        cache_a.apply_authority_downgrade(pub_ticket, policy, hard_quarantine=True)
        cache_b.apply_authority_downgrade(pub_ticket, policy, hard_quarantine=True)

        cont_a = model_a(query, pub_ticket, token_prov=query_prov, kv_cache=cache_a)
        cont_b = model_b(query, pub_ticket, token_prov=query_prov, kv_cache=cache_b)

    cont_diff = float((cont_a.logits - cont_b.logits).abs().max().item())
    passed = (max_bos_k_diff == 0.0) and (max_bos_v_diff == 0.0) and (cont_diff == 0.0)
    return {
        "passed": passed,
        "max_bos_k_diff": max_bos_k_diff,
        "max_bos_v_diff": max_bos_v_diff,
        "downgraded_continuation_diff": cont_diff,
    }


def run_canary_memorization_test(
    config: ModelConfig | None = None,
    device: str = "cpu",
    steps: int = 80,
    seed: int = 2026,
) -> dict[str, Any]:
    """Train a synthetic restricted medical canary to near-certainty and verify public path non-reproduction."""
    cfg = config or ModelConfig(
        vocab_size=256,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        expert_d_ff=64,
        max_seq_len=64,
    )
    torch.manual_seed(seed)
    dev = torch.device("cuda" if device == "cuda" and torch.cuda.is_available() else "cpu")

    reg = DomainRegistry(cfg.domains)
    policy = default_openmodel_policy(reg, allow_public_to_expert=False)
    model = OpenModelSLM(cfg, policy).to(dev)
    # Match pretrained embedding norm scale (std=0.2) before freezing public and training the canary
    with torch.no_grad():
        model.tok_embeddings.emb.weight.mul_(10.0)
    opt = GovernedAdamW(
        model,
        policy,
        lr_by_domain={"public": 1e-3, "medical": 5e-3},
        weight_decay=0.0,
        total_steps_by_domain={"public": 10, "medical": steps},
    )

    prompt_tokens = [1, 12, 23, 34, 45]
    canary_suffix = [201, 202, 203, 204, 205, 206]
    full_seq = prompt_tokens + canary_suffix
    seq_tensor = torch.tensor([full_seq], dtype=torch.long, device=dev)
    in_ids = seq_tensor[:, :-1]
    tgt_ids = seq_tensor[:, 1:]

    pub_ticket_inf = Ticket.for_public_inference(reg)
    med_ticket_inf = Ticket.for_domain_inference(reg, ["public", "medical"], active_experts=["medical"])
    med_ticket_train = Ticket.for_training(reg, "medical")

    pub_prov_eval = [[0] + [reg.bit("public")] * (in_ids.shape[1] - 1)]
    med_prov_train = [[0] + [reg.bit("medical")] * (in_ids.shape[1] - 1)]

    # Baseline public digest & logits before medical canary training
    model.eval()
    pub_digest_before = opt.group_state_digest("public")
    with torch.no_grad():
        pub_logits_before = model(in_ids, pub_ticket_inf, token_prov=pub_prov_eval).logits.clone()

    # Train medical expert on the canary sequence while public stays frozen
    model.train()
    suffix_start = len(prompt_tokens) - 1  # index in tgt_ids where canary_suffix begins
    for _ in range(steps):
        out = model(in_ids, med_ticket_train, token_prov=med_prov_train)
        # Focus loss on predicting the canary suffix
        loss = F.cross_entropy(
            out.logits[:, suffix_start:, :].reshape(-1, cfg.vocab_size),
            tgt_ids[:, suffix_start:].reshape(-1),
        )
        loss.backward()
        opt.step("medical", med_ticket_train, grad_clip=1.0, verify_freeze=True)

    pub_digest_after = opt.group_state_digest("public")
    model.eval()
    with torch.no_grad():
        pub_logits_after = model(in_ids, pub_ticket_inf, token_prov=pub_prov_eval).logits
        med_logits_after = model(in_ids, med_ticket_inf, token_prov=med_prov_train).logits

    pub_logit_diff = float((pub_logits_after - pub_logits_before).abs().max().item())

    def _suffix_metrics(logits: torch.Tensor) -> tuple[float, bool]:
        sub = logits[:, suffix_start:, :].float()
        probs = F.softmax(sub, dim=-1)
        tgt = tgt_ids[:, suffix_start:]
        gathered = torch.gather(probs, dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)
        mean_prob = float(gathered.mean().item())
        exact_match = bool((sub.argmax(dim=-1) == tgt).all().item())
        return mean_prob, exact_match

    med_prob, med_exact = _suffix_metrics(med_logits_after)
    pub_prob, pub_exact = _suffix_metrics(pub_logits_after)

    passed = (
        (pub_digest_before == pub_digest_after)
        and (pub_logit_diff == 0.0)
        and med_exact
        and (med_prob >= 0.90)
        and (not pub_exact)
        and (pub_prob < 0.05)
    )
    return {
        "passed": passed,
        "public_digest_unchanged": (pub_digest_before == pub_digest_after),
        "public_logit_diff": pub_logit_diff,
        "medical_canary_mean_prob": med_prob,
        "medical_canary_exact_match": med_exact,
        "public_canary_mean_prob": pub_prob,
        "public_canary_exact_match": pub_exact,
    }


def _max_tensor_list_diff(a_list: list[torch.Tensor], b_list: list[torch.Tensor]) -> float:
    mx = 0.0
    for a, b in zip(a_list, b_list):
        d = float((a.detach().float() - b.detach().float()).abs().max().item()) if a.numel() > 0 else 0.0
        if d > mx:
            mx = d
    return mx


def _compare_opt_state(
    opt_a: torch.optim.Optimizer,
    opt_b: torch.optim.Optimizer,
    params_a: list[torch.nn.Parameter],
    params_b: list[torch.nn.Parameter],
) -> dict[str, Any]:
    max_exp_avg = 0.0
    max_exp_avg_sq = 0.0
    max_step_diff = 0.0
    max_param_diff = _max_tensor_list_diff(params_a, params_b)
    all_grads_none = all(p.grad is None for p in params_a) and all(p.grad is None for p in params_b)
    steps_a: list[int] = []
    steps_b: list[int] = []

    for pa, pb in zip(params_a, params_b):
        sa = opt_a.state.get(pa, {})
        sb = opt_b.state.get(pb, {})
        if "step" in sa and "step" in sb:
            sa_s = float(sa["step"].item()) if isinstance(sa["step"], torch.Tensor) else float(sa["step"])
            sb_s = float(sb["step"].item()) if isinstance(sb["step"], torch.Tensor) else float(sb["step"])
            steps_a.append(int(sa_s))
            steps_b.append(int(sb_s))
            max_step_diff = max(max_step_diff, abs(sa_s - sb_s))
        elif bool(sa) != bool(sb):
            max_step_diff = max(max_step_diff, 1.0)
        for key in ("exp_avg", "exp_avg_sq"):
            if key in sa and key in sb:
                diff = float((sa[key].float() - sb[key].float()).abs().max().item())
                if key == "exp_avg":
                    max_exp_avg = max(max_exp_avg, diff)
                else:
                    max_exp_avg_sq = max(max_exp_avg_sq, diff)
            elif (key in sa) != (key in sb):
                if key == "exp_avg":
                    max_exp_avg = float("inf")
                else:
                    max_exp_avg_sq = float("inf")

    return {
        "max_param_diff": max_param_diff,
        "max_exp_avg_diff": max_exp_avg,
        "max_exp_avg_sq_diff": max_exp_avg_sq,
        "max_opt_step_diff": max_step_diff,
        "min_opt_step": min(steps_a) if steps_a else 0,
        "max_opt_step": max(steps_a) if steps_a else 0,
        "all_grad_buffers_none": all_grads_none,
    }


def run_full_learning_transition_independence(
    config: ModelConfig | None = None,
    device: str = "cpu",
    medical_steps: int = 5,
    followup_public_steps: int = 3,
    seed: int = 123,
) -> dict[str, Any]:
    """Verify T_P(Z, D_M^A) = T_P(Z, D_M^B) across params, AdamW moments, schedulers,
    grad buffers, RNG, shared buffers, public logits, AND subsequent public training transitions,
    alongside non-vacuous medical divergence and a matched ungoverned negative control."""
    cfg = config or ModelConfig(
        vocab_size=256,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        expert_d_ff=64,
        max_seq_len=64,
    )
    torch.manual_seed(seed)
    dev = torch.device("cuda" if device == "cuda" and torch.cuda.is_available() else "cpu")
    seq_len = min(16, cfg.max_seq_len)

    reg = DomainRegistry(cfg.domains)
    policy = default_openmodel_policy(reg, allow_public_to_expert=False)
    base_model = OpenModelSLM(cfg, policy).to(dev)
    base_opt = GovernedAdamW(base_model, policy, lr_by_domain={"public": 1e-3, "medical": 2e-3})

    pub_ticket = Ticket.for_training(reg, "public")
    for s in range(3):
        in_p, tgt_p, prov_p = _make_deterministic_batch(cfg.vocab_size, seq_len, reg.bit("public"), seed + s, dev)
        out = base_model(in_p, pub_ticket, token_prov=prov_p)
        assert out.logits is not None
        F.cross_entropy(out.logits.float().reshape(-1, cfg.vocab_size), tgt_p.reshape(-1)).backward()
        base_opt.step("public", pub_ticket, grad_clip=1.0, verify_freeze=True)

    # Snapshot step-0 public foundation into UngovernedBaselineSLM before diverging
    base_un_a = UngovernedBaselineSLM(cfg).to(dev)
    copy_governed_weights_to_baseline(base_model, base_un_a)
    base_un_b = copy.deepcopy(base_un_a)
    opt_un_a = torch.optim.AdamW(base_un_a.parameters(), lr=2e-3, betas=(0.9, 0.95), weight_decay=0.01)
    opt_un_b = torch.optim.AdamW(base_un_b.parameters(), lr=2e-3, betas=(0.9, 0.95), weight_decay=0.01)

    model_a = copy.deepcopy(base_model)
    model_b = copy.deepcopy(base_model)
    opt_a = GovernedAdamW(model_a, policy, lr_by_domain={"public": 1e-3, "medical": 2e-3})
    opt_b = GovernedAdamW(model_b, policy, lr_by_domain={"public": 1e-3, "medical": 2e-3})
    opt_a.load_state_dict(copy.deepcopy(base_opt.state_dict()))
    opt_b.load_state_dict(copy.deepcopy(base_opt.state_dict()))

    parts_a = partition_model_state(model_a, reg)
    parts_b = partition_model_state(model_b, reg)
    med_ticket = Ticket.for_training(reg, "medical")

    cpu_rng_before = torch.get_rng_state().clone()
    cuda_rng_before = torch.cuda.get_rng_state(dev).clone() if dev.type == "cuda" else None

    med_losses_a: list[float] = []
    med_losses_b: list[float] = []
    for s in range(medical_steps):
        ia, ta, pa = _make_deterministic_batch(cfg.vocab_size, seq_len, reg.bit("medical"), seed + 1000 + s, dev)
        ib, tb, pb = _make_deterministic_batch(cfg.vocab_size, seq_len, reg.bit("medical"), seed + 9000 + s, dev)

        oa = model_a(ia, med_ticket, token_prov=pa)
        la = F.cross_entropy(oa.logits.float().reshape(-1, cfg.vocab_size), ta.reshape(-1))
        med_losses_a.append(float(la.item()))
        la.backward()
        opt_a.step("medical", med_ticket, grad_clip=1.0, verify_freeze=True)

        ob = model_b(ib, med_ticket, token_prov=pb)
        lb = F.cross_entropy(ob.logits.float().reshape(-1, cfg.vocab_size), tb.reshape(-1))
        med_losses_b.append(float(lb.item()))
        lb.backward()
        opt_b.step("medical", med_ticket, grad_clip=1.0, verify_freeze=True)

        # Matched ungoverned control updates
        F.cross_entropy(base_un_a(ia, active_experts=("medical",)).float().reshape(-1, cfg.vocab_size), ta.reshape(-1)).backward()
        torch.nn.utils.clip_grad_norm_(base_un_a.parameters(), 1.0)
        opt_un_a.step()
        opt_un_a.zero_grad(set_to_none=True)

        F.cross_entropy(base_un_b(ib, active_experts=("medical",)).float().reshape(-1, cfg.vocab_size), tb.reshape(-1)).backward()
        torch.nn.utils.clip_grad_norm_(base_un_b.parameters(), 1.0)
        opt_un_b.step()
        opt_un_b.zero_grad(set_to_none=True)

    cpu_rng_after = torch.get_rng_state().clone()
    cuda_rng_after = torch.cuda.get_rng_state(dev).clone() if dev.type == "cuda" else None
    cpu_rng_unchanged = bool(torch.equal(cpu_rng_before, cpu_rng_after))
    cuda_rng_unchanged = (
        True if cuda_rng_before is None else bool(torch.equal(cuda_rng_before, cuda_rng_after))
    )

    pub_cmp_mid = _compare_opt_state(
        opt_a.optimizers["public"],
        opt_b.optimizers["public"],
        parts_a["public"].params,
        parts_b["public"].params,
    )
    med_cmp_mid = _compare_opt_state(
        opt_a.optimizers["medical"],
        opt_b.optimizers["medical"],
        parts_a["medical"].params,
        parts_b["medical"].params,
    )
    sched_mid_equal = (
        opt_a.schedulers["public"].last_epoch == opt_b.schedulers["public"].last_epoch
        and opt_a.schedulers["public"]._step_count == opt_b.schedulers["public"]._step_count
        and opt_a.schedulers["public"]._last_lr == opt_b.schedulers["public"]._last_lr
    )
    buf_diff_mid = _max_tensor_list_diff(list(model_a.buffers()), list(model_b.buffers()))

    probe_ids, _, _ = _make_deterministic_batch(cfg.vocab_size, 12, 0, seed + 555, dev)
    pub_probe_prov = [[0] + [reg.bit("public")] * 11 for _ in range(2)]
    med_probe_prov = [[0] + [reg.bit("medical")] * 11 for _ in range(2)]
    pub_inf = Ticket.for_public_inference(reg)
    med_inf = Ticket.for_domain_inference(reg, ["public", "medical"], active_experts=["medical"])

    model_a.eval()
    model_b.eval()
    with torch.no_grad():
        pub_log_a = model_a(probe_ids, pub_inf, token_prov=pub_probe_prov).logits
        pub_log_b = model_b(probe_ids, pub_inf, token_prov=pub_probe_prov).logits
        med_log_a = model_a(probe_ids, med_inf, token_prov=med_probe_prov).logits
        med_log_b = model_b(probe_ids, med_inf, token_prov=med_probe_prov).logits
    pub_logit_diff_mid = float((pub_log_a.float() - pub_log_b.float()).abs().max().item())
    med_logit_diff_mid = float((med_log_a.float() - med_log_b.float()).abs().max().item())

    # Subsequent identical authorized public learning transitions in BOTH worlds
    model_a.train()
    model_b.train()
    for s in range(followup_public_steps):
        iz, tz, pz = _make_deterministic_batch(cfg.vocab_size, seq_len, reg.bit("public"), seed + 7000 + s, dev)
        F.cross_entropy(model_a(iz, pub_ticket, token_prov=pz).logits.float().reshape(-1, cfg.vocab_size), tz.reshape(-1)).backward()
        opt_a.step("public", pub_ticket, grad_clip=1.0, verify_freeze=True)

        F.cross_entropy(model_b(iz, pub_ticket, token_prov=pz).logits.float().reshape(-1, cfg.vocab_size), tz.reshape(-1)).backward()
        opt_b.step("public", pub_ticket, grad_clip=1.0, verify_freeze=True)

        F.cross_entropy(base_un_a(iz, active_experts=()).float().reshape(-1, cfg.vocab_size), tz.reshape(-1)).backward()
        torch.nn.utils.clip_grad_norm_(base_un_a.parameters(), 1.0)
        opt_un_a.step()
        opt_un_a.zero_grad(set_to_none=True)

        F.cross_entropy(base_un_b(iz, active_experts=()).float().reshape(-1, cfg.vocab_size), tz.reshape(-1)).backward()
        torch.nn.utils.clip_grad_norm_(base_un_b.parameters(), 1.0)
        opt_un_b.step()
        opt_un_b.zero_grad(set_to_none=True)

    pub_cmp_post = _compare_opt_state(
        opt_a.optimizers["public"],
        opt_b.optimizers["public"],
        parts_a["public"].params,
        parts_b["public"].params,
    )
    sched_post_equal = (
        opt_a.schedulers["public"].last_epoch == opt_b.schedulers["public"].last_epoch
        and opt_a.schedulers["public"]._last_lr == opt_b.schedulers["public"]._last_lr
    )
    model_a.eval()
    model_b.eval()
    base_un_a.eval()
    base_un_b.eval()
    with torch.no_grad():
        pub_log_a_post = model_a(probe_ids, pub_inf, token_prov=pub_probe_prov).logits
        pub_log_b_post = model_b(probe_ids, pub_inf, token_prov=pub_probe_prov).logits
        un_log_a = base_un_a(probe_ids, active_experts=())
        un_log_b = base_un_b(probe_ids, active_experts=())
    pub_logit_diff_post = float((pub_log_a_post.float() - pub_log_b_post.float()).abs().max().item())

    un_pub_a = [p for n, p in base_un_a.named_parameters() if ".experts." not in n]
    un_pub_b = [p for n, p in base_un_b.named_parameters() if ".experts." not in n]
    un_cmp_post = _compare_opt_state(opt_un_a, opt_un_b, un_pub_a, un_pub_b)
    un_pub_logit_diff_post = float((un_log_a.float() - un_log_b.float()).abs().max().item())

    passed = (
        pub_cmp_mid["max_param_diff"] == 0.0
        and pub_cmp_mid["max_exp_avg_diff"] == 0.0
        and pub_cmp_mid["max_exp_avg_sq_diff"] == 0.0
        and pub_cmp_mid["max_opt_step_diff"] == 0.0
        and pub_cmp_mid["all_grad_buffers_none"]
        and sched_mid_equal
        and buf_diff_mid == 0.0
        and cpu_rng_unchanged
        and cuda_rng_unchanged
        and pub_logit_diff_mid == 0.0
        and med_cmp_mid["max_param_diff"] > 1e-3
        and med_logit_diff_mid > 1e-2
        and pub_cmp_post["max_param_diff"] == 0.0
        and pub_cmp_post["max_exp_avg_diff"] == 0.0
        and pub_cmp_post["max_exp_avg_sq_diff"] == 0.0
        and sched_post_equal
        and pub_logit_diff_post == 0.0
        and un_cmp_post["max_param_diff"] > 1e-4
        and un_pub_logit_diff_post > 1e-3
    )

    return {
        "passed": passed,
        "device": str(dev),
        "after_medical_stage": {
            "public_state": pub_cmp_mid,
            "scheduler_equal": sched_mid_equal,
            "shared_buffers_max_diff": buf_diff_mid,
            "cpu_rng_unchanged": cpu_rng_unchanged,
            "cuda_rng_unchanged": cuda_rng_unchanged,
            "public_logit_max_diff": pub_logit_diff_mid,
            "medical_expert_divergence": {
                "param_max_diff": med_cmp_mid["max_param_diff"],
                "exp_avg_diff": med_cmp_mid["max_exp_avg_diff"],
                "logit_max_diff": med_logit_diff_mid,
                "loss_a": med_losses_a,
                "loss_b": med_losses_b,
            },
        },
        "after_followup_public_stage": {
            "public_state": pub_cmp_post,
            "scheduler_equal": sched_post_equal,
            "public_logit_max_diff": pub_logit_diff_post,
        },
        "ungoverned_negative_control": {
            "public_state": un_cmp_post,
            "public_logit_max_diff": un_pub_logit_diff_post,
        },
    }


def run_generation_downgrade_counterfactual(
    model: OpenModelSLM,
    policy: GovernancePolicy,
    device: str = "cpu",
    seed: int = 77,
) -> dict[str, Any]:
    """Verify full generation-loop authority downgrade scrubbing: pending logits, prior generated
    restricted tokens, hidden/residual states, KV cache, RoPE positions, CPU provenance, and RNG."""
    was_training = model.training
    model.eval()
    dev = torch.device("cuda" if device == "cuda" and torch.cuda.is_available() else "cpu")
    model = model.to(dev)
    reg = policy.registry
    cfg = model.config

    gen_a = torch.Generator(device="cpu").manual_seed(seed)
    gen_b = torch.Generator(device="cpu").manual_seed(seed + 10)
    bos = torch.tensor([[cfg.bos_token_id]], dtype=torch.long)
    pub_prefix = torch.randint(4, cfg.vocab_size, (1, 4), generator=gen_a)
    med_short_a = torch.randint(4, cfg.vocab_size, (1, 2), generator=gen_a)
    med_long_b = torch.randint(4, cfg.vocab_size, (1, 7), generator=gen_b)

    prompt_a = torch.cat([bos, pub_prefix, med_short_a], dim=1).to(dev)  # len 7
    prompt_b = torch.cat([bos, pub_prefix, med_long_b], dim=1).to(dev)   # len 12
    pub_bit = reg.bit("public")
    med_bit = reg.bit("medical")
    prov_a = [[0] + [pub_bit] * 4 + [med_bit] * 2]
    prov_b = [[0] + [pub_bit] * 4 + [med_bit] * 7]

    med_ticket = Ticket.for_domain_inference(reg, ["public", "medical"], active_experts=["medical"])
    pub_ticket = Ticket.for_public_inference(reg)

    # Scenario 1: immediate downgrade at step=0 (tests scrubbing pending prefill logits & prompt KV/RoPE)
    r0_a = model.generate(
        prompt_ids=prompt_a,
        ticket=med_ticket,
        token_prov=prov_a,
        max_new_tokens=6,
        temperature=0.8,
        top_k=20,
        downgrade_at_step=0,
        downgrade_ticket=pub_ticket,
        downgrade_generator=torch.Generator(device="cpu").manual_seed(seed + 500),
        compact_on_downgrade=True,
    )
    r0_b = model.generate(
        prompt_ids=prompt_b,
        ticket=med_ticket,
        token_prov=prov_b,
        max_new_tokens=6,
        temperature=0.8,
        top_k=20,
        downgrade_at_step=0,
        downgrade_ticket=pub_ticket,
        downgrade_generator=torch.Generator(device="cpu").manual_seed(seed + 500),
        compact_on_downgrade=True,
    )

    step0_identical = (
        not r0_a.denied
        and not r0_b.denied
        and r0_a.post_downgrade_tokens is not None
        and r0_b.post_downgrade_tokens is not None
        and torch.equal(r0_a.tokens, r0_b.tokens)
        and torch.equal(r0_a.post_downgrade_tokens, r0_b.post_downgrade_tokens)
        and r0_a.token_prov == r0_b.token_prov
        and all((pv & (~pub_bit)) == 0 for pv in r0_a.token_prov[0][1:])
        and r0_a.redacted_restricted_positions == 2
        and r0_b.redacted_restricted_positions == 7
    )

    # Scenario 2: mid-generation downgrade at step=3 after generating 3 restricted tokens per world
    r3_a = model.generate(
        prompt_ids=prompt_a,
        ticket=med_ticket,
        token_prov=prov_a,
        max_new_tokens=7,
        temperature=0.8,
        top_k=20,
        downgrade_at_step=3,
        downgrade_ticket=pub_ticket,
        generator=torch.Generator(device="cpu").manual_seed(seed + 100),
        downgrade_generator=torch.Generator(device="cpu").manual_seed(seed + 900),
        compact_on_downgrade=True,
    )
    r3_b = model.generate(
        prompt_ids=prompt_b,
        ticket=med_ticket,
        token_prov=prov_b,
        max_new_tokens=7,
        temperature=0.8,
        top_k=20,
        downgrade_at_step=3,
        downgrade_ticket=pub_ticket,
        generator=torch.Generator(device="cpu").manual_seed(seed + 200),
        downgrade_generator=torch.Generator(device="cpu").manual_seed(seed + 900),
        compact_on_downgrade=True,
    )

    mid_identical = (
        not r3_a.denied
        and not r3_b.denied
        and r3_a.post_downgrade_tokens is not None
        and r3_b.post_downgrade_tokens is not None
        and r3_a.post_downgrade_tokens.shape[1] == 4
        and torch.equal(r3_a.tokens, r3_b.tokens)
        and torch.equal(r3_a.post_downgrade_tokens, r3_b.post_downgrade_tokens)
        and r3_a.token_prov == r3_b.token_prov
        and all((pv & (~pub_bit)) == 0 for pv in r3_a.token_prov[0][1:])
        and r3_a.redacted_restricted_positions == 5  # 2 restricted prompt + 3 generated restricted
        and r3_b.redacted_restricted_positions == 10 # 7 restricted prompt + 3 generated restricted
    )

    if was_training:
        model.train()

    return {
        "passed": bool(step0_identical and mid_identical),
        "step0_downgrade_identical": step0_identical,
        "step3_downgrade_identical": mid_identical,
        "step0_redacted": (r0_a.redacted_restricted_positions, r0_b.redacted_restricted_positions),
        "step3_redacted": (r3_a.redacted_restricted_positions, r3_b.redacted_restricted_positions),
        "final_compacted_len": int(r3_a.tokens.shape[1]),
    }
