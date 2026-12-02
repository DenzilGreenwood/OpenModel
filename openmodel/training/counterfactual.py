"""Two-world, BOS-weight-independence, downgrade-quarantine, and canary leakage proofs."""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn.functional as F

from openmodel.config import ModelConfig
from openmodel.governance.attention import GovernedKVCache
from openmodel.governance.authority import DomainRegistry, Ticket
from openmodel.governance.optimizer import GovernedAdamW
from openmodel.governance.policy import GovernancePolicy, default_openmodel_policy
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
