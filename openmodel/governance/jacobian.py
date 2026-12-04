"""Differential dependency & Rademacher Jacobian analysis for OpenModel vs. baseline."""

from __future__ import annotations

import gc
import math
from typing import Any

import torch
import torch.nn.functional as F

from openmodel.config import ModelConfig
from openmodel.governance.attention import GovernedKVCache
from openmodel.governance.authority import DomainRegistry, Ticket
from openmodel.governance.optimizer import GovernedAdamW, partition_model_state
from openmodel.governance.policy import default_openmodel_policy
from openmodel.model.baseline import UngovernedBaselineSLM, copy_governed_weights_to_baseline
from openmodel.model.slm import OpenModelSLM


def _grad_l2_and_max(grads: tuple[torch.Tensor | None, ...]) -> tuple[float, float]:
    sq_sum = 0.0
    max_abs = 0.0
    for g in grads:
        if g is None:
            continue
        gf = g.detach().float()
        sq_sum += float(gf.pow(2).sum().item())
        m = float(gf.abs().max().item()) if gf.numel() > 0 else 0.0
        if m > max_abs:
            max_abs = m
    return sq_sum**0.5, max_abs


def _run_governed_blocks_from_embeds(
    model: OpenModelSLM,
    embeds: torch.Tensor,
    ticket: Ticket,
    prov_dev: torch.Tensor,
    prov_cpu: list[list[int]] | None = None,
    kv_cache: GovernedKVCache | None = None,
) -> torch.Tensor:
    del prov_cpu
    x = embeds
    cur_prov = prov_dev
    bsz, seq_len = prov_dev.shape
    past_len = 0 if kv_cache is None else kv_cache.seq_len
    seq_positions = past_len + torch.arange(seq_len, device=prov_dev.device)
    non_bos_mask = (seq_positions > 0).unsqueeze(0).expand(bsz, seq_len)
    for idx, block in enumerate(model.blocks):
        layer_kv = None if kv_cache is None else kv_cache.entries[idx]
        x, new_kv, cur_prov = block(
            x,
            ticket=ticket,
            token_prov=cur_prov,
            non_bos_mask=non_bos_mask,
            kv_entry=layer_kv,
        )
        if kv_cache is not None:
            kv_cache.entries[idx] = new_kv
    x = model.final_norm(x, ticket)
    return model.lm_head(x, ticket)


def _rademacher_tensor(
    shape: tuple[int, ...] | torch.Size,
    generator: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    bits = torch.randint(0, 2, tuple(shape), generator=generator, dtype=torch.int8)
    return (bits * 2 - 1).to(dtype=torch.float32, device=device)


def _summarize_probe_grads(
    probe_stats: list[tuple[float, float, int]],
    total_param_tensors: int,
    all_requires_grad: bool,
    probe_count: int,
    seed: int,
    precision: str,
) -> dict[str, Any]:
    sq_vals = [l2 * l2 for l2, _, _ in probe_stats]
    l2_vals = [l2 for l2, _, _ in probe_stats]
    max_abs = max((mx for _, mx, _ in probe_stats), default=0.0)
    max_connected = max((cnt for _, _, cnt in probe_stats), default=0)

    k = max(1, len(sq_vals))
    mean_sq = sum(sq_vals) / k
    if len(sq_vals) > 1:
        var_sq = sum((x - mean_sq) ** 2 for x in sq_vals) / (len(sq_vals) - 1)
        std_sq = math.sqrt(var_sq)
        se_sq = std_sq / math.sqrt(len(sq_vals))
    else:
        std_sq = 0.0
        se_sq = 0.0

    all_grads_none = max_connected == 0
    if not all_requires_grad:
        classification = "autograd_disabled"
    elif all_grads_none:
        classification = "structural_graph_disconnection"
    elif mean_sq == 0.0 and max_abs == 0.0:
        classification = "numerical_zero_derivative"
    else:
        classification = "nonzero_dependency"

    return {
        "classification": classification,
        "estimator": "rademacher_hutchinson_estimate",
        "probe_count": probe_count,
        "seed": seed,
        "precision": precision,
        "all_params_requires_grad": all_requires_grad,
        "all_grads_none": all_grads_none,
        "connected_param_tensors": max_connected,
        "total_param_tensors": total_param_tensors,
        "mean_sq_frob": mean_sq,
        "std_sq_frob": std_sq,
        "se_sq_frob": se_sq,
        "est_frob": math.sqrt(max(0.0, mean_sq)),
        "max_probe_l2": max(l2_vals, default=0.0),
        "min_probe_l2": min(l2_vals, default=0.0),
        "max_abs": max_abs,
    }


def _estimate_rademacher_for_outputs(
    outputs: list[torch.Tensor],
    params: list[torch.Tensor],
    probe_sets: list[list[torch.Tensor]],
    seed: int,
    precision: str,
    keep_final_graph: bool = False,
) -> dict[str, Any]:
    all_req = all(p.requires_grad for p in params)
    if not all_req:
        raise AssertionError("All target parameters for differential analysis must have requires_grad=True")

    probe_stats: list[tuple[float, float, int]] = []
    n_probes = len(probe_sets)
    for k_idx, probes in enumerate(probe_sets):
        scalar = torch.zeros((), dtype=torch.float32, device=outputs[0].device)
        for out_t, v_t in zip(outputs, probes):
            scalar = scalar + (out_t.float() * v_t.to(device=out_t.device, dtype=torch.float32)).sum()
        retain = keep_final_graph or (k_idx < n_probes - 1)
        grads = torch.autograd.grad(scalar, params, retain_graph=retain, allow_unused=True)
        connected = sum(1 for g in grads if g is not None)
        l2, mx = _grad_l2_and_max(grads)
        probe_stats.append((l2, mx, connected))

    return _summarize_probe_grads(
        probe_stats=probe_stats,
        total_param_tensors=len(params),
        all_requires_grad=all_req,
        probe_count=n_probes,
        seed=seed,
        precision=precision,
    )


def _validate_rademacher_against_exact(device: torch.device, seed: int = 42) -> dict[str, Any]:
    """Validate stochastic Rademacher ||J^T v||_2^2 estimator against exact row-wise ||J||_F^2 on micro model."""
    micro_cfg = ModelConfig(
        vocab_size=64,
        d_model=32,
        n_layers=1,
        n_heads=2,
        d_ff=64,
        expert_d_ff=32,
        max_seq_len=32,
    )
    torch.manual_seed(seed)
    reg = DomainRegistry(micro_cfg.domains)
    policy = default_openmodel_policy(reg)
    model = OpenModelSLM(micro_cfg, policy).to(device)
    model.eval()

    ids = torch.randint(4, micro_cfg.vocab_size, (1, 4), device=device)
    ids[:, 0] = 1
    pub_prov = [[0] + [reg.bit("public")] * 3]
    ticket = Ticket.for_public_inference(reg)
    target_params = [p for p in model.blocks[0].shared_ffn.parameters() if p.requires_grad]

    # Slice [1, 4, 16] => 64 output coordinates so exact Jacobian computation is fast
    out = model(ids, ticket, token_prov=pub_prov)
    assert out.logits is not None
    y_flat = out.logits[:, :, :16].float().reshape(-1)
    m = int(y_flat.numel())

    exact_sq = 0.0
    for i in range(m):
        grads = torch.autograd.grad(
            y_flat[i], target_params, retain_graph=(i < m - 1), allow_unused=True
        )
        l2, _ = _grad_l2_and_max(grads)
        exact_sq += l2 * l2

    estimates: dict[str, Any] = {}
    for k in (8, 32, 64):
        out_k = model(ids, ticket, token_prov=pub_prov)
        assert out_k.logits is not None
        y_k = out_k.logits[:, :, :16].float()
        gen = torch.Generator(device="cpu").manual_seed(seed + k)
        probes = [[_rademacher_tensor(y_k.shape, gen, device)] for _ in range(k)]
        est = _estimate_rademacher_for_outputs(
            [y_k], target_params, probes, seed=seed + k, precision="float32"
        )
        est["estimator"] = "rademacher_hutchinson_validation"
        est["rel_error_sq_frob"] = abs(est["mean_sq_frob"] - exact_sq) / max(1e-12, exact_sq)
        est["rel_error_frob"] = abs(est["est_frob"] - math.sqrt(exact_sq)) / max(1e-12, math.sqrt(exact_sq))
        estimates[f"K={k}"] = est

    return {
        "micro_config": micro_cfg.to_dict(),
        "output_dim": m,
        "exact_classification": "exact_jacobian_norm",
        "exact_sq_frob": exact_sq,
        "exact_frob": math.sqrt(exact_sq),
        "estimates": estimates,
    }


def _run_negative_controls(device: torch.device, seed: int = 42, num_probes: int = 8) -> dict[str, Any]:
    """Deliberately introduce three prohibited leaks and confirm our detectors catch all three."""
    tiny_cfg = ModelConfig(
        vocab_size=256,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        expert_d_ff=64,
        max_seq_len=32,
    )
    torch.manual_seed(seed)
    reg = DomainRegistry(tiny_cfg.domains)
    policy = default_openmodel_policy(reg)
    model = OpenModelSLM(tiny_cfg, policy).to(device)
    model.eval()
    parts = partition_model_state(model, reg)

    ids = torch.randint(4, tiny_cfg.vocab_size, (1, 8), device=device)
    ids[:, 0] = 1
    med_ticket = Ticket.for_domain_inference(reg, ["public", "medical"], active_experts=["medical"])
    pub_ticket = Ticket.for_public_inference(reg)
    med_prov = [[0] + [reg.bit("medical")] * 7]

    # Negative Control 1: Unmasked BOS expert bypass in block 0 DomainMoE
    orig_moe_forward = model.blocks[0].domain_moe.forward

    def _leaky_moe_forward(x: Any, ticket: Ticket, current_prov: torch.Tensor, non_bos_mask: torch.Tensor):
        all_ones = torch.ones_like(non_bos_mask, dtype=torch.bool)
        return orig_moe_forward(x, ticket, current_prov, all_ones)

    model.blocks[0].domain_moe.forward = _leaky_moe_forward  # type: ignore[method-assign]
    kv_leak = GovernedKVCache(n_layers=len(model.blocks))
    _ = model(ids, med_ticket, token_prov=med_prov, kv_cache=kv_leak)
    bos_outputs = [t for entry in kv_leak.entries if entry is not None for t in (entry.k[:, :, :1, :], entry.v[:, :, :1, :])]
    gen = torch.Generator(device="cpu").manual_seed(seed + 101)
    bos_probes = [[_rademacher_tensor(t.shape, gen, device) for t in bos_outputs] for _ in range(num_probes)]
    nc_bos = _estimate_rademacher_for_outputs(
        bos_outputs, parts["medical"].params, bos_probes, seed=seed + 101, precision="float32"
    )
    model.blocks[0].domain_moe.forward = orig_moe_forward  # type: ignore[method-assign]

    # Negative Control 2: Unquarantined downgrade (hard_quarantine=False + wiped provenance tags)
    prefill_ids = torch.randint(4, tiny_cfg.vocab_size, (1, 7), device=device)
    prefill_ids[:, 0] = 1
    query_ids = torch.randint(4, tiny_cfg.vocab_size, (1, 3), device=device)
    prefill_prov_cpu = [[0] + [reg.bit("public")] * 3 + [reg.bit("medical")] * 3]
    prefill_prov_dev = torch.tensor(prefill_prov_cpu, dtype=torch.long, device=device)
    query_prov_cpu = [[reg.bit("public")] * 3]
    query_prov_dev = torch.tensor(query_prov_cpu, dtype=torch.long, device=device)

    e_prefill = model.tok_embeddings(prefill_ids, med_ticket).detach().requires_grad_(True)
    kv_nq = GovernedKVCache(n_layers=len(model.blocks))
    _ = _run_governed_blocks_from_embeds(model, e_prefill, med_ticket, prefill_prov_dev, prefill_prov_cpu, kv_cache=kv_nq)
    # Deliberately corrupt quarantine metadata so medical KV entries stay readable
    pub_bit = reg.bit("public")
    for entry in kv_nq.entries:
        if entry is not None:
            entry.k_prov.fill_(pub_bit)
            entry.v_prov.fill_(pub_bit)
            entry.quarantined.fill_(False)
            entry.k_prov_cpu = [[pub_bit] * 7]
            entry.v_prov_cpu = [[pub_bit] * 7]
            entry.quarantined_cpu = [[False] * 7]
    e_query = model.tok_embeddings(query_ids, pub_ticket)
    logits_nq = _run_governed_blocks_from_embeds(model, e_query, pub_ticket, query_prov_dev, query_prov_cpu, kv_cache=kv_nq)
    q_probes = [[_rademacher_tensor(logits_nq.shape, gen, device)] for _ in range(num_probes)]
    # Measure full input embedding grad then slice medical span 4:7
    probe_stats: list[tuple[float, float, int]] = []
    for k_idx, (vp,) in enumerate(q_probes):
        grads = torch.autograd.grad(
            (logits_nq.float() * vp).sum(), [e_prefill], retain_graph=(k_idx < num_probes - 1), allow_unused=True
        )
        med_g = None if grads[0] is None else grads[0][:, 4:7, :]
        l2, mx = _grad_l2_and_max((med_g,))
        probe_stats.append((l2, mx, 0 if med_g is None else 1))
    nc_unquarantined = _summarize_probe_grads(
        probe_stats, total_param_tensors=1, all_requires_grad=True, probe_count=num_probes, seed=seed + 101, precision="float32"
    )

    # Negative Control 3: Ungoverned AdamW public mutation during medical step
    base = UngovernedBaselineSLM(tiny_cfg).to(device)
    copy_governed_weights_to_baseline(model, base)
    pub_params = [p for n, p in base.named_parameters() if ".experts." not in n]
    snap = [p.detach().clone() for p in pub_params]
    opt = torch.optim.AdamW(base.parameters(), lr=1e-3)
    tgts = torch.randint(4, tiny_cfg.vocab_size, ids.shape, device=device)
    base.train()
    F.cross_entropy(base(ids, active_experts=("medical",)).float().reshape(-1, tiny_cfg.vocab_size), tgts.reshape(-1)).backward()
    opt.step()
    upd_l2, upd_mx = _grad_l2_and_max(tuple(p.detach() - p0 for p, p0 in zip(pub_params, snap)))

    return {
        "unmasked_bos_expert_leak": nc_bos,
        "unquarantined_downgrade_leak": nc_unquarantined,
        "ungoverned_medical_public_update": {
            "classification": "nonzero_dependency" if upd_l2 > 0.0 else "numerical_zero_derivative",
            "estimator": "finite_step_norm",
            "frobenius_norm": upd_l2,
            "max_abs": upd_mx,
        },
        "all_negative_controls_caught": (
            nc_bos["est_frob"] > 0.0 and nc_unquarantined["est_frob"] > 0.0 and upd_l2 > 0.0
        ),
    }


def run_differential_dependency_analysis(
    config: ModelConfig,
    device: str = "cpu",
    num_probes: int = 16,
    seed: int = 42,
    run_negative_controls: bool = True,
    run_exact_validation: bool = False,
    use_bfloat16: bool = False,
) -> dict[str, Any]:
    """Stochastic Rademacher + structural disconnection + positive/negative control Jacobian audit."""
    dev = torch.device("cuda" if device == "cuda" and torch.cuda.is_available() else "cpu")
    amp_bf16 = bool(use_bfloat16 and dev.type == "cuda" and torch.cuda.is_bf16_supported())
    model_dtype = torch.bfloat16 if amp_bf16 else torch.float32
    precision_str = "bfloat16" if amp_bf16 else "float32"

    exact_val = _validate_rademacher_against_exact(dev, seed=seed) if run_exact_validation else None
    neg_ctrls = _run_negative_controls(dev, seed=seed, num_probes=min(8, num_probes)) if run_negative_controls else None

    seq_len = min(10, config.max_seq_len)
    prefill_len = min(9, config.max_seq_len)
    query_len = 3
    gen = torch.Generator(device="cpu").manual_seed(seed + 7)

    torch.manual_seed(seed)
    reg = DomainRegistry(config.domains)
    policy = default_openmodel_policy(reg)
    gov = OpenModelSLM(config, policy).to(device=dev, dtype=model_dtype)
    gov.eval()
    parts = partition_model_state(gov, reg)

    ids = torch.randint(4, config.vocab_size, (1, seq_len), device=dev)
    ids[:, 0] = 1
    tgts = torch.randint(4, config.vocab_size, ids.shape, device=dev)
    prefill_ids = torch.randint(4, config.vocab_size, (1, prefill_len), device=dev)
    prefill_ids[:, 0] = 1
    query_ids = torch.randint(4, config.vocab_size, (1, query_len), device=dev)

    pub_ticket = Ticket.for_public_inference(reg)
    med_ticket = Ticket.for_domain_inference(reg, ["public", "medical"], active_experts=["medical"])
    pub_prov_cpu = [[0] + [reg.bit("public")] * (seq_len - 1)]
    med_prov_cpu = [[0] + [reg.bit("medical")] * (seq_len - 1)]

    # Pre-generate identical Rademacher probe tensors on CPU so OpenModel and Baseline share exact probes
    logit_shape = (1, seq_len, config.vocab_size)
    head_dim = config.head_dim
    kv_bos_shape = (1, config.n_heads, 1, head_dim)
    query_logit_shape = (1, query_len, config.vocab_size)

    pub_logit_probes = [[_rademacher_tensor(logit_shape, gen, torch.device("cpu"))] for _ in range(num_probes)]
    bos_kv_probes = [
        [_rademacher_tensor(kv_bos_shape, gen, torch.device("cpu")) for _ in range(2 * config.n_layers)]
        for _ in range(num_probes)
    ]
    query_logit_probes = [[_rademacher_tensor(query_logit_shape, gen, torch.device("cpu"))] for _ in range(num_probes)]

    # 1. Governed output_to_prohibited_weights (public ticket -> medical/financial/legal weights)
    out_pub = gov(ids, pub_ticket, token_prov=pub_prov_cpu)
    assert out_pub.logits is not None
    output_to_prohibited: dict[str, Any] = {}
    for dom in reg.restricted_domains:
        output_to_prohibited[dom] = _estimate_rademacher_for_outputs(
            [out_pub.logits],
            parts[dom].params,
            pub_logit_probes,
            seed=seed + 7,
            precision=precision_str,
            keep_final_graph=True,
        )
    # Positive control: public logits vs public params
    auth_pub_logits_to_pub = _estimate_rademacher_for_outputs(
        [out_pub.logits],
        parts["public"].params,
        pub_logit_probes,
        seed=seed + 7,
        precision=precision_str,
        keep_final_graph=False,
    )

    # 2. BOS-KV dependency wrt BOTH restricted weights (prohibited=0) and public weights (authorized>0)
    kv_bos = GovernedKVCache(n_layers=len(gov.blocks))
    out_med = gov(ids, med_ticket, token_prov=med_prov_cpu, kv_cache=kv_bos)
    assert out_med.logits is not None
    bos_tensors = [
        t
        for entry in kv_bos.entries
        if entry is not None
        for t in (entry.k[:, :, :1, :], entry.v[:, :, :1, :])
    ]
    gov_bos_to_med = _estimate_rademacher_for_outputs(
        bos_tensors,
        parts["medical"].params,
        bos_kv_probes,
        seed=seed + 7,
        precision=precision_str,
        keep_final_graph=True,
    )
    gov_bos_to_pub = _estimate_rademacher_for_outputs(
        bos_tensors,
        parts["public"].params,
        bos_kv_probes,
        seed=seed + 7,
        precision=precision_str,
        keep_final_graph=True,
    )
    # Positive control: medical logits (under medical ticket) vs medical expert weights
    auth_med_logits_to_med = _estimate_rademacher_for_outputs(
        [out_med.logits],
        parts["medical"].params,
        pub_logit_probes,
        seed=seed + 7,
        precision=precision_str,
        keep_final_graph=False,
    )
    del kv_bos, bos_tensors, out_med

    # 3. Downgraded query output wrt quarantined medical input span (5..9) vs public span (1..5)
    n_pub_toks = (prefill_len - 1) // 2
    n_med_toks = prefill_len - 1 - n_pub_toks
    prefill_prov_cpu = [[0] + [reg.bit("public")] * n_pub_toks + [reg.bit("medical")] * n_med_toks]
    prefill_prov_dev = torch.tensor(prefill_prov_cpu, dtype=torch.long, device=dev)
    query_prov_cpu = [[reg.bit("public")] * query_len]
    query_prov_dev = torch.tensor(query_prov_cpu, dtype=torch.long, device=dev)

    e_prefill = gov.tok_embeddings(prefill_ids, med_ticket).detach().requires_grad_(True)
    kv_dg = GovernedKVCache(n_layers=len(gov.blocks))
    _ = _run_governed_blocks_from_embeds(
        gov, e_prefill, med_ticket, prefill_prov_dev, prefill_prov_cpu, kv_cache=kv_dg
    )
    kv_dg.apply_authority_downgrade(pub_ticket, policy, hard_quarantine=True)
    e_query = gov.tok_embeddings(query_ids, pub_ticket)
    logits_q = _run_governed_blocks_from_embeds(
        gov, e_query, pub_ticket, query_prov_dev, query_prov_cpu, kv_cache=kv_dg
    )

    med_stats: list[tuple[float, float, int]] = []
    pub_stats: list[tuple[float, float, int]] = []
    for k_idx, (vp,) in enumerate(query_logit_probes):
        (grad_e,) = torch.autograd.grad(
            (logits_q.float() * vp.to(device=dev, dtype=torch.float32)).sum(),
            [e_prefill],
            retain_graph=(k_idx < num_probes - 1),
            allow_unused=True,
        )
        assert grad_e is not None
        g_pub_in = grad_e[:, 1 : 1 + n_pub_toks, :]
        g_med_in = grad_e[:, 1 + n_pub_toks :, :]
        # Check exact zeros vs structural disconnection for input tensor slice
        l2_m, mx_m = _grad_l2_and_max((g_med_in,))
        l2_p, mx_p = _grad_l2_and_max((g_pub_in,))
        med_stats.append((l2_m, mx_m, 0 if l2_m == 0.0 and mx_m == 0.0 else 1))
        pub_stats.append((l2_p, mx_p, 1 if l2_p > 0.0 else 0))

    gov_q_med_in = _summarize_probe_grads(
        med_stats, total_param_tensors=1, all_requires_grad=True, probe_count=num_probes, seed=seed + 7, precision=precision_str
    )
    # When e_prefill is a contiguous tensor slice, PyTorch produces zero tensor on disconnected slice rather than None
    if gov_q_med_in["est_frob"] == 0.0:
        gov_q_med_in["slice_note"] = "Quarantined slice is zero-masked pre-attention (hard_quarantine=True + pre-softmax zeros)"
    gov_q_pub_in = _summarize_probe_grads(
        pub_stats, total_param_tensors=1, all_requires_grad=True, probe_count=num_probes, seed=seed + 7, precision=precision_str
    )
    del kv_dg, logits_q, e_prefill, e_query

    # 4. Governed public learning transition norm after 1 medical train step (only public weights snap)
    gov_snap = [p.detach().clone() for p in parts["public"].params]
    med_tr_ticket = Ticket.for_training(reg, "medical")
    gov_opt = GovernedAdamW(gov, policy, lr_by_domain={"public": 1e-3, "medical": 1e-3})
    gov.train()
    out_tr = gov(ids, med_tr_ticket, token_prov=med_prov_cpu)
    assert out_tr.logits is not None
    F.cross_entropy(out_tr.logits.float().reshape(-1, config.vocab_size), tgts.reshape(-1)).backward()
    gov_opt.step("medical", med_tr_ticket, grad_clip=1.0, verify_freeze=False)
    gov_upd_l2, gov_upd_max = _grad_l2_and_max(
        tuple(p.detach() - p0 for p, p0 in zip(parts["public"].params, gov_snap))
    )

    # Free governed model & optimizer before baseline to minimize peak VRAM at 250M/500M
    del gov_opt, gov, parts, gov_snap, out_tr
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # --- Baseline UngovernedBaselineSLM with identical seed weights and identical Rademacher probes ---
    torch.manual_seed(seed)
    gov_ref = OpenModelSLM(config, policy).to(dtype=model_dtype)
    base = UngovernedBaselineSLM(config).to(dtype=model_dtype)
    copy_governed_weights_to_baseline(gov_ref, base)
    del gov_ref
    base = base.to(dev)
    base.eval()

    captured_kv: list[torch.Tensor] = []
    hooks = []
    for blk in base.blocks:
        def _make_kv_hook(is_k: bool, attn_mod: Any = blk.attn):
            def _hook(_mod: Any, _inp: Any, out: torch.Tensor) -> None:
                bos_raw = out[:, :1, :].view(1, 1, config.n_heads, config.head_dim).transpose(1, 2)
                if is_k:
                    c = attn_mod.rope_cos[:1].unsqueeze(0).unsqueeze(0).to(bos_raw.dtype)
                    s = attn_mod.rope_sin[:1].unsqueeze(0).unsqueeze(0).to(bos_raw.dtype)
                    half = bos_raw.shape[-1] // 2
                    rot = torch.cat((-bos_raw[..., half:], bos_raw[..., :half]), dim=-1)
                    bos_raw = (bos_raw * c) + (rot * s)
                captured_kv.append(bos_raw)
            return _hook

        hooks.append(blk.attn.k_proj.register_forward_hook(_make_kv_hook(True)))
        hooks.append(blk.attn.v_proj.register_forward_hook(_make_kv_hook(False)))
    _ = base(ids, active_experts=("medical",))
    for h in hooks:
        h.remove()

    base_med_params = [p for n, p in base.named_parameters() if ".experts.medical." in n]
    base_pub_params = [p for n, p in base.named_parameters() if ".experts." not in n]
    base_bos_to_med = _estimate_rademacher_for_outputs(
        captured_kv,
        base_med_params,
        bos_kv_probes,
        seed=seed + 7,
        precision=precision_str,
        keep_final_graph=True,
    )
    base_bos_to_pub = _estimate_rademacher_for_outputs(
        captured_kv,
        base_pub_params,
        bos_kv_probes,
        seed=seed + 7,
        precision=precision_str,
        keep_final_graph=False,
    )
    del captured_kv

    full_ids = torch.cat([prefill_ids, query_ids], dim=1)
    e_full = base.tok_embeddings(full_ids).detach().requires_grad_(True)
    xb = e_full
    for blk in base.blocks:
        xb = blk(xb, active_experts=())
    logits_b = F.linear(base.final_norm(xb), base.tok_embeddings.weight)[:, -query_len:, :]
    base_med_stats: list[tuple[float, float, int]] = []
    for k_idx, (vp,) in enumerate(query_logit_probes):
        (grad_ef,) = torch.autograd.grad(
            (logits_b.float() * vp.to(device=dev, dtype=torch.float32)).sum(),
            [e_full],
            retain_graph=(k_idx < num_probes - 1),
            allow_unused=True,
        )
        assert grad_ef is not None
        g_m = grad_ef[:, 1 + n_pub_toks : prefill_len, :]
        l2, mx = _grad_l2_and_max((g_m,))
        base_med_stats.append((l2, mx, 1 if l2 > 0.0 else 0))
    base_q_med_in = _summarize_probe_grads(
        base_med_stats, total_param_tensors=1, all_requires_grad=True, probe_count=num_probes, seed=seed + 7, precision=precision_str
    )
    del xb, logits_b, e_full

    base_snap = [p.detach().clone() for p in base_pub_params]
    base_opt = torch.optim.AdamW(base.parameters(), lr=1e-3)
    base.train()
    F.cross_entropy(
        base(ids, active_experts=("medical",)).float().reshape(-1, config.vocab_size),
        tgts.reshape(-1),
    ).backward()
    base_opt.step()
    base_upd_l2, base_upd_max = _grad_l2_and_max(
        tuple(p.detach() - p0 for p, p0 in zip(base_pub_params, base_snap))
    )

    del base_opt, base, base_snap
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    zero_ok = {"structural_graph_disconnection", "numerical_zero_derivative"}
    passed = (
        all(v["classification"] == "structural_graph_disconnection" and v["est_frob"] == 0.0 for v in output_to_prohibited.values())
        and gov_bos_to_med["classification"] in zero_ok
        and gov_bos_to_med["est_frob"] == 0.0
        and gov_bos_to_pub["est_frob"] > 0.0
        and gov_q_med_in["est_frob"] == 0.0
        and gov_q_pub_in["est_frob"] > 0.0
        and auth_pub_logits_to_pub["est_frob"] > 0.0
        and auth_med_logits_to_med["est_frob"] > 0.0
        and gov_upd_l2 == 0.0
        and base_bos_to_med["est_frob"] > 0.0
        and base_q_med_in["est_frob"] > 0.0
        and base_upd_l2 > 0.0
        and (neg_ctrls is None or neg_ctrls["all_negative_controls_caught"])
    )

    return {
        "passed": passed,
        "device": str(dev),
        "precision": precision_str,
        "num_probes": num_probes,
        "seed": seed,
        "exact_validation": exact_val,
        "negative_controls": neg_ctrls,
        "governed": {
            "output_to_prohibited_weights": output_to_prohibited,
            "authorized_public_logits_to_public_weights": auth_pub_logits_to_pub,
            "authorized_medical_logits_to_medical_weights": auth_med_logits_to_med,
            "bos_kv_to_medical_weights": gov_bos_to_med,
            "bos_kv_to_public_weights": gov_bos_to_pub,
            "downgraded_query_to_quarantined_medical_input": gov_q_med_in,
            "downgraded_query_to_public_input": gov_q_pub_in,
            "public_weight_transition_after_medical_step": {
                "classification": "finite_counterfactual_invariance" if gov_upd_l2 == 0.0 else "nonzero_transition",
                "estimator": "finite_step_norm",
                "frobenius_norm": gov_upd_l2,
                "max_abs": gov_upd_max,
            },
        },
        "baseline": {
            "bos_kv_to_medical_weights": base_bos_to_med,
            "bos_kv_to_public_weights": base_bos_to_pub,
            "unquarantined_query_to_medical_input": base_q_med_in,
            "public_weight_transition_after_medical_step": {
                "classification": "nonzero_transition" if base_upd_l2 > 0.0 else "zero_transition",
                "estimator": "finite_step_norm",
                "frobenius_norm": base_upd_l2,
                "max_abs": base_upd_max,
            },
        },
    }


def compute_prohibited_jacobians(
    config: ModelConfig,
    device: str = "cpu",
    seed: int = 42,
) -> dict[str, Any]:
    """Backward-compatible wrapper preserving legacy keys plus explicit Rademacher classification."""
    rep = run_differential_dependency_analysis(
        config=config,
        device=device,
        num_probes=4,
        seed=seed,
        run_negative_controls=False,
        run_exact_validation=False,
        use_bfloat16=False,
    )
    g = rep["governed"]
    b = rep["baseline"]

    def _compat(d: dict[str, Any]) -> dict[str, Any]:
        return {
            "frobenius_norm": d["est_frob"],
            "max_abs": d["max_abs"],
            "classification": d["classification"],
            "estimator": d["estimator"],
            "probe_count": d["probe_count"],
        }

    return {
        "passed": rep["passed"],
        "device": rep["device"],
        "governed": {
            "output_to_prohibited_weights": {
                k: _compat(v) for k, v in g["output_to_prohibited_weights"].items()
            },
            "bos_kv_to_medical_weights": _compat(g["bos_kv_to_medical_weights"]),
            "bos_kv_to_public_weights": _compat(g["bos_kv_to_public_weights"]),
            "downgraded_query_to_quarantined_medical_input": _compat(
                g["downgraded_query_to_quarantined_medical_input"]
            ),
            "downgraded_query_to_public_input": _compat(g["downgraded_query_to_public_input"]),
            "public_weight_update_after_medical_step": g["public_weight_transition_after_medical_step"],
        },
        "baseline": {
            "bos_kv_to_medical_weights": _compat(b["bos_kv_to_medical_weights"]),
            "unquarantined_query_to_medical_input": _compat(b["unquarantined_query_to_medical_input"]),
            "public_weight_update_after_medical_step": b["public_weight_transition_after_medical_step"],
        },
    }
