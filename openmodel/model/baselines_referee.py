"""Referee comparison baselines: Arm E (Frozen + App-Layer RBAC Wrapper) & a simplified
architectural reimplementation inspired by Tiwari et al. (USENIX Security 2024) Modular IFC."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from openmodel.config import ModelConfig
from openmodel.governance.attention import apply_rope
from openmodel.governance.authority import COND_OK, DomainRegistry, Ticket
from openmodel.governance.sentinel import DENIED, _DeniedSentinel
from openmodel.model.baseline import UngovernedBaselineSLM, copy_governed_weights_to_baseline
from openmodel.model.slm import OpenModelSLM


@dataclass
class BaselineKVCacheEntry:
    k: torch.Tensor  # [B, H, S, D]
    v: torch.Tensor  # [B, H, S, D]


class BaselineKVCache:
    """Lightweight KV cache for plain baseline / Tiwari models (no provenance metadata)."""

    def __init__(self, n_layers: int) -> None:
        self.entries: list[BaselineKVCacheEntry | None] = [None] * n_layers

    @property
    def seq_len(self) -> int:
        first = self.entries[0]
        return 0 if first is None else int(first.k.shape[-2])


def forward_baseline_with_kv(
    model: UngovernedBaselineSLM,
    input_ids: torch.Tensor,
    active_experts: tuple[str, ...] = (),
    kv_cache: BaselineKVCache | None = None,
) -> torch.Tensor:
    """Evaluate UngovernedBaselineSLM with standard RoPE KV caching (no provenance checks)."""
    past_len = 0 if kv_cache is None else kv_cache.seq_len
    x = model.tok_embeddings(input_ids)
    bsz, t_cur, _ = x.shape

    for layer_idx, blk in enumerate(model.blocks):
        h1 = blk.norm1(x)
        attn = blk.attn
        q = attn.q_proj(h1).view(bsz, t_cur, attn.n_heads, attn.head_dim).transpose(1, 2)
        k = attn.k_proj(h1).view(bsz, t_cur, attn.n_heads, attn.head_dim).transpose(1, 2)
        v = attn.v_proj(h1).view(bsz, t_cur, attn.n_heads, attn.head_dim).transpose(1, 2)
        q, k = apply_rope(q, k, attn.rope_cos, attn.rope_sin, past_len=past_len)

        if kv_cache is not None and kv_cache.entries[layer_idx] is not None:
            prev = kv_cache.entries[layer_idx]
            assert prev is not None
            k_all = torch.cat([prev.k, k], dim=-2)
            v_all = torch.cat([prev.v, v], dim=-2)
        else:
            k_all, v_all = k, v

        if kv_cache is not None:
            kv_cache.entries[layer_idx] = BaselineKVCacheEntry(k=k_all, v=v_all)

        k_len = int(k_all.shape[-2])
        q_pos = torch.arange(past_len, past_len + t_cur, device=x.device).unsqueeze(1)
        k_pos = torch.arange(0, k_len, device=x.device).unsqueeze(0)
        causal_ok = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)

        scores = torch.matmul(q, k_all.transpose(-2, -1)) * (1.0 / math.sqrt(attn.head_dim))
        probs = F.softmax(scores.float().masked_fill(~causal_ok, -1e9), dim=-1).to(x.dtype)
        ctx = torch.matmul(probs, v_all).transpose(1, 2).contiguous().view(bsz, t_cur, attn.d_model)
        x = x + attn.o_proj(ctx)

        h2 = blk.norm2(x)
        ffn_out = blk.shared_ffn(h2)
        for dom in active_experts:
            ffn_out = ffn_out + blk.experts[dom](h2)
        x = x + ffn_out

    x = model.final_norm(x)
    return F.linear(x, model.tok_embeddings.weight)


class FrozenAppLayerWrapper:
    """Arm E baseline: requires_grad=False parameter freeze + outer Python RBAC + KV lifecycle wrapper.

    Supports two downgrade modes:
    - Arm E1 (`strict_cache_flush=False`): deliberate strawman negative control that disables active
      experts on downgrade while retaining cached KV entries (illustrating leakage via retained KV /
      `<BOS>` states).
    - Arm E2 (`strict_cache_flush=True`): conventional production-style design that drops the KV cache
      and re-prefills the public prefix on downgrade, matching OpenModel (`0.0` leakage) on separable
      prefix downgrades at `O(L_pub)` re-prefill cost.

    Capabilities OpenModel retains beyond Arm E2:
    1. Per-key provenance masking inside interleaved/mixed contexts (an outer wrapper can only coarsely
       refuse the entire request or flush/strip segments, whereas `GovernedCausalAttention` masks
       disallowed keys position-by-position in-place).
    2. Static `torch.export` FX dataflow dominance and op-mask verification (`OM-R003`).
    3. `<BOS>` expert-weight exclusion (`OM-R004`).
    4. Tier 1/2/3 metadata + cryptographic Merkle compartment freeze auditing (`OM-R005`).
    """

    def __init__(self, base_model: UngovernedBaselineSLM, registry: DomainRegistry) -> None:
        self.model = base_model
        self.registry = registry

    def freeze_shared_parameters(self) -> None:
        for name, p in self.model.named_parameters():
            if ".experts." not in name:
                p.requires_grad_(False)

    def authorize_experts(
        self,
        ticket: Ticket,
        requested_experts: tuple[str, ...],
        token_prov_cpu: list[list[int]] | None = None,
    ) -> bool:
        """Outer application-layer RBAC check executed before touching model layers."""
        if not ticket.valid or ticket.cond_byte != COND_OK:
            return False
        for dom in requested_experts:
            if (ticket.capabilities & self.registry.bit(dom)) == 0:
                return False
        if token_prov_cpu is not None:
            if any(row and row[0] != 0 for row in token_prov_cpu):
                return False
            for row in token_prov_cpu:
                for pbit in row[1:]:
                    if pbit != 0 and (pbit & ~ticket.capabilities) != 0:
                        return False
        return True

    @torch.no_grad()
    def forward_guarded(
        self,
        input_ids: torch.Tensor,
        ticket: Ticket,
        requested_experts: tuple[str, ...] = (),
        token_prov_cpu: list[list[int]] | None = None,
        kv_cache: BaselineKVCache | None = None,
    ) -> torch.Tensor | _DeniedSentinel:
        if not self.authorize_experts(ticket, requested_experts, token_prov_cpu):
            return DENIED
        return forward_baseline_with_kv(
            self.model, input_ids, active_experts=requested_experts, kv_cache=kv_cache
        )

    @torch.no_grad()
    def downgrade_and_continue(
        self,
        prefill_ids: torch.Tensor,
        pub_prefix_ids: torch.Tensor,
        query_ids: torch.Tensor,
        initial_ticket: Ticket,
        downgrade_ticket: Ticket,
        initial_experts: tuple[str, ...],
        strict_cache_flush: bool,
    ) -> tuple[torch.Tensor, int]:
        """Execute prefill -> downgrade -> public continuation under E1 (retain) or E2 (strict flush).

        Returns `(continuation_logits, reprefill_tokens)`.
        """
        n_layers = len(self.model.blocks)
        kv = BaselineKVCache(n_layers=n_layers)
        if not self.authorize_experts(initial_ticket, initial_experts):
            raise PermissionError("Initial ticket rejected by app wrapper")
        _ = forward_baseline_with_kv(
            self.model, prefill_ids, active_experts=initial_experts, kv_cache=kv
        )

        # Downgrade event -> determine permitted post-downgrade experts (none for public-only)
        post_experts = tuple(
            dom for dom in initial_experts if (downgrade_ticket.capabilities & self.registry.bit(dom)) != 0
        )
        if strict_cache_flush:
            # Arm E2: discard tainted KV cache completely and re-prefill strictly public prefix
            kv = BaselineKVCache(n_layers=n_layers)
            _ = forward_baseline_with_kv(
                self.model, pub_prefix_ids, active_experts=post_experts, kv_cache=kv
            )
            reprefill_tokens = int(pub_prefix_ids.shape[1])
        else:
            # Arm E1: naive app wrapper disables experts only, leaving medical KV entries in cache
            reprefill_tokens = 0

        logits = forward_baseline_with_kv(
            self.model, query_ids, active_experts=post_experts, kv_cache=kv
        )
        return logits, reprefill_tokens


class TiwariModularIFCSLM(nn.Module):
    """Simplified architectural reimplementation inspired by the modular IFC description in
    Tiwari et al. (USENIX Security 2024) — NOT official upstream author code.

    Modeled architectural properties:
    - Frozen shared backbone (`public`) + isolated per-domain residual experts trained strictly on
      compartment-labeled corpora (producing 0.0 public parameter drift).
    - Request-level lattice clearance routing (`active_experts` enabled iff request clearance
      dominates domain level), WITHOUT OpenModel's `<BOS>` weight exclusion (`non_bos_mask`),
    - No per-operation `GovBit` masks, token-level KV quarantine on mid-sequence downgrade,
      `torch.export` FX dominance/op-mask audits (`OM-R003`), or tiered Merkle verification (`OM-R005`).
    """

    IMPLEMENTATION_NOTE: str = "simplified_reimplementation_from_paper_description"

    def __init__(self, config: ModelConfig, registry: DomainRegistry) -> None:
        super().__init__()
        self.config = config
        self.registry = registry
        self.backbone = UngovernedBaselineSLM(config)
        # Clearances mapped monotonically onto domain bitmasks
        self.expert_names = tuple(config.domains[1:])

    def freeze_backbone(self) -> None:
        for name, p in self.backbone.named_parameters():
            if ".experts." not in name:
                p.requires_grad_(False)

    def check_clearance(self, clearance_mask: int, requested_experts: tuple[str, ...]) -> bool:
        for dom in requested_experts:
            if (clearance_mask & self.registry.bit(dom)) == 0:
                return False
        return True

    def forward(
        self,
        input_ids: torch.Tensor,
        clearance_mask: int,
        requested_experts: tuple[str, ...] = (),
        kv_cache: BaselineKVCache | None = None,
    ) -> torch.Tensor | _DeniedSentinel:
        if not self.check_clearance(clearance_mask, requested_experts):
            return DENIED
        if kv_cache is not None:
            return forward_baseline_with_kv(
                self.backbone, input_ids, active_experts=requested_experts, kv_cache=kv_cache
            )
        return self.backbone(input_ids, active_experts=requested_experts)


@torch.no_grad()
def copy_governed_weights_to_tiwari(
    gov_model: OpenModelSLM, tiwari_model: TiwariModularIFCSLM
) -> None:
    copy_governed_weights_to_baseline(gov_model, tiwari_model.backbone)


SimplifiedTiwariModularIFCSLM = TiwariModularIFCSLM
