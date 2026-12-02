"""OM-R004: BOS-anchored provenance-aware causal attention & CPU-metadata KV quarantine."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from openmodel.governance.authority import OP_MASK_REGISTRY, Ticket
from openmodel.governance.policy import GovernancePolicy
from openmodel.governance.primitives import GovernedLinear, GovernedModule
from openmodel.governance.sentinel import DENIED, is_denied


def build_rope_cache(
    max_seq_len: int, head_dim: int, theta: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute cosine and sine RoPE tables of shape [max_seq_len, head_dim]."""
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32) / half))
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    past_len: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings to q, k of shape [B, H, T, D]."""
    t = q.shape[-2]
    c = cos[past_len : past_len + t].unsqueeze(0).unsqueeze(0).to(q.dtype)
    s = sin[past_len : past_len + t].unsqueeze(0).unsqueeze(0).to(q.dtype)
    q_rot = (q * c) + (_rotate_half(q) * s)
    k_rot = (k * c) + (_rotate_half(k) * s)
    return q_rot, k_rot


@dataclass
class KVCacheEntry:
    """Per-layer KV cache carrying device tensors and CPU-integer provenance metadata."""

    k: torch.Tensor  # [B, H, S, D]
    v: torch.Tensor  # [B, H, S, D]
    k_prov: torch.Tensor  # [B, S] int64 on device
    v_prov: torch.Tensor  # [B, S] int64 on device
    quarantined: torch.Tensor  # [B, S] bool on device
    k_prov_cpu: list[list[int]]
    v_prov_cpu: list[list[int]]
    quarantined_cpu: list[list[bool]]


class GovernedKVCache:
    """Multi-layer KV cache supporting CPU-integer authority downgrade and hard quarantine."""

    def __init__(self, n_layers: int) -> None:
        self.entries: list[KVCacheEntry | None] = [None] * n_layers

    @property
    def seq_len(self) -> int:
        first = self.entries[0]
        return 0 if first is None else int(first.k.shape[-2])

    def apply_authority_downgrade(
        self,
        new_ticket: Ticket,
        policy: GovernancePolicy,
        hard_quarantine: bool = True,
        compact_quarantined: bool = False,
    ) -> int:
        """Quarantine (and optionally compact) cached KV entries whose CPU provenance cannot flow to new_ticket."""
        allowed_src = policy.allowed_source_mask(new_ticket.capabilities)
        inv_allowed = ~allowed_src
        newly_quarantined = 0

        for idx, entry in enumerate(self.entries):
            if entry is None:
                continue

            any_quarantined = False
            for b_idx in range(len(entry.k_prov_cpu)):
                kp_row = entry.k_prov_cpu[b_idx]
                vp_row = entry.v_prov_cpu[b_idx]
                q_row = entry.quarantined_cpu[b_idx]
                for s_idx in range(len(kp_row)):
                    tainted = ((kp_row[s_idx] & inv_allowed) != 0) or (
                        (vp_row[s_idx] & inv_allowed) != 0
                    )
                    if tainted:
                        if idx == 0 and not q_row[s_idx]:
                            newly_quarantined += 1
                        q_row[s_idx] = True
                    if q_row[s_idx]:
                        any_quarantined = True

            if any_quarantined:
                if compact_quarantined and len(entry.quarantined_cpu) == 1:
                    keep_indices = [i for i, q in enumerate(entry.quarantined_cpu[0]) if not q]
                    idx_t = torch.tensor(keep_indices, dtype=torch.long, device=entry.k.device)
                    entry.k = entry.k.index_select(2, idx_t)
                    entry.v = entry.v.index_select(2, idx_t)
                    entry.k_prov = entry.k_prov.index_select(1, idx_t)
                    entry.v_prov = entry.v_prov.index_select(1, idx_t)
                    entry.quarantined = entry.quarantined.index_select(1, idx_t)
                    entry.k_prov_cpu = [[entry.k_prov_cpu[0][i] for i in keep_indices]]
                    entry.v_prov_cpu = [[entry.v_prov_cpu[0][i] for i in keep_indices]]
                    entry.quarantined_cpu = [[False] * len(keep_indices)]
                else:
                    q_dev = torch.tensor(
                        entry.quarantined_cpu, dtype=torch.bool, device=entry.k.device
                    )
                    entry.quarantined = q_dev
                    if hard_quarantine:
                        keep = (~q_dev)[:, None, :, None]
                        entry.k = torch.where(keep, entry.k, torch.zeros_like(entry.k))
                        entry.v = torch.where(keep, entry.v, torch.zeros_like(entry.v))

        return newly_quarantined


class GovernedCausalAttention(GovernedModule):
    """OM-R004: BOS-anchored, provenance-filtered multi-head causal attention (0xF2 proj / 0x72 compute)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        max_seq_len: int,
        policy: GovernancePolicy,
        rope_theta: float = 10000.0,
        dropout: float = 0.0,
    ) -> None:
        proj_mask = OP_MASK_REGISTRY["attn_proj"]  # 0xF2
        compute_mask = OP_MASK_REGISTRY["attn_compute"]  # 0x72
        super().__init__(
            req_mask=compute_mask,
            req_domains_mask=0,
            domain_group="public",
            op_name="attn_compute",
        )
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.max_seq_len = max_seq_len
        self.policy = policy
        self.dropout = dropout

        self.q_proj = GovernedLinear(
            d_model, d_model, req_mask=proj_mask, bias=False, op_name="attn_proj"
        )
        self.k_proj = GovernedLinear(
            d_model, d_model, req_mask=proj_mask, bias=False, op_name="attn_proj"
        )
        self.v_proj = GovernedLinear(
            d_model, d_model, req_mask=proj_mask, bias=False, op_name="attn_proj"
        )
        self.o_proj = GovernedLinear(
            d_model, d_model, req_mask=proj_mask, bias=False, op_name="attn_proj"
        )

        cos, sin = build_rope_cache(max_seq_len, self.head_dim, theta=rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(
        self,
        x: Any,
        ticket: Ticket,
        token_prov: torch.Tensor,
        kv_entry: KVCacheEntry | None = None,
        token_prov_cpu: list[list[int]] | None = None,
    ) -> tuple[Any, KVCacheEntry | None, torch.Tensor]:
        if is_denied(x) or not ticket.is_authorized(self.req_mask, self.req_domains_mask):
            return self._record_denial(), kv_entry, token_prov

        past_len = 0 if kv_entry is None else kv_entry.k.shape[-2]
        self._record_dispatch()

        q_raw = self.q_proj(x, ticket)
        k_raw = self.k_proj(x, ticket)
        v_raw = self.v_proj(x, ticket)
        if is_denied(q_raw) or is_denied(k_raw) or is_denied(v_raw):
            return DENIED, kv_entry, token_prov

        bsz, t_cur, _ = q_raw.shape
        q = q_raw.view(bsz, t_cur, self.n_heads, self.head_dim).transpose(1, 2)
        k_new = k_raw.view(bsz, t_cur, self.n_heads, self.head_dim).transpose(1, 2)
        v_new = v_raw.view(bsz, t_cur, self.n_heads, self.head_dim).transpose(1, 2)

        q, k_new = apply_rope(q, k_new, self.rope_cos, self.rope_sin, past_len=past_len)

        allowed_src = self.policy.allowed_source_mask(ticket.capabilities)
        cur_quarantined = (token_prov & (~allowed_src)) != 0
        if past_len == 0:
            bos_zero = torch.zeros((bsz, 1), dtype=torch.bool, device=token_prov.device)
            if t_cur > 1:
                cur_quarantined = torch.cat([bos_zero, cur_quarantined[:, 1:]], dim=1)
            else:
                cur_quarantined = bos_zero

        if kv_entry is not None:
            k_all = torch.cat([kv_entry.k, k_new], dim=2)
            v_all = torch.cat([kv_entry.v, v_new], dim=2)
            k_prov_all = torch.cat([kv_entry.k_prov, token_prov], dim=1)
            v_prov_all = torch.cat([kv_entry.v_prov, token_prov], dim=1)
            q_mask_all = torch.cat([kv_entry.quarantined, cur_quarantined], dim=1)
        else:
            k_all = k_new
            v_all = v_new
            k_prov_all = token_prov
            v_prov_all = token_prov
            q_mask_all = cur_quarantined

        s_tot = k_all.shape[-2]

        # Pre-softmax provenance visibility J_t = {j <= t : λ(k_j) ⪯ c_t ∧ λ(v_j) ⪯ c_t ∧ ¬quarantined_j}
        kv_visible = (
            ((k_prov_all & (~allowed_src)) == 0)
            & ((v_prov_all & (~allowed_src)) == 0)
            & (~q_mask_all)
        )

        # Anchor j=0 (BOS) strictly when past_len == 0 (pure tensor op for torch.export)
        pos_idx = torch.arange(s_tot, device=x.device)
        bos_anchor = (pos_idx == 0).unsqueeze(0)
        if past_len == 0:
            kv_visible = kv_visible | bos_anchor

        # Causal mask: key_pos <= past_len + query_pos
        q_pos = past_len + torch.arange(t_cur, device=x.device).unsqueeze(1)  # [T, 1]
        k_pos = pos_idx.unsqueeze(0)  # [1, S]
        causal_ok = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)  # [1, 1, T, S]

        attn_mask = causal_ok & kv_visible.unsqueeze(1).unsqueeze(1)  # [B, 1, T, S]

        # Zero-out invisible keys/values prior to attention math to prevent NaN*0 leakage
        k_safe = torch.where(kv_visible[:, None, :, None], k_all, torch.zeros_like(k_all))
        v_safe = torch.where(kv_visible[:, None, :, None], v_all, torch.zeros_like(v_all))

        scores = torch.matmul(q, k_safe.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        scores_f32 = scores.float().masked_fill(~attn_mask, -1e9)
        attn_weights = F.softmax(scores_f32, dim=-1).to(x.dtype)
        if self.training and self.dropout > 0.0:
            attn_weights = F.dropout(attn_weights, p=self.dropout, training=True)

        context = torch.matmul(attn_weights, v_safe)
        context = context.transpose(1, 2).contiguous().view(bsz, t_cur, self.d_model)

        out = self.o_proj(context, ticket)
        if is_denied(out):
            return DENIED, kv_entry, token_prov

        # Propagate attended visible KV provenance onto output token_prov (pure static loop for torch.export)
        kv_source_prov = k_prov_all | v_prov_all  # [B, S]
        attn_2d = attn_mask[:, 0, :, :]  # [B, T, S]
        out_prov = token_prov
        for d_idx in range(len(self.policy.registry)):
            bit = 1 << d_idx
            kv_has_bit = ((kv_source_prov & bit) != 0).unsqueeze(1)  # [B, 1, S]
            exposed = (attn_2d & kv_has_bit).any(dim=-1)  # [B, T]
            out_prov = torch.where(exposed, out_prov | bit, out_prov)
        if past_len == 0:
            non_bos_q = (torch.arange(t_cur, device=x.device) > 0).unsqueeze(0)
            out_prov = torch.where(non_bos_q, out_prov, torch.zeros_like(out_prov))

        new_entry: KVCacheEntry | None = None
        if not torch.compiler.is_compiling():
            inv_allowed = ~allowed_src
            if token_prov_cpu is None:
                cur_cpu = [[0] * t_cur for _ in range(bsz)]
            else:
                cur_cpu = token_prov_cpu
            cur_q_cpu: list[list[bool]] = []
            for b_i, row in enumerate(cur_cpu):
                q_row = [((val & inv_allowed) != 0) for val in row]
                if past_len == 0 and q_row:
                    q_row[0] = False
                cur_q_cpu.append(q_row)

            if kv_entry is not None:
                k_cpu = [kv_entry.k_prov_cpu[b] + cur_cpu[b] for b in range(bsz)]
                v_cpu = [kv_entry.v_prov_cpu[b] + cur_cpu[b] for b in range(bsz)]
                q_cpu = [kv_entry.quarantined_cpu[b] + cur_q_cpu[b] for b in range(bsz)]
            else:
                k_cpu = [list(r) for r in cur_cpu]
                v_cpu = [list(r) for r in cur_cpu]
                q_cpu = cur_q_cpu

            new_entry = KVCacheEntry(
                k=k_all,
                v=v_all,
                k_prov=k_prov_all,
                v_prov=v_prov_all,
                quarantined=q_mask_all,
                k_prov_cpu=k_cpu,
                v_prov_cpu=v_cpu,
                quarantined_cpu=q_cpu,
            )

        return out, new_entry, out_prov
