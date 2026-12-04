"""OM-R004: BOS-anchored provenance-aware causal attention & canonical device-tensor KV quarantine."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from openmodel.governance.authority import OP_MASK_REGISTRY, Ticket
from openmodel.governance.policy import GovernancePolicy
from openmodel.governance.primitives import GovernedLinear, GovernedModule, TensorTicket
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
    """Per-layer KV cache carrying canonical device tensors for K, V, provenance, and quarantine.

    CPU list views (`k_prov_cpu`, `v_prov_cpu`, `quarantined_cpu`) are derived directly from the
    device tensors on demand so provenance is never duplicated or out of sync.
    """

    k: torch.Tensor            # [B, H, S, D]
    v: torch.Tensor            # [B, H, S, D]
    k_prov: torch.Tensor       # [B, S] int64 on device
    v_prov: torch.Tensor       # [B, S] int64 on device
    quarantined: torch.Tensor  # [B, S] bool on device

    @property
    def k_prov_cpu(self) -> list[list[int]]:
        return self.k_prov.detach().cpu().tolist()

    @k_prov_cpu.setter
    def k_prov_cpu(self, value: list[list[int]]) -> None:
        self.k_prov = torch.tensor(value, dtype=torch.long, device=self.k.device)

    @property
    def v_prov_cpu(self) -> list[list[int]]:
        return self.v_prov.detach().cpu().tolist()

    @v_prov_cpu.setter
    def v_prov_cpu(self, value: list[list[int]]) -> None:
        self.v_prov = torch.tensor(value, dtype=torch.long, device=self.v.device)

    @property
    def quarantined_cpu(self) -> list[list[bool]]:
        return self.quarantined.detach().cpu().tolist()

    @quarantined_cpu.setter
    def quarantined_cpu(self, value: list[list[bool]]) -> None:
        self.quarantined = torch.tensor(value, dtype=torch.bool, device=self.k.device)


class GovernedKVCache:
    """Multi-layer KV cache supporting vectorized tensor authority downgrade and hard quarantine."""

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
        """Quarantine (and optionally compact) cached KV entries whose provenance cannot flow to new_ticket."""
        allowed_src = policy.allowed_source_mask(new_ticket.capabilities)
        inv_allowed = ~allowed_src
        newly_quarantined = 0

        for idx, entry in enumerate(self.entries):
            if entry is None:
                continue

            tainted = ((entry.k_prov & inv_allowed) != 0) | ((entry.v_prov & inv_allowed) != 0)
            if entry.k_prov.shape[1] > 0:
                tainted = tainted.clone()
                tainted[:, 0] = False  # Position 0 (<BOS>) is anchored at lattice bottom

            if idx == 0:
                newly_quarantined = int((tainted & ~entry.quarantined).sum().item())

            q_dev = entry.quarantined | tainted
            if bool(q_dev.any().item()):
                if compact_quarantined:
                    keep_mask = ~q_dev  # [B, S]
                    counts = keep_mask.sum(dim=1)
                    if not bool((counts == counts[0]).all().item()):
                        raise ValueError(
                            "Cannot compact ragged quarantined masks in a single rectangular KV cache; "
                            "use uniform provenance masks or compact_quarantined=False"
                        )
                    bsz = entry.k.shape[0]
                    keep_len = int(counts[0].item())
                    if bsz == 1:
                        idx_t = torch.nonzero(keep_mask[0], as_tuple=False).squeeze(-1)
                        entry.k = entry.k.index_select(2, idx_t)
                        entry.v = entry.v.index_select(2, idx_t)
                        entry.k_prov = entry.k_prov.index_select(1, idx_t)
                        entry.v_prov = entry.v_prov.index_select(1, idx_t)
                        entry.quarantined = torch.zeros(
                            (1, keep_len), dtype=torch.bool, device=entry.k.device
                        )
                    else:
                        row_idx = torch.stack(
                            [torch.nonzero(keep_mask[b], as_tuple=False).squeeze(-1) for b in range(bsz)],
                            dim=0,
                        )
                        idx_4d = row_idx[:, None, :, None].expand(
                            bsz, entry.k.shape[1], keep_len, entry.k.shape[3]
                        )
                        entry.k = torch.gather(entry.k, 2, idx_4d)
                        entry.v = torch.gather(entry.v, 2, idx_4d)
                        entry.k_prov = torch.gather(entry.k_prov, 1, row_idx)
                        entry.v_prov = torch.gather(entry.v_prov, 1, row_idx)
                        entry.quarantined = torch.zeros(
                            (bsz, keep_len), dtype=torch.bool, device=entry.k.device
                        )
                else:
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
        proj_mask = OP_MASK_REGISTRY["attn_proj"]        # 0xF2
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
        ticket: Ticket | TensorTicket,
        token_prov: torch.Tensor,
        kv_entry: KVCacheEntry | None = None,
        token_prov_cpu: list[list[int]] | None = None,
    ) -> tuple[Any, KVCacheEntry | None, torch.Tensor]:
        del token_prov_cpu  # Canonical provenance is maintained strictly on device tensors
        ok, x_g = self._guard_tensor_or_authorize(x, ticket)
        if not ok:
            return x_g, kv_entry, token_prov

        past_len = 0 if kv_entry is None else kv_entry.k.shape[-2]

        q_raw = self.q_proj(x_g, ticket)
        k_raw = self.k_proj(x_g, ticket)
        v_raw = self.v_proj(x_g, ticket)
        if is_denied(q_raw) or is_denied(k_raw) or is_denied(v_raw):
            return DENIED, kv_entry, token_prov

        bsz, t_cur, _ = q_raw.shape
        q = q_raw.view(bsz, t_cur, self.n_heads, self.head_dim).transpose(1, 2)
        k_new = k_raw.view(bsz, t_cur, self.n_heads, self.head_dim).transpose(1, 2)
        v_new = v_raw.view(bsz, t_cur, self.n_heads, self.head_dim).transpose(1, 2)

        q, k_new = apply_rope(q, k_new, self.rope_cos, self.rope_sin, past_len=past_len)

        if isinstance(ticket, TensorTicket):
            allowed_src_t = torch.zeros_like(ticket.capabilities)
            for cap_val, src_mask in enumerate(self.policy.source_mask_lookup_table()):
                if src_mask != 0:
                    allowed_src_t = torch.where(
                        ticket.capabilities == cap_val,
                        torch.full_like(ticket.capabilities, src_mask),
                        allowed_src_t,
                    )
            allowed_src: int | torch.Tensor = allowed_src_t
        else:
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

        # Anchor j=0 (BOS) strictly by sequence position 0
        pos_idx = torch.arange(s_tot, device=x_g.device)
        bos_anchor = (pos_idx == 0).unsqueeze(0)
        kv_visible = kv_visible | bos_anchor

        # Causal mask: key_pos <= past_len + query_pos
        q_pos = past_len + torch.arange(t_cur, device=x_g.device).unsqueeze(1)  # [T, 1]
        k_pos = pos_idx.unsqueeze(0)  # [1, S]
        causal_ok = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)  # [1, 1, T, S]

        attn_mask = causal_ok & kv_visible.unsqueeze(1).unsqueeze(1)  # [B, 1, T, S]

        # Zero-out invisible keys/values prior to attention math to prevent NaN*0 leakage
        k_safe = torch.where(kv_visible[:, None, :, None], k_all, torch.zeros_like(k_all))
        v_safe = torch.where(kv_visible[:, None, :, None], v_all, torch.zeros_like(v_all))

        scores = torch.matmul(q, k_safe.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        scores_f32 = scores.float().masked_fill(~attn_mask, -1e9)
        attn_weights = F.softmax(scores_f32, dim=-1).to(x_g.dtype)
        if self.training and self.dropout > 0.0:
            attn_weights = F.dropout(attn_weights, p=self.dropout, training=True)

        context = torch.matmul(attn_weights, v_safe)
        context = context.transpose(1, 2).contiguous().view(bsz, t_cur, self.d_model)

        out = self.o_proj(context, ticket)
        if is_denied(out):
            return DENIED, kv_entry, token_prov

        # Single canonical provenance propagation in vectorized tensor ops
        kv_source_prov = k_prov_all | v_prov_all  # [B, S]
        attn_2d = attn_mask[:, 0, :, :]  # [B, T, S]
        out_prov = token_prov
        for d_idx in range(len(self.policy.registry)):
            bit = 1 << d_idx
            kv_has_bit = ((kv_source_prov & bit) != 0).unsqueeze(1)  # [B, 1, S]
            exposed = (attn_2d & kv_has_bit).any(dim=-1)  # [B, T]
            out_prov = torch.where(exposed, out_prov | bit, out_prov)
        if past_len == 0:
            non_bos_q = (torch.arange(t_cur, device=x_g.device) > 0).unsqueeze(0)
            out_prov = torch.where(non_bos_q, out_prov, torch.zeros_like(out_prov))

        new_entry: KVCacheEntry | None = None
        if not torch.compiler.is_compiling():
            new_entry = KVCacheEntry(
                k=k_all,
                v=v_all,
                k_prov=k_prov_all,
                v_prov=v_prov_all,
                quarantined=q_mask_all,
            )

        return out, new_entry, out_prov
