"""OM-R001 & OM-R003: Non-eager governed neural primitives and BOS-safe domain experts."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from openmodel.governance.authority import DomainRegistry, OP_MASK_REGISTRY, Ticket
from openmodel.governance.sentinel import DENIED, is_denied


class GovernedModule(nn.Module):
    """Base module providing op-mask validation, domain-group ownership, and dispatch counters."""

    def __init__(
        self,
        req_mask: int,
        req_domains_mask: int = 0,
        domain_group: str = "public",
        op_name: str = "",
    ) -> None:
        super().__init__()
        if op_name:
            if op_name not in OP_MASK_REGISTRY:
                raise ValueError(f"Unknown op_name {op_name!r}; expected one of {list(OP_MASK_REGISTRY)}")
            if int(req_mask) != OP_MASK_REGISTRY[op_name]:
                raise ValueError(
                    f"req_mask {hex(int(req_mask))} for op {op_name!r} does not match registry "
                    f"{hex(OP_MASK_REGISTRY[op_name])}"
                )
        self.req_mask = int(req_mask)
        self.req_domains_mask = int(req_domains_mask)
        self.domain_group = domain_group
        self.op_name = op_name
        self.dispatch_count: int = 0
        self.denial_count: int = 0

    def reset_counters(self) -> None:
        self.dispatch_count = 0
        self.denial_count = 0

    def _record_denial(self) -> Any:
        if not torch.compiler.is_compiling():
            self.denial_count += 1
        return DENIED

    def _record_dispatch(self) -> None:
        if not torch.compiler.is_compiling():
            self.dispatch_count += 1


class GovernedLinear(GovernedModule):
    """Non-eager gated linear projection; returns DENIED without calling proj if unauthorized."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        req_mask: int,
        req_domains_mask: int = 0,
        bias: bool = False,
        domain_group: str = "public",
        op_name: str = "shared_ffn",
    ) -> None:
        super().__init__(
            req_mask=req_mask,
            req_domains_mask=req_domains_mask,
            domain_group=domain_group,
            op_name=op_name,
        )
        self.proj = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x: Any, ticket: Ticket) -> Any:
        if is_denied(x) or not ticket.is_authorized(self.req_mask, self.req_domains_mask):
            return self._record_denial()
        self._record_dispatch()
        return self.proj(x)


class GovernedEmbedding(GovernedModule):
    """Non-eager gated token embedding table (req_mask=0xC6)."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        req_mask: int = OP_MASK_REGISTRY["embedding"],
        req_domains_mask: int = 0,
        domain_group: str = "public",
    ) -> None:
        super().__init__(
            req_mask=req_mask,
            req_domains_mask=req_domains_mask,
            domain_group=domain_group,
            op_name="embedding",
        )
        self.emb = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, input_ids: Any, ticket: Ticket) -> Any:
        if is_denied(input_ids) or not ticket.is_authorized(self.req_mask, self.req_domains_mask):
            return self._record_denial()
        self._record_dispatch()
        return self.emb(input_ids)


class GovernedRMSNorm(GovernedModule):
    """Non-eager gated Root Mean Square Layer Normalization (req_mask=0xD2)."""

    def __init__(
        self,
        dim: int,
        req_mask: int = OP_MASK_REGISTRY["rmsnorm"],
        req_domains_mask: int = 0,
        eps: float = 1e-6,
        domain_group: str = "public",
    ) -> None:
        super().__init__(
            req_mask=req_mask,
            req_domains_mask=req_domains_mask,
            domain_group=domain_group,
            op_name="rmsnorm",
        )
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Any, ticket: Ticket) -> Any:
        if is_denied(x) or not ticket.is_authorized(self.req_mask, self.req_domains_mask):
            return self._record_denial()
        self._record_dispatch()
        x_f32 = x.float()
        normed = x_f32 * torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.to(x.dtype) * self.weight


class GovernedResidualAdd(GovernedModule):
    """Non-eager gated residual tensor addition (req_mask=0x52)."""

    def __init__(
        self,
        req_mask: int = OP_MASK_REGISTRY["residual_add"],
        domain_group: str = "public",
    ) -> None:
        super().__init__(
            req_mask=req_mask,
            req_domains_mask=0,
            domain_group=domain_group,
            op_name="residual_add",
        )

    def forward(self, a: Any, b: Any, ticket: Ticket) -> Any:
        if is_denied(a) or is_denied(b) or not ticket.is_authorized(self.req_mask, self.req_domains_mask):
            return self._record_denial()
        self._record_dispatch()
        return a + b


class GovernedSwiGLU(GovernedModule):
    """Non-eager gated SwiGLU feed-forward network."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        req_mask: int = OP_MASK_REGISTRY["shared_ffn"],
        req_domains_mask: int = 0,
        domain_group: str = "public",
        op_name: str = "shared_ffn",
    ) -> None:
        super().__init__(
            req_mask=req_mask,
            req_domains_mask=req_domains_mask,
            domain_group=domain_group,
            op_name=op_name,
        )
        self.w_gate = GovernedLinear(
            d_model,
            d_ff,
            req_mask=req_mask,
            req_domains_mask=req_domains_mask,
            bias=False,
            domain_group=domain_group,
            op_name=op_name,
        )
        self.w_up = GovernedLinear(
            d_model,
            d_ff,
            req_mask=req_mask,
            req_domains_mask=req_domains_mask,
            bias=False,
            domain_group=domain_group,
            op_name=op_name,
        )
        self.w_down = GovernedLinear(
            d_ff,
            d_model,
            req_mask=req_mask,
            req_domains_mask=req_domains_mask,
            bias=False,
            domain_group=domain_group,
            op_name=op_name,
        )

    def forward(self, x: Any, ticket: Ticket) -> Any:
        if is_denied(x) or not ticket.is_authorized(self.req_mask, self.req_domains_mask):
            return self._record_denial()
        self._record_dispatch()
        gate = self.w_gate(x, ticket)
        if is_denied(gate):
            return DENIED
        up = self.w_up(x, ticket)
        if is_denied(up):
            return DENIED
        hidden = F.silu(gate) * up
        return self.w_down(hidden, ticket)


class GovernedLMHead(GovernedModule):
    """Non-eager gated LM output projection tied to GovernedEmbedding (req_mask=0xC6, no B0_ACTION)."""

    def __init__(
        self,
        embedding: GovernedEmbedding,
        req_mask: int = OP_MASK_REGISTRY["lm_head"],
        domain_group: str = "public",
    ) -> None:
        super().__init__(
            req_mask=req_mask,
            req_domains_mask=0,
            domain_group=domain_group,
            op_name="lm_head",
        )
        self._weight_ref = [embedding]  # non-module reference avoids duplicate parameter registration

    @property
    def weight(self) -> torch.Tensor:
        return self._weight_ref[0].emb.weight

    def forward(self, x: Any, ticket: Ticket) -> Any:
        if is_denied(x) or not ticket.is_authorized(self.req_mask, self.req_domains_mask):
            return self._record_denial()
        self._record_dispatch()
        return F.linear(x, self._weight_ref[0].emb.weight)


class _DomainExpertBranch(GovernedModule):
    """Isolated domain expert SwiGLU + learnable residual gate inside compartment Θ_{R_d}."""

    def __init__(self, d_model: int, expert_d_ff: int, domain: str, domain_bit: int) -> None:
        req_mask = OP_MASK_REGISTRY["expert_ffn"]  # 0xDA
        super().__init__(
            req_mask=req_mask,
            req_domains_mask=domain_bit,
            domain_group=domain,
            op_name="expert_ffn",
        )
        self.ffn = GovernedSwiGLU(
            d_model=d_model,
            d_ff=expert_d_ff,
            req_mask=req_mask,
            req_domains_mask=domain_bit,
            domain_group=domain,
            op_name="expert_ffn",
        )
        self.res_scale = nn.Parameter(torch.full((1,), 0.1))

    def forward(self, x: Any, ticket: Ticket) -> Any:
        if is_denied(x) or not ticket.is_authorized(self.req_mask, self.req_domains_mask):
            return self._record_denial()
        self._record_dispatch()
        out = self.ffn(x, ticket)
        if is_denied(out):
            return DENIED
        return out * self.res_scale.to(out.dtype)


class GovernedDomainMoE(nn.Module):
    """Compartmentalized parallel domain expert router with BOS exclusion (OM-R001 & OM-R004)."""

    def __init__(self, d_model: int, expert_d_ff: int, registry: DomainRegistry) -> None:
        super().__init__()
        self.registry = registry
        self.experts = nn.ModuleDict(
            {
                dom: _DomainExpertBranch(
                    d_model=d_model,
                    expert_d_ff=expert_d_ff,
                    domain=dom,
                    domain_bit=registry.bit(dom),
                )
                for dom in registry.restricted_domains
            }
        )

    def forward(
        self,
        x: Any,
        ticket: Ticket,
        current_prov: torch.Tensor,
        non_bos_mask: torch.Tensor,
    ) -> tuple[Any, torch.Tensor]:
        if is_denied(x):
            return DENIED, current_prov

        delta: torch.Tensor | None = None
        out_prov = current_prov
        mask_3d = non_bos_mask.unsqueeze(-1)

        for dom in self.registry.restricted_domains:
            dom_bit = self.registry.bit(dom)
            branch_requested = (ticket.active_experts & dom_bit) != 0

            # Absent expert branch: d ∉ R(τ) -> skip cleanly
            if not branch_requested:
                continue

            expert: _DomainExpertBranch = self.experts[dom]  # type: ignore[assignment]
            # Denied expert branch: d ∈ R(τ) with G_{E_d}(τ) = 0 -> yield ⊥_policy immediately
            if not ticket.is_authorized(expert.req_mask, expert.req_domains_mask):
                expert._record_denial()
                return DENIED, current_prov

            expert_out = expert(x, ticket)
            if is_denied(expert_out):
                return DENIED, current_prov

            # Skip expert contribution at <BOS> (λ = 0) so <BOS> K/V never depends on Θ_{R_d}
            expert_out = torch.where(mask_3d, expert_out, torch.zeros_like(expert_out))
            delta = expert_out if delta is None else (delta + expert_out)
            out_prov = torch.where(non_bos_mask, out_prov | dom_bit, out_prov)

        return delta, out_prov
