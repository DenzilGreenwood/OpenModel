"""OM-R001 & OM-R003: Non-eager governed neural primitives, custom export guards, and BOS-safe experts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from openmodel.governance.authority import (
    BOS_PROVENANCE,
    COND_OK,
    DomainRegistry,
    OP_MASK_REGISTRY,
    Ticket,
    TicketAuthority,
)
from openmodel.governance.sentinel import DENIED, PolicyViolationError, is_denied

LOSS_CALC_MASK: int = OP_MASK_REGISTRY["loss_calc"]        # 0x42
BACKWARD_GRAD_MASK: int = OP_MASK_REGISTRY["backward_grad"]  # 0xC2


@dataclass(frozen=True)
class TensorTicket:
    """Dynamic tensor-backed ticket for torch.export graph dominance & runtime enforcement."""

    valid: torch.Tensor
    cond_byte: torch.Tensor
    gov_byte: torch.Tensor
    capabilities: torch.Tensor
    active_experts: int = 0


@torch.library.custom_op("openmodel::gate_guard", mutates_args=())
def gate_guard(
    x: torch.Tensor,
    valid: torch.Tensor,
    cond_byte: torch.Tensor,
    gov_byte: torch.Tensor,
    capabilities: torch.Tensor,
    req_mask: int,
    req_domains_mask: int,
    op_name: str,
) -> torch.Tensor:
    """Runtime-enforced gate node preserved in torch.export FX graphs to dominate governed ops."""
    ok = (
        (valid != 0)
        & (cond_byte == COND_OK)
        & ((gov_byte & req_mask) == req_mask)
        & ((capabilities & req_domains_mask) == req_domains_mask)
    )
    if not bool(ok.all().item()):
        raise PolicyViolationError(
            f"Exported gate_guard denied op={op_name!r} "
            f"(req_mask={req_mask:#x}, req_domains_mask={req_domains_mask:#x})"
        )
    return x.clone()


@gate_guard.register_fake
def _gate_guard_fake(
    x: torch.Tensor,
    valid: torch.Tensor,
    cond_byte: torch.Tensor,
    gov_byte: torch.Tensor,
    capabilities: torch.Tensor,
    req_mask: int,
    req_domains_mask: int,
    op_name: str,
) -> torch.Tensor:
    return torch.empty_like(x)


@torch.library.custom_op("openmodel::bos_prov_guard", mutates_args=())
def bos_prov_guard(
    input_ids: torch.Tensor,
    token_prov: torch.Tensor,
    past_len: int,
    valid_bits_mask: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Runtime-enforced BOS anchor and full-sequence provenance validator preserved in torch.export."""
    if token_prov.dim() != 2 or token_prov.shape != input_ids.shape:
        raise PolicyViolationError(
            f"Invalid token_prov shape {tuple(token_prov.shape)} != input_ids {tuple(input_ids.shape)}"
        )
    seq_len = input_ids.shape[1]
    if past_len == 0:
        bos_ok = True if seq_len == 0 else bool((token_prov[:, 0] == BOS_PROVENANCE).all().item())
        rest_ok = (
            True
            if seq_len <= 1
            else bool(
                ((token_prov[:, 1:] != 0) & ((token_prov[:, 1:] & ~valid_bits_mask) == 0)).all().item()
            )
        )
        ok = bos_ok and rest_ok
    else:
        ok = bool(((token_prov != 0) & ((token_prov & ~valid_bits_mask) == 0)).all().item())
    if not ok:
        raise PolicyViolationError(
            "Invalid provenance tensor: pos 0 (at past_len=0) must be 0 (<BOS>) and all non-BOS "
            "positions must carry non-zero registered domain bits"
        )
    return input_ids.clone(), token_prov.clone()


@bos_prov_guard.register_fake
def _bos_prov_guard_fake(
    input_ids: torch.Tensor,
    token_prov: torch.Tensor,
    past_len: int,
    valid_bits_mask: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(input_ids), torch.empty_like(token_prov)


def governed_cross_entropy(
    logits_or_output: Any,
    targets: torch.Tensor,
    ticket: Ticket,
    vocab_size: int | None = None,
    *,
    req_domains_mask: int = 0,
    authority: TicketAuthority | None = None,
) -> Any:
    """Gate G_3: Execute loss computation only when inputs are non-DENIED and ticket permits 0x42."""
    if is_denied(logits_or_output) or not ticket.is_authorized(
        LOSS_CALC_MASK, req_domains_mask, authority=authority
    ):
        return DENIED
    if hasattr(logits_or_output, "denied") and hasattr(logits_or_output, "logits"):
        if logits_or_output.denied or logits_or_output.logits is None:
            return DENIED
        logits = logits_or_output.logits
    else:
        logits = logits_or_output

    v_dim = vocab_size if vocab_size is not None else int(logits.shape[-1])
    return F.cross_entropy(logits.float().reshape(-1, v_dim), targets.reshape(-1))


def governed_backward(
    loss: Any,
    ticket: Ticket,
    *,
    req_domains_mask: int = 0,
    authority: TicketAuthority | None = None,
) -> bool | Any:
    """Gate G_4: Execute backward pass only when loss is non-DENIED and ticket permits 0xC2."""
    if is_denied(loss) or not ticket.is_authorized(
        BACKWARD_GRAD_MASK, req_domains_mask, authority=authority
    ):
        return DENIED
    loss.backward()
    return True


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
        self._authority: TicketAuthority | None = None

    def set_authority(self, authority: TicketAuthority | None) -> None:
        self._authority = authority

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

    def _guard_tensor_or_authorize(
        self, x: Any, ticket: Ticket | TensorTicket
    ) -> tuple[bool, Any]:
        """Enforce non-eager Ticket gate in eager mode, or insert dominating `gate_guard` op for TensorTicket."""
        if is_denied(x):
            return False, self._record_denial()
        if isinstance(ticket, TensorTicket):
            guarded = torch.ops.openmodel.gate_guard(
                x,
                ticket.valid,
                ticket.cond_byte,
                ticket.gov_byte,
                ticket.capabilities,
                int(self.req_mask),
                int(self.req_domains_mask),
                self.op_name or type(self).__name__,
            )
            return True, guarded
        if not ticket.is_authorized(
            self.req_mask, self.req_domains_mask, authority=self._authority
        ):
            return False, self._record_denial()
        self._record_dispatch()
        return True, x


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

    def forward(self, x: Any, ticket: Ticket | TensorTicket) -> Any:
        ok, x_g = self._guard_tensor_or_authorize(x, ticket)
        if not ok:
            return x_g
        return self.proj(x_g)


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

    def forward(self, input_ids: Any, ticket: Ticket | TensorTicket) -> Any:
        ok, ids_g = self._guard_tensor_or_authorize(input_ids, ticket)
        if not ok:
            return ids_g
        return self.emb(ids_g)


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

    def forward(self, x: Any, ticket: Ticket | TensorTicket) -> Any:
        ok, x_g = self._guard_tensor_or_authorize(x, ticket)
        if not ok:
            return x_g
        x_f32 = x_g.float()
        normed = x_f32 * torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.to(x_g.dtype) * self.weight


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

    def forward(self, a: Any, b: Any, ticket: Ticket | TensorTicket) -> Any:
        if is_denied(b):
            return self._record_denial()
        ok, a_g = self._guard_tensor_or_authorize(a, ticket)
        if not ok:
            return a_g
        if isinstance(ticket, TensorTicket):
            b_g = torch.ops.openmodel.gate_guard(
                b,
                ticket.valid,
                ticket.cond_byte,
                ticket.gov_byte,
                ticket.capabilities,
                int(self.req_mask),
                int(self.req_domains_mask),
                self.op_name or type(self).__name__,
            )
            return a_g + b_g
        return a_g + b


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

    def forward(self, x: Any, ticket: Ticket | TensorTicket) -> Any:
        ok, x_g = self._guard_tensor_or_authorize(x, ticket)
        if not ok:
            return x_g
        gate = self.w_gate(x_g, ticket)
        if is_denied(gate):
            return DENIED
        up = self.w_up(x_g, ticket)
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

    def forward(self, x: Any, ticket: Ticket | TensorTicket) -> Any:
        ok, x_g = self._guard_tensor_or_authorize(x, ticket)
        if not ok:
            return x_g
        return F.linear(x_g, self._weight_ref[0].emb.weight)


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

    def forward(self, x: Any, ticket: Ticket | TensorTicket) -> Any:
        ok, x_g = self._guard_tensor_or_authorize(x, ticket)
        if not ok:
            return x_g
        out = self.ffn(x_g, ticket)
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
        ticket: Ticket | TensorTicket,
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
            if not isinstance(ticket, TensorTicket):
                # Denied expert branch: d ∈ R(τ) with G_{E_d}(τ) = 0 -> yield ⊥_policy immediately
                if not ticket.is_authorized(
                    expert.req_mask, expert.req_domains_mask, authority=expert._authority
                ):
                    expert._record_denial()
                    return DENIED, current_prov

            expert_out = expert(x, ticket)
            if is_denied(expert_out):
                return DENIED, current_prov

            # Skip expert contribution at <BOS> (pos 0) so <BOS> K/V never depends on Θ_{R_d}
            expert_out = torch.where(mask_3d, expert_out, torch.zeros_like(expert_out))
            delta = expert_out if delta is None else (delta + expert_out)
            out_prov = torch.where(non_bos_mask, out_prov | dom_bit, out_prov)

        return delta, out_prov
