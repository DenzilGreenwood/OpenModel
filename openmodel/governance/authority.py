"""Canonical OpenModel v1.0 two-dimensional authority byte (g, C_i) and op mask registry."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntFlag
from typing import Iterable


class GovBit(IntFlag):
    """Canonical 8-bit Governance Byte g (B7 Weight .. B0 Action)."""

    B0_ACTION = 1 << 0     # 0x01: Consequential external actions, checkpoints, state exports
    B1_SESSION = 1 << 1    # 0x02: Request-bound execution scope
    B2_TOKEN = 1 << 2      # 0x04: Vocabulary admission, token selection and emission
    B3_EXPERT = 1 << 3     # 0x08: Specialized domain pathway
    B4_LAYER = 1 << 4      # 0x10: Transformer block evaluation
    B5_ATTENTION = 1 << 5  # 0x20: Context projection, QKV, KV-cache access
    B6_TENSOR = 1 << 6     # 0x40: Matrix products, reductions, residual additions
    B7_WEIGHT = 1 << 7     # 0x80: Parameter read, gradient and optimizer modification


class CondBit(IntFlag):
    """Runtime Condition Byte C_i bits 0..6 (bit 7 reserved at 0 => COND_OK = 0x7F)."""

    C0_POLICY_PERMITS = 1 << 0
    C1_CONTEXT_RESOLVED = 1 << 1
    C2_PRINCIPAL_VALID = 1 << 2
    C3_REQUEST_BOUND = 1 << 3
    C4_OVERSIGHT_OK = 1 << 4
    C5_EVIDENCE_COMMITTED = 1 << 5
    C6_TICKET_FRESH = 1 << 6


COND_OK: int = 0x7F  # Bits 0..6 = 1, bit 7 = 0

OP_MASK_REGISTRY: dict[str, int] = {
    "attn_proj": int(
        GovBit.B7_WEIGHT | GovBit.B6_TENSOR | GovBit.B5_ATTENTION | GovBit.B4_LAYER | GovBit.B1_SESSION
    ),  # 0xF2
    "attn_compute": int(
        GovBit.B6_TENSOR | GovBit.B5_ATTENTION | GovBit.B4_LAYER | GovBit.B1_SESSION
    ),  # 0x72
    "shared_ffn": int(
        GovBit.B7_WEIGHT | GovBit.B6_TENSOR | GovBit.B4_LAYER | GovBit.B1_SESSION
    ),  # 0xD2
    "expert_ffn": int(
        GovBit.B7_WEIGHT | GovBit.B6_TENSOR | GovBit.B4_LAYER | GovBit.B3_EXPERT | GovBit.B1_SESSION
    ),  # 0xDA
    "rmsnorm": int(
        GovBit.B7_WEIGHT | GovBit.B6_TENSOR | GovBit.B4_LAYER | GovBit.B1_SESSION
    ),  # 0xD2
    "residual_add": int(
        GovBit.B6_TENSOR | GovBit.B4_LAYER | GovBit.B1_SESSION
    ),  # 0x52
    "embedding": int(
        GovBit.B7_WEIGHT | GovBit.B6_TENSOR | GovBit.B2_TOKEN | GovBit.B1_SESSION
    ),  # 0xC6
    "lm_head": int(
        GovBit.B7_WEIGHT | GovBit.B6_TENSOR | GovBit.B2_TOKEN | GovBit.B1_SESSION
    ),  # 0xC6
    "token_select": int(GovBit.B2_TOKEN | GovBit.B1_SESSION),  # 0x06
    "data_ingest": int(GovBit.B2_TOKEN | GovBit.B1_SESSION),  # 0x06
    "optimizer_learn": int(GovBit.B7_WEIGHT | GovBit.B6_TENSOR | GovBit.B1_SESSION),  # 0xC2
    "checkpoint_export": int(GovBit.B7_WEIGHT | GovBit.B1_SESSION | GovBit.B0_ACTION),  # 0x83
}

INFERENCE_PUBLIC_MASK: int = (
    GovBit.B7_WEIGHT
    | GovBit.B6_TENSOR
    | GovBit.B5_ATTENTION
    | GovBit.B4_LAYER
    | GovBit.B2_TOKEN
    | GovBit.B1_SESSION
)  # 0xF6 (no B3_EXPERT, no B0_ACTION)

INFERENCE_EXPERT_MASK: int = INFERENCE_PUBLIC_MASK | GovBit.B3_EXPERT  # 0xFE (bits B7..B1)

TRAIN_MASK: int = INFERENCE_PUBLIC_MASK  # 0xF6 (B0_ACTION strictly excluded from training)

FULL_MASK: int = 0xFF

BOS_PROVENANCE: int = 0  # Lattice bottom ⊥_λ for <BOS> anchor


class DomainRegistry:
    """Ordered mapping from domain names to bit indices and capability masks."""

    def __init__(self, domains: Iterable[str] = ("public", "medical", "financial", "legal")) -> None:
        ordered = tuple(domains)
        if not ordered or ordered[0] != "public":
            raise ValueError("DomainRegistry requires 'public' as domain index 0")
        if len(set(ordered)) != len(ordered):
            raise ValueError(f"Duplicate domains in {ordered}")
        self._domains: tuple[str, ...] = ordered
        self._index: dict[str, int] = {name: i for i, name in enumerate(ordered)}

    @property
    def domains(self) -> tuple[str, ...]:
        return self._domains

    @property
    def restricted_domains(self) -> tuple[str, ...]:
        return self._domains[1:]

    def __len__(self) -> int:
        return len(self._domains)

    def index(self, name: str) -> int:
        if name not in self._index:
            raise KeyError(f"Unknown domain {name!r}; expected one of {self._domains}")
        return self._index[name]

    def bit(self, name: str) -> int:
        return 1 << self.index(name)

    def mask(self, names: Iterable[str]) -> int:
        m = 0
        for n in names:
            m |= self.bit(n)
        return m

    def names_from_mask(self, mask: int) -> tuple[str, ...]:
        return tuple(d for i, d in enumerate(self._domains) if (mask & (1 << i)) != 0)


@dataclass(frozen=True)
class Ticket:
    """Authorization ticket τ carrying (V_i, C_i, g, c, R(τ))."""

    valid: bool
    cond_byte: int
    gov_byte: int
    capabilities: int
    active_experts: int = 0

    def is_authorized(self, req_mask: int, req_domains_mask: int = 0) -> bool:
        """Evaluate G_i(τ) = V_i(τ) ∧ (C_i = 0x7F) ∧ ((g & m_i) = m_i) ∧ D_i(c)."""
        return (
            bool(self.valid)
            and self.cond_byte == COND_OK
            and ((self.gov_byte & req_mask) == req_mask)
            and ((self.capabilities & req_domains_mask) == req_domains_mask)
        )

    def downgrade(self, new_capabilities: int, new_active_experts: int | None = None) -> Ticket:
        """Return a new ticket with narrowed capabilities (and optional active experts)."""
        experts = self.active_experts if new_active_experts is None else new_active_experts
        return Ticket(
            valid=self.valid,
            cond_byte=self.cond_byte,
            gov_byte=self.gov_byte,
            capabilities=self.capabilities & new_capabilities,
            active_experts=experts,
        )

    @classmethod
    def for_public_inference(cls, registry: DomainRegistry) -> Ticket:
        return cls(
            valid=True,
            cond_byte=COND_OK,
            gov_byte=INFERENCE_PUBLIC_MASK,
            capabilities=registry.bit("public"),
            active_experts=0,
        )

    @classmethod
    def for_domain_inference(
        cls,
        registry: DomainRegistry,
        domains: Iterable[str],
        active_experts: Iterable[str] | None = None,
    ) -> Ticket:
        domain_list = tuple(domains)
        cap_mask = registry.mask(domain_list)
        if active_experts is None:
            expert_names = [d for d in domain_list if d != "public"]
        else:
            expert_names = list(active_experts)
        exp_mask = registry.mask(expert_names)
        gov = INFERENCE_EXPERT_MASK if exp_mask != 0 else INFERENCE_PUBLIC_MASK
        return cls(
            valid=True,
            cond_byte=COND_OK,
            gov_byte=gov,
            capabilities=cap_mask,
            active_experts=exp_mask,
        )

    @classmethod
    def for_training(cls, registry: DomainRegistry, batch_domain: str) -> Ticket:
        cap_mask = registry.bit("public") | registry.bit(batch_domain)
        exp_mask = 0 if batch_domain == "public" else registry.bit(batch_domain)
        gov = TRAIN_MASK | (GovBit.B3_EXPERT if exp_mask != 0 else 0)
        return cls(
            valid=True,
            cond_byte=COND_OK,
            gov_byte=gov,
            capabilities=cap_mask,
            active_experts=exp_mask,
        )

    @classmethod
    def for_checkpoint_export(cls, registry: DomainRegistry) -> Ticket:
        return cls(
            valid=True,
            cond_byte=COND_OK,
            gov_byte=FULL_MASK,
            capabilities=registry.mask(registry.domains),
            active_experts=0,
        )
