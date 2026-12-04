"""Canonical OpenModel v1.0 two-dimensional authority byte (g, C_i), HMAC ticket issuer, and op mask registry."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntFlag
import hashlib
import hmac
import secrets
import time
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
    "loss_calc": int(GovBit.B6_TENSOR | GovBit.B1_SESSION),  # 0x42
    "backward_grad": int(GovBit.B7_WEIGHT | GovBit.B6_TENSOR | GovBit.B1_SESSION),  # 0xC2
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

    @property
    def all_bits_mask(self) -> int:
        return (1 << len(self._domains)) - 1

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
    """Authorization ticket τ carrying (V_i, C_i, g, c, R(τ)) plus optional cryptographic binding."""

    valid: bool
    cond_byte: int
    gov_byte: int
    capabilities: int
    active_experts: int = 0
    principal_id: str = ""
    request_id: str = ""
    issued_at: float | None = None
    expires_at: float | None = None
    issuer_id: str = ""
    signature: str = ""

    def effective_cond_byte(
        self,
        *,
        now: float | None = None,
        expected_principal_id: str | None = None,
        expected_request_id: str | None = None,
    ) -> int:
        """Compute live runtime C_i after evaluating expiry (C6), principal (C2), and request (C3) bindings."""
        cond = int(self.cond_byte)
        if self.expires_at is not None or self.issued_at is not None:
            ts = time.time() if now is None else float(now)
            if self.expires_at is not None and ts > self.expires_at:
                cond &= ~int(CondBit.C6_TICKET_FRESH)
            if self.issued_at is not None and ts < (self.issued_at - 1e-6):
                cond &= ~int(CondBit.C6_TICKET_FRESH)
        if expected_principal_id is not None and self.principal_id != expected_principal_id:
            cond &= ~int(CondBit.C2_PRINCIPAL_VALID)
        if expected_request_id is not None and self.request_id != expected_request_id:
            cond &= ~int(CondBit.C3_REQUEST_BOUND)
        return cond

    def is_authorized(
        self,
        req_mask: int,
        req_domains_mask: int = 0,
        *,
        authority: TicketAuthority | None = None,
        expected_principal_id: str | None = None,
        expected_request_id: str | None = None,
        now: float | None = None,
    ) -> bool:
        """Evaluate G_i(τ) = V_i(τ) ∧ (C_i = 0x7F) ∧ ((g & m_i) = m_i) ∧ D_i(c) plus optional HMAC verification."""
        if not self.valid:
            return False
        if (
            self.effective_cond_byte(
                now=now,
                expected_principal_id=expected_principal_id,
                expected_request_id=expected_request_id,
            )
            != COND_OK
        ):
            return False
        if (self.gov_byte & req_mask) != req_mask:
            return False
        if (self.capabilities & req_domains_mask) != req_domains_mask:
            return False
        if authority is not None and not authority.verify(
            self,
            expected_principal_id=expected_principal_id,
            expected_request_id=expected_request_id,
            now=now,
        ):
            return False
        return True

    def downgrade(self, new_capabilities: int, new_active_experts: int | None = None) -> Ticket:
        """Return an attenuated ticket with narrowed capabilities and active experts.

        Note: Unauthenticated local attenuation clears `signature`/`issuer_id`; when an external
        `TicketAuthority` is enforced, use `authority.downgrade(ticket, ...)` to re-sign.
        """
        narrowed_caps = self.capabilities & int(new_capabilities)
        if new_active_experts is None:
            experts = self.active_experts & narrowed_caps
        else:
            experts = self.active_experts & int(new_active_experts) & narrowed_caps
        return Ticket(
            valid=self.valid,
            cond_byte=self.cond_byte,
            gov_byte=self.gov_byte,
            capabilities=narrowed_caps,
            active_experts=experts,
            principal_id=self.principal_id,
            request_id=self.request_id,
            issued_at=self.issued_at,
            expires_at=self.expires_at,
            issuer_id="",
            signature="",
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


class TicketAuthority:
    """Cryptographic HMAC-SHA256 authority that mints, binds, attenuates, revokes, and verifies Tickets."""

    def __init__(
        self,
        secret_key: bytes | str | None = None,
        *,
        issuer_id: str = "openmodel-authority",
        default_ttl_sec: float = 300.0,
        valid_principals: Iterable[str] | None = None,
    ) -> None:
        if secret_key is None:
            key_bytes = secrets.token_bytes(32)
        elif isinstance(secret_key, str):
            key_bytes = secret_key.encode("utf-8")
        else:
            key_bytes = bytes(secret_key)
        if len(key_bytes) < 16:
            raise ValueError("TicketAuthority secret_key must be at least 16 bytes")
        self._secret_key = key_bytes
        self.issuer_id = issuer_id
        self.default_ttl_sec = float(default_ttl_sec)
        self._valid_principals = frozenset(valid_principals) if valid_principals is not None else None
        self._revoked_signatures: set[str] = set()

    def _canonical_payload(
        self,
        *,
        valid: bool,
        cond_byte: int,
        gov_byte: int,
        capabilities: int,
        active_experts: int,
        principal_id: str,
        request_id: str,
        issued_at: float | None,
        expires_at: float | None,
    ) -> bytes:
        iat = "none" if issued_at is None else f"{issued_at:.6f}"
        exp = "none" if expires_at is None else f"{expires_at:.6f}"
        text = (
            f"v1|{self.issuer_id}|{int(bool(valid))}|{cond_byte:#x}|{gov_byte:#x}|"
            f"{capabilities:#x}|{active_experts:#x}|{principal_id}|{request_id}|{iat}|{exp}"
        )
        return text.encode("utf-8")

    def _sign_fields(
        self,
        *,
        valid: bool,
        cond_byte: int,
        gov_byte: int,
        capabilities: int,
        active_experts: int,
        principal_id: str,
        request_id: str,
        issued_at: float | None,
        expires_at: float | None,
    ) -> str:
        msg = self._canonical_payload(
            valid=valid,
            cond_byte=cond_byte,
            gov_byte=gov_byte,
            capabilities=capabilities,
            active_experts=active_experts,
            principal_id=principal_id,
            request_id=request_id,
            issued_at=issued_at,
            expires_at=expires_at,
        )
        return hmac.new(self._secret_key, msg, hashlib.sha256).hexdigest()

    def compute_cond_byte(
        self,
        *,
        principal_id: str,
        request_id: str,
        ttl_sec: float | None,
        policy_permits: bool = True,
        context_resolved: bool = True,
        oversight_ok: bool = True,
        evidence_committed: bool = True,
    ) -> int:
        """Derive C_i bits C0..C6 from actual principal/request/freshness state rather than self-assertion."""
        cond = 0
        if policy_permits:
            cond |= int(CondBit.C0_POLICY_PERMITS)
        if context_resolved:
            cond |= int(CondBit.C1_CONTEXT_RESOLVED)
        principal_ok = bool(principal_id) and (
            self._valid_principals is None or principal_id in self._valid_principals
        )
        if principal_ok:
            cond |= int(CondBit.C2_PRINCIPAL_VALID)
        if bool(request_id):
            cond |= int(CondBit.C3_REQUEST_BOUND)
        if oversight_ok:
            cond |= int(CondBit.C4_OVERSIGHT_OK)
        if evidence_committed:
            cond |= int(CondBit.C5_EVIDENCE_COMMITTED)
        effective_ttl = self.default_ttl_sec if ttl_sec is None else float(ttl_sec)
        if effective_ttl > 0.0:
            cond |= int(CondBit.C6_TICKET_FRESH)
        return cond

    def issue(
        self,
        *,
        gov_byte: int,
        capabilities: int,
        active_experts: int = 0,
        principal_id: str = "system",
        request_id: str = "default-request",
        ttl_sec: float | None = None,
        now: float | None = None,
        valid: bool = True,
        policy_permits: bool = True,
        context_resolved: bool = True,
        oversight_ok: bool = True,
        evidence_committed: bool = True,
    ) -> Ticket:
        ts = time.time() if now is None else float(now)
        effective_ttl = self.default_ttl_sec if ttl_sec is None else float(ttl_sec)
        expires_at = ts + effective_ttl
        cond_byte = self.compute_cond_byte(
            principal_id=principal_id,
            request_id=request_id,
            ttl_sec=effective_ttl,
            policy_permits=policy_permits,
            context_resolved=context_resolved,
            oversight_ok=oversight_ok,
            evidence_committed=evidence_committed,
        )
        sig = self._sign_fields(
            valid=valid,
            cond_byte=cond_byte,
            gov_byte=int(gov_byte),
            capabilities=int(capabilities),
            active_experts=int(active_experts),
            principal_id=principal_id,
            request_id=request_id,
            issued_at=ts,
            expires_at=expires_at,
        )
        return Ticket(
            valid=valid,
            cond_byte=cond_byte,
            gov_byte=int(gov_byte),
            capabilities=int(capabilities),
            active_experts=int(active_experts),
            principal_id=principal_id,
            request_id=request_id,
            issued_at=ts,
            expires_at=expires_at,
            issuer_id=self.issuer_id,
            signature=sig,
        )

    def verify(
        self,
        ticket: Ticket,
        *,
        expected_principal_id: str | None = None,
        expected_request_id: str | None = None,
        now: float | None = None,
    ) -> bool:
        """Verify HMAC authenticity, issuer match, non-revocation, TTL freshness, and bindings."""
        if not ticket.valid or not ticket.signature or ticket.issuer_id != self.issuer_id:
            return False
        if ticket.signature in self._revoked_signatures:
            return False
        if ticket.issued_at is None or ticket.expires_at is None:
            return False
        if self._valid_principals is not None and ticket.principal_id not in self._valid_principals:
            return False
        expected_sig = self._sign_fields(
            valid=ticket.valid,
            cond_byte=ticket.cond_byte,
            gov_byte=ticket.gov_byte,
            capabilities=ticket.capabilities,
            active_experts=ticket.active_experts,
            principal_id=ticket.principal_id,
            request_id=ticket.request_id,
            issued_at=ticket.issued_at,
            expires_at=ticket.expires_at,
        )
        if not hmac.compare_digest(ticket.signature, expected_sig):
            return False
        return (
            ticket.effective_cond_byte(
                now=now,
                expected_principal_id=expected_principal_id,
                expected_request_id=expected_request_id,
            )
            == COND_OK
        )

    def downgrade(
        self,
        ticket: Ticket,
        new_capabilities: int,
        new_active_experts: int | None = None,
        *,
        now: float | None = None,
    ) -> Ticket:
        """Verify parent ticket and mint a re-signed attenuated ticket with strictly narrower capabilities."""
        if not self.verify(ticket, now=now):
            raise PermissionError("Cannot downgrade an invalid, forged, revoked, or expired ticket")
        narrowed_caps = ticket.capabilities & int(new_capabilities)
        if new_active_experts is None:
            experts = ticket.active_experts & narrowed_caps
        else:
            experts = ticket.active_experts & int(new_active_experts) & narrowed_caps
        gov = ticket.gov_byte if experts != 0 else (ticket.gov_byte & ~int(GovBit.B3_EXPERT))
        sig = self._sign_fields(
            valid=ticket.valid,
            cond_byte=ticket.cond_byte,
            gov_byte=gov,
            capabilities=narrowed_caps,
            active_experts=experts,
            principal_id=ticket.principal_id,
            request_id=ticket.request_id,
            issued_at=ticket.issued_at,
            expires_at=ticket.expires_at,
        )
        return Ticket(
            valid=ticket.valid,
            cond_byte=ticket.cond_byte,
            gov_byte=gov,
            capabilities=narrowed_caps,
            active_experts=experts,
            principal_id=ticket.principal_id,
            request_id=ticket.request_id,
            issued_at=ticket.issued_at,
            expires_at=ticket.expires_at,
            issuer_id=self.issuer_id,
            signature=sig,
        )

    def revoke(self, ticket: Ticket) -> None:
        if ticket.signature:
            self._revoked_signatures.add(ticket.signature)

    def issue_public_inference(
        self,
        registry: DomainRegistry,
        *,
        principal_id: str = "inference-client",
        request_id: str = "public-req",
        ttl_sec: float | None = None,
        now: float | None = None,
    ) -> Ticket:
        return self.issue(
            gov_byte=INFERENCE_PUBLIC_MASK,
            capabilities=registry.bit("public"),
            active_experts=0,
            principal_id=principal_id,
            request_id=request_id,
            ttl_sec=ttl_sec,
            now=now,
        )

    def issue_domain_inference(
        self,
        registry: DomainRegistry,
        domains: Iterable[str],
        active_experts: Iterable[str] | None = None,
        *,
        principal_id: str = "inference-client",
        request_id: str = "domain-req",
        ttl_sec: float | None = None,
        now: float | None = None,
    ) -> Ticket:
        base = Ticket.for_domain_inference(registry, domains=domains, active_experts=active_experts)
        return self.issue(
            gov_byte=base.gov_byte,
            capabilities=base.capabilities,
            active_experts=base.active_experts,
            principal_id=principal_id,
            request_id=request_id,
            ttl_sec=ttl_sec,
            now=now,
        )

    def issue_training(
        self,
        registry: DomainRegistry,
        batch_domain: str,
        *,
        principal_id: str = "trainer-principal",
        request_id: str = "train-stage",
        ttl_sec: float | None = None,
        now: float | None = None,
    ) -> Ticket:
        base = Ticket.for_training(registry, batch_domain=batch_domain)
        return self.issue(
            gov_byte=base.gov_byte,
            capabilities=base.capabilities,
            active_experts=base.active_experts,
            principal_id=principal_id,
            request_id=request_id,
            ttl_sec=ttl_sec,
            now=now,
        )

    def issue_checkpoint_export(
        self,
        registry: DomainRegistry,
        *,
        principal_id: str = "release-officer",
        request_id: str = "checkpoint-export",
        ttl_sec: float | None = None,
        now: float | None = None,
    ) -> Ticket:
        base = Ticket.for_checkpoint_export(registry)
        return self.issue(
            gov_byte=base.gov_byte,
            capabilities=base.capabilities,
            active_experts=base.active_experts,
            principal_id=principal_id,
            request_id=request_id,
            ttl_sec=ttl_sec,
            now=now,
        )

