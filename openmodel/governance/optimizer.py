"""OM-R005: Fail-closed parameter/buffer partitioning Z_δ and Ω-governed AdamW freeze."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from typing import Any

import torch
import torch.nn as nn

from openmodel.governance.authority import DomainRegistry, OP_MASK_REGISTRY, Ticket
from openmodel.governance.policy import GovernancePolicy
from openmodel.governance.primitives import GovernedModule


@dataclass
class GroupPartition:
    """Disjoint state partition Z_δ = (Θ_δ, buffers_δ)."""

    domain: str
    params: list[nn.Parameter] = field(default_factory=list)
    buffers: list[torch.Tensor] = field(default_factory=list)


def partition_model_state(model: nn.Module, registry: DomainRegistry) -> dict[str, GroupPartition]:
    """Fail-closed disjoint partitioning of all unique parameters and buffers into Z_δ.

    Every parameter and buffer must live inside an explicitly annotated GovernedModule;
    unassigned or ambiguously assigned tensors raise ValueError rather than falling back.
    """
    partitions: dict[str, GroupPartition] = {
        dom: GroupPartition(domain=dom) for dom in registry.domains
    }

    param_owner: dict[int, str] = {}
    buf_owner: dict[int, str] = {}

    def _walk(mod: nn.Module, inherited_group: str | None) -> None:
        if isinstance(mod, GovernedModule):
            grp: str | None = mod.domain_group
            if grp not in partitions:
                raise ValueError(f"Unknown domain_group {grp!r} on module {type(mod).__name__}")
        else:
            grp = inherited_group

        for name, p in mod.named_parameters(recurse=False):
            if grp is None:
                raise ValueError(
                    f"Fail-closed partition error: parameter '{name}' on {type(mod).__name__} "
                    "has no enclosing GovernedModule domain_group"
                )
            pid = id(p)
            if pid in param_owner and param_owner[pid] != grp:
                raise ValueError(
                    f"Parameter '{name}' (id={pid}) claimed by multiple groups: "
                    f"{param_owner[pid]} and {grp}"
                )
            param_owner[pid] = grp

        for name, b in mod.named_buffers(recurse=False):
            if grp is None:
                raise ValueError(
                    f"Fail-closed partition error: buffer '{name}' on {type(mod).__name__} "
                    "has no enclosing GovernedModule domain_group"
                )
            bid = id(b)
            if bid in buf_owner and buf_owner[bid] != grp:
                raise ValueError(
                    f"Buffer '{name}' (id={bid}) claimed by multiple groups: "
                    f"{buf_owner[bid]} and {grp}"
                )
            buf_owner[bid] = grp

        for child in mod.children():
            _walk(child, grp)

    _walk(model, None)

    seen_param_ids: set[int] = set()
    for p in model.parameters():
        pid = id(p)
        if pid in seen_param_ids:
            continue
        if pid not in param_owner:
            raise ValueError(f"Fail-closed partition error: parameter id={pid} is unassigned")
        seen_param_ids.add(pid)
        partitions[param_owner[pid]].params.append(p)

    seen_buf_ids: set[int] = set()
    for b in model.buffers():
        bid = id(b)
        if bid in seen_buf_ids:
            continue
        if bid not in buf_owner:
            raise ValueError(f"Fail-closed partition error: buffer id={bid} is unassigned")
        seen_buf_ids.add(bid)
        partitions[buf_owner[bid]].buffers.append(b)

    total_partitioned = sum(len(part.params) for part in partitions.values())
    if total_partitioned != len(seen_param_ids):
        raise ValueError(
            f"Partition coverage mismatch: {total_partitioned} != {len(seen_param_ids)}"
        )

    return partitions


def _tensor_bytes(t: torch.Tensor) -> bytes:
    cpu_t = t.detach().to("cpu").contiguous().reshape(-1)
    return cpu_t.view(torch.uint8).numpy().tobytes()


class GovernedAdamW:
    """Ω-governed disjoint AdamW + LR scheduler maintaining Z_δ^{(t+1)} = Z_δ^{(t)} when frozen."""

    def __init__(
        self,
        model: nn.Module,
        policy: GovernancePolicy,
        lr_by_domain: dict[str, float] | None = None,
        weight_decay: float = 0.01,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        total_steps_by_domain: dict[str, int] | None = None,
    ) -> None:
        self.model = model
        self.policy = policy
        self.registry = policy.registry
        self.partitions = partition_model_state(model, self.registry)

        lr_map = lr_by_domain or {}
        steps_map = total_steps_by_domain or {}

        self.optimizers: dict[str, torch.optim.AdamW] = {}
        self.schedulers: dict[str, torch.optim.lr_scheduler.CosineAnnealingLR] = {}

        for dom, part in self.partitions.items():
            lr = lr_map.get(dom, 3e-4 if dom == "public" else 2e-4)
            if part.params:
                opt = torch.optim.AdamW(
                    part.params,
                    lr=lr,
                    betas=betas,
                    eps=eps,
                    weight_decay=weight_decay,
                )
                t_max = max(1, int(steps_map.get(dom, 1000)))
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                    opt, T_max=t_max, eta_min=lr * 0.1
                )
                self.optimizers[dom] = opt
                self.schedulers[dom] = sched

    def zero_grad(self) -> None:
        for opt in self.optimizers.values():
            opt.zero_grad(set_to_none=True)

    def group_state_digest(self, domain: str) -> str:
        """Compute deterministic SHA-256 over Z_δ = (Θ_δ, m_δ, v_δ, s_δ, sched_δ, B_δ)."""
        part = self.partitions[domain]
        h = hashlib.sha256()
        h.update(domain.encode("utf-8"))

        for p in part.params:
            h.update(_tensor_bytes(p))

        for b in part.buffers:
            h.update(_tensor_bytes(b))

        opt = self.optimizers.get(domain)
        if opt is not None:
            for p in part.params:
                st = opt.state.get(p)
                if not st:
                    h.update(b"<empty_state>")
                else:
                    for k in sorted(st.keys()):
                        val = st[k]
                        h.update(k.encode("utf-8"))
                        if isinstance(val, torch.Tensor):
                            h.update(_tensor_bytes(val))
                        else:
                            h.update(repr(val).encode("utf-8"))

        sched = self.schedulers.get(domain)
        if sched is not None:
            h.update(f"last_epoch={sched.last_epoch}".encode("utf-8"))
            h.update(f"_step_count={getattr(sched, '_step_count', 0)}".encode("utf-8"))
            h.update(repr(sched._last_lr).encode("utf-8"))

        return h.hexdigest()

    def all_group_digests(self) -> dict[str, str]:
        return {dom: self.group_state_digest(dom) for dom in self.registry.domains}

    def step(
        self,
        batch_domain: str,
        ticket: Ticket,
        grad_clip: float = 1.0,
        verify_freeze: bool = False,
    ) -> dict[str, bool]:
        """Update only groups δ where G_5(τ) ∧ Ω[batch_domain, δ] == 1; freeze all others."""
        req_mask = OP_MASK_REGISTRY["optimizer_learn"]  # 0xC2 (B7 | B6 | B1)
        gate_g5_ok = ticket.is_authorized(req_mask, self.registry.bit(batch_domain))

        update_flags: dict[str, bool] = {}
        frozen_digests_before: dict[str, str] = {}

        for dom in self.registry.domains:
            allowed = gate_g5_ok and self.policy.omega_allows(batch_domain, dom)
            update_flags[dom] = allowed
            if verify_freeze and not allowed:
                frozen_digests_before[dom] = self.group_state_digest(dom)

        for dom in self.registry.domains:
            part = self.partitions[dom]
            opt = self.optimizers.get(dom)
            sched = self.schedulers.get(dom)
            if update_flags[dom] and opt is not None:
                if grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(part.params, max_norm=grad_clip)
                opt.step()
                if sched is not None:
                    sched.step()
                opt.zero_grad(set_to_none=True)
            else:
                for p in part.params:
                    p.grad = None

        if verify_freeze:
            for dom, before_hash in frozen_digests_before.items():
                after_hash = self.group_state_digest(dom)
                if after_hash != before_hash:
                    raise RuntimeError(
                        f"OM-R005 VIOLATION: frozen group '{dom}' mutated during '{batch_domain}' step! "
                        f"before={before_hash[:12]} after={after_hash[:12]}"
                    )

        return update_flags

    def state_dict(self) -> dict[str, Any]:
        return {
            "optimizers": {dom: opt.state_dict() for dom, opt in self.optimizers.items()},
            "schedulers": {dom: sch.state_dict() for dom, sch in self.schedulers.items()},
        }

    def domain_state_dict(self, domain: str) -> dict[str, Any]:
        return {
            "optimizer": self.optimizers[domain].state_dict() if domain in self.optimizers else None,
            "scheduler": self.schedulers[domain].state_dict() if domain in self.schedulers else None,
        }

    def load_domain_state_dict(self, domain: str, state: dict[str, Any]) -> None:
        if domain in self.optimizers and state.get("optimizer") is not None:
            self.optimizers[domain].load_state_dict(state["optimizer"])
        if domain in self.schedulers and state.get("scheduler") is not None:
            self.schedulers[domain].load_state_dict(state["scheduler"])

    def load_state_dict(self, state: dict[str, Any]) -> None:
        for dom, opt_sd in state.get("optimizers", {}).items():
            if dom in self.optimizers:
                self.optimizers[dom].load_state_dict(opt_sd)
        for dom, sch_sd in state.get("schedulers", {}).items():
            if dom in self.schedulers:
                self.schedulers[dom].load_state_dict(sch_sd)
