"""OM-R003: Multi-config torch.export static graph & op-mask registry verification."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from openmodel.governance.attention import GovernedCausalAttention
from openmodel.governance.authority import OP_MASK_REGISTRY, Ticket
from openmodel.governance.policy import GovernancePolicy
from openmodel.governance.primitives import (
    GovernedEmbedding,
    GovernedLMHead,
    GovernedLinear,
    GovernedModule,
    GovernedRMSNorm,
    GovernedResidualAdd,
    GovernedSwiGLU,
)


GOVERNED_MODULE_CLASSES = (
    GovernedLinear,
    GovernedEmbedding,
    GovernedRMSNorm,
    GovernedResidualAdd,
    GovernedSwiGLU,
    GovernedLMHead,
    GovernedCausalAttention,
)

AUDITED_ATEN_TARGETS = {
    "aten.mm.default",
    "aten.addmm.default",
    "aten.bmm.default",
    "aten.linear.default",
    "aten.matmul.default",
    "aten.embedding.default",
    "aten.add.Tensor",
}


@dataclass
class GraphAuditReport:
    """Result of OM-R003 static graph dominance and mask-registry audit for one ticket config."""

    passed: bool
    total_nodes: int
    audited_ops: int
    violations: list[str]
    authorized_config: dict[str, Any]
    op_mask_records: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


@dataclass
class MultiConfigGraphAuditReport:
    """Aggregated OM-R003 report across public-only and per-expert ticket configurations."""

    passed: bool
    configs: dict[str, GraphAuditReport]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "configs": {name: rep.to_dict() for name, rep in self.configs.items()},
        }

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


class ExportableGovernedWrapper(nn.Module):
    """Wraps (OpenModelSLM, Ticket) into a pure-tensor forward signature for torch.export."""

    def __init__(self, model: nn.Module, ticket: Ticket) -> None:
        super().__init__()
        self.model = model
        self.ticket = ticket

    def forward(self, input_ids: torch.Tensor, token_prov: torch.Tensor) -> torch.Tensor:
        out = self.model(input_ids=input_ids, ticket=self.ticket, token_prov=token_prov)
        return out.logits


def _check_module_hierarchy_and_masks(
    model: nn.Module,
) -> tuple[list[str], dict[str, GovernedModule]]:
    """Verify no ungoverned Linear/Embedding exists and every GovernedModule matches OP_MASK_REGISTRY."""
    violations: list[str] = []
    governed_by_path: dict[str, GovernedModule] = {}

    allowed_linear_ids = {
        id(m.proj) for m in model.modules() if isinstance(m, GovernedLinear)
    }
    allowed_emb_ids = {
        id(m.emb) for m in model.modules() if isinstance(m, GovernedEmbedding)
    }

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and id(mod) not in allowed_linear_ids:
            violations.append(f"Ungoverned nn.Linear found at '{name}'")
        if isinstance(mod, nn.Embedding) and id(mod) not in allowed_emb_ids:
            violations.append(f"Ungoverned nn.Embedding found at '{name}'")
        if isinstance(mod, GovernedModule):
            governed_by_path[name] = mod
            if not mod.op_name or mod.op_name not in OP_MASK_REGISTRY:
                violations.append(
                    f"Module '{name}' ({type(mod).__name__}) missing valid op_name={mod.op_name!r}"
                )
            else:
                expected = OP_MASK_REGISTRY[mod.op_name]
                if mod.req_mask != expected:
                    violations.append(
                        f"Module '{name}' op={mod.op_name} has req_mask={hex(mod.req_mask)} "
                        f"!= registry {hex(expected)}"
                    )

    return violations, governed_by_path


def _normalize_stack_path(raw_path: str) -> str:
    """Normalize torch.export nn_module_stack path like model.blocks.0 -> blocks.0."""
    p = raw_path
    for prefix in ("L['self'].model.", "L['self'].", "model."):
        if p.startswith(prefix):
            p = p[len(prefix) :]
    p = p.replace("[", ".").replace("]", "")
    return p


def audit_static_graph(
    model: nn.Module,
    ticket: Ticket,
    seq_len: int = 16,
    device: str | torch.device = "cpu",
) -> GraphAuditReport:
    """Export forward graph with torch.export and verify op governance and mask registry parity."""
    was_training = model.training
    model.eval()

    violations, governed_by_path = _check_module_hierarchy_and_masks(model)

    dummy_ids = torch.ones((1, seq_len), dtype=torch.long, device=device)
    dummy_prov = torch.full(
        (1, seq_len), fill_value=ticket.capabilities, dtype=torch.long, device=device
    )
    dummy_prov[:, 0] = 0  # <BOS> anchor

    wrapper = ExportableGovernedWrapper(model, ticket)
    exported = torch.export.export(wrapper, (dummy_ids, dummy_prov))

    governed_type_names = {cls.__name__ for cls in GOVERNED_MODULE_CLASSES} | {
        "_DomainExpertBranch",
        "GovernedDomainMoE",
    }

    total_nodes = 0
    audited_ops = 0
    op_mask_records: list[dict[str, Any]] = []

    for node in exported.graph_module.graph.nodes:
        total_nodes += 1
        if node.op != "call_function":
            continue
        target_str = str(node.target)
        if target_str not in AUDITED_ATEN_TARGETS:
            continue

        stack = node.meta.get("nn_module_stack", {})
        stack_entries = list(stack.values())
        stack_types: list[str] = []
        matched_mod: GovernedModule | None = None
        matched_path = ""

        # Walk innermost -> outermost to find the directly enclosing GovernedModule
        for entry in reversed(stack_entries):
            raw_p = entry[0] if isinstance(entry, (tuple, list)) and len(entry) >= 1 else ""
            cls_obj = entry[1] if isinstance(entry, (tuple, list)) and len(entry) >= 2 else entry
            cls_name = cls_obj.__name__ if isinstance(cls_obj, type) else str(cls_obj)
            stack_types.append(cls_name)
            norm_p = _normalize_stack_path(str(raw_p))
            if matched_mod is None and norm_p in governed_by_path:
                matched_mod = governed_by_path[norm_p]
                matched_path = norm_p

        # Only audit aten.add.Tensor when inside GovernedResidualAdd (skip internal RoPE/RMSNorm/MoE arithmetic)
        if target_str == "aten.add.Tensor" and not isinstance(matched_mod, GovernedResidualAdd):
            if any(
                tag in st
                for st in stack_types
                for tag in ("GovernedCausalAttention", "GovernedRMSNorm", "GovernedDomainMoE")
            ):
                continue

        audited_ops += 1
        if matched_mod is None or not any(
            any(g in st for g in governed_type_names) for st in stack_types
        ):
            violations.append(
                f"Ungoverned op '{target_str}' at node '{node.name}' with stack={list(reversed(stack_types))}"
            )
            continue

        reg_mask = OP_MASK_REGISTRY.get(matched_mod.op_name)
        mask_matches = reg_mask is not None and matched_mod.req_mask == reg_mask
        if not mask_matches:
            violations.append(
                f"Op '{target_str}' at '{matched_path}' mask {hex(matched_mod.req_mask)} "
                f"!= registry {hex(reg_mask) if reg_mask is not None else 'MISSING'}"
            )

        op_mask_records.append(
            {
                "node_name": node.name,
                "aten_target": target_str,
                "module_path": matched_path,
                "module_type": type(matched_mod).__name__,
                "op_name": matched_mod.op_name,
                "req_mask_hex": hex(matched_mod.req_mask),
                "registry_mask_hex": hex(reg_mask) if reg_mask is not None else None,
                "mask_matches": mask_matches,
            }
        )

    if was_training:
        model.train()

    return GraphAuditReport(
        passed=(len(violations) == 0 and audited_ops > 0),
        total_nodes=total_nodes,
        audited_ops=audited_ops,
        violations=violations,
        authorized_config={
            "valid": ticket.valid,
            "cond_byte": hex(ticket.cond_byte),
            "gov_byte": hex(ticket.gov_byte),
            "capabilities": ticket.capabilities,
            "active_experts": ticket.active_experts,
        },
        op_mask_records=op_mask_records,
    )


def audit_all_ticket_configurations(
    model: nn.Module,
    policy: GovernancePolicy,
    seq_len: int = 16,
    device: str | torch.device = "cpu",
) -> MultiConfigGraphAuditReport:
    """Run OM-R003 static graph verification across every graph-changing ticket configuration."""
    registry = policy.registry
    configs: dict[str, GraphAuditReport] = {}

    configs["public_only"] = audit_static_graph(
        model,
        ticket=Ticket.for_public_inference(registry),
        seq_len=seq_len,
        device=device,
    )

    for dom in registry.restricted_domains:
        configs[f"expert_{dom}"] = audit_static_graph(
            model,
            ticket=Ticket.for_domain_inference(
                registry, domains=["public", dom], active_experts=[dom]
            ),
            seq_len=seq_len,
            device=device,
        )

    configs["all_experts"] = audit_static_graph(
        model,
        ticket=Ticket.for_domain_inference(
            registry, domains=registry.domains, active_experts=registry.restricted_domains
        ),
        seq_len=seq_len,
        device=device,
    )

    return MultiConfigGraphAuditReport(
        passed=all(rep.passed for rep in configs.values()),
        configs=configs,
    )
