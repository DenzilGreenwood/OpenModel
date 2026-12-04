"""OM-R003: Multi-config torch.export FX dataflow dominance, op-mask registry, & runtime verification."""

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
    TensorTicket,
)
from openmodel.governance.sentinel import PolicyViolationError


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
    "aten.mul.Tensor",
    "aten.mul.Scalar",
    "aten.silu.default",
    "aten.rsqrt.default",
    "aten.softmax.int",
    "aten._safe_softmax.default",
    "aten.where.self",
}


@dataclass
class GraphAuditReport:
    """Result of OM-R003 static FX dataflow dominance, op-mask, and runtime parity audit.

    Note: `(valid, cond_byte, gov_byte, capabilities)` are traced as dynamic runtime tensor
    placeholders rather than trace-time constants; `active_experts` selects the active expert
    subgraph per configuration across `MultiConfigGraphAuditReport`.
    """

    passed: bool
    total_nodes: int
    audited_ops: int
    violations: list[str]
    authorized_config: dict[str, Any]
    op_mask_records: list[dict[str, Any]] = field(default_factory=list)
    dominance_verified: bool = False
    exported_runtime_verified: bool = False
    max_eager_export_logit_diff: float = 0.0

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
    """Wraps OpenModelSLM with dynamic tensor authority inputs for torch.export."""

    def __init__(self, model: nn.Module, ticket: Ticket) -> None:
        super().__init__()
        self.model = model
        self.default_ticket = ticket
        self.active_experts = int(ticket.active_experts)

    def make_inputs(
        self,
        input_ids: torch.Tensor,
        token_prov: torch.Tensor,
        ticket: Ticket | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        t = ticket or self.default_ticket
        dev = input_ids.device
        return (
            input_ids,
            token_prov,
            torch.tensor(1 if t.valid else 0, dtype=torch.long, device=dev),
            torch.tensor(int(t.cond_byte), dtype=torch.long, device=dev),
            torch.tensor(int(t.gov_byte), dtype=torch.long, device=dev),
            torch.tensor(int(t.capabilities), dtype=torch.long, device=dev),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        token_prov: torch.Tensor,
        valid: torch.Tensor,
        cond_byte: torch.Tensor,
        gov_byte: torch.Tensor,
        capabilities: torch.Tensor,
    ) -> torch.Tensor:
        t_ticket = TensorTicket(
            valid=valid,
            cond_byte=cond_byte,
            gov_byte=gov_byte,
            capabilities=capabilities,
            active_experts=self.active_experts,
        )
        out = self.model(input_ids=input_ids, ticket=t_ticket, token_prov=token_prov)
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


def _node_has_floating_output(node: Any) -> bool:
    val = node.meta.get("val")
    if isinstance(val, torch.Tensor):
        return val.is_floating_point()
    if isinstance(val, (tuple, list)):
        return any(isinstance(t, torch.Tensor) and t.is_floating_point() for t in val)
    return False


def _verify_exported_runtime_equivalence_and_denials(
    exported: Any,
    wrapper: ExportableGovernedWrapper,
    model: nn.Module,
    ticket: Ticket,
    dummy_ids: torch.Tensor,
    dummy_prov: torch.Tensor,
) -> tuple[bool, float, list[str]]:
    """Execute the exported FX program at runtime to verify eager parity and live gate denials."""
    errs: list[str] = []
    exported_mod = exported.module()

    with torch.no_grad():
        eager_out = model(input_ids=dummy_ids, ticket=ticket, token_prov=dummy_prov)
        if eager_out.denied or eager_out.logits is None:
            return False, float("inf"), ["Eager forward unexpectedly denied authorized ticket"]
        exp_logits = exported_mod(*wrapper.make_inputs(dummy_ids, dummy_prov, ticket))
        max_diff = float((exp_logits.float() - eager_out.logits.float()).abs().max().item())
        if max_diff > 1e-4:
            errs.append(f"Exported program logits diverged from eager model: max_diff={max_diff:.3e}")

        # 1. Runtime rejection on stripped gov_byte (proves ticket is NOT constant-folded)
        bad_gov = Ticket(
            valid=True,
            cond_byte=ticket.cond_byte,
            gov_byte=0,
            capabilities=ticket.capabilities,
            active_experts=ticket.active_experts,
        )
        try:
            _ = exported_mod(*wrapper.make_inputs(dummy_ids, dummy_prov, bad_gov))
            errs.append("Exported program failed to reject unauthorized gov_byte=0 at runtime")
        except PolicyViolationError:
            pass

        # 2. Runtime rejection on bad cond_byte != 0x7F
        bad_cond = Ticket(
            valid=True,
            cond_byte=0x7E,
            gov_byte=ticket.gov_byte,
            capabilities=ticket.capabilities,
            active_experts=ticket.active_experts,
        )
        try:
            _ = exported_mod(*wrapper.make_inputs(dummy_ids, dummy_prov, bad_cond))
            errs.append("Exported program failed to reject bad cond_byte=0x7E at runtime")
        except PolicyViolationError:
            pass

        # 3. Runtime rejection on invalid BOS provenance (pos 0 != 0)
        bad_bos_prov = dummy_prov.clone()
        bad_bos_prov[:, 0] = 1
        try:
            _ = exported_mod(*wrapper.make_inputs(dummy_ids, bad_bos_prov, ticket))
            errs.append("Exported program failed to reject non-zero BOS provenance at runtime")
        except PolicyViolationError:
            pass

        # 4. Runtime rejection on unlabeled non-BOS provenance (pos 1 == 0)
        if dummy_prov.shape[1] > 1:
            unlabeled_prov = dummy_prov.clone()
            unlabeled_prov[:, 1] = 0
            try:
                _ = exported_mod(*wrapper.make_inputs(dummy_ids, unlabeled_prov, ticket))
                errs.append("Exported program failed to reject unlabeled non-BOS provenance=0 at runtime")
            except PolicyViolationError:
                pass

        # 5. If expert branches are active, runtime rejection when domain capability bit is stripped
        if ticket.active_experts != 0:
            no_dom_cap = Ticket(
                valid=True,
                cond_byte=ticket.cond_byte,
                gov_byte=ticket.gov_byte,
                capabilities=1,  # public only, missing restricted expert bits
                active_experts=ticket.active_experts,
            )
            try:
                _ = exported_mod(*wrapper.make_inputs(dummy_ids, dummy_prov, no_dom_cap))
                errs.append("Exported program failed to reject stripped expert capability at runtime")
            except PolicyViolationError:
                pass

    return (len(errs) == 0), max_diff, errs


def audit_static_graph(
    model: nn.Module,
    ticket: Ticket,
    seq_len: int = 16,
    device: str | torch.device = "cpu",
) -> GraphAuditReport:
    """Export forward graph with torch.export and verify FX dataflow dominance, op masks, & runtime parity."""
    was_training = model.training
    model.eval()

    violations, governed_by_path = _check_module_hierarchy_and_masks(model)

    dummy_ids = torch.ones((1, seq_len), dtype=torch.long, device=device)
    prov_fill = 1  # public bit (valid under every inference/training ticket)
    if hasattr(model, "policy") and hasattr(model, "registry"):
        allowed = model.policy.allowed_source_mask(ticket.capabilities)
        if allowed != 0:
            prov_fill = allowed
    dummy_prov = torch.full(
        (1, seq_len), fill_value=prov_fill, dtype=torch.long, device=device
    )
    dummy_prov[:, 0] = 0  # <BOS> anchor

    wrapper = ExportableGovernedWrapper(model, ticket)
    export_inputs = wrapper.make_inputs(dummy_ids, dummy_prov, ticket)
    exported = torch.export.export(wrapper, export_inputs)

    governed_type_names = {cls.__name__ for cls in GOVERNED_MODULE_CLASSES} | {
        "_DomainExpertBranch",
        "GovernedDomainMoE",
    }

    placeholder_names: set[str] = set()
    bos_dominated: dict[Any, bool] = {}
    gate_ancestors: dict[Any, set[tuple[str, int, int]]] = {}
    gate_guard_count = 0
    bos_guard_count = 0

    total_nodes = 0
    audited_ops = 0
    dominance_ok = True
    op_mask_records: list[dict[str, Any]] = []

    for node in exported.graph_module.graph.nodes:
        total_nodes += 1
        if node.op == "placeholder":
            placeholder_names.add(node.name)
            bos_dominated[node] = False
            gate_ancestors[node] = set()
            continue

        in_nodes = list(node.all_input_nodes)
        has_bos = any(bos_dominated.get(inp, False) for inp in in_nodes)
        anc_gates: set[tuple[str, int, int]] = set()
        for inp in in_nodes:
            anc_gates |= gate_ancestors.get(inp, set())

        target_str = str(node.target) if node.op == "call_function" else ""

        if "openmodel.bos_prov_guard" in target_str:
            bos_guard_count += 1
            has_bos = True

        if "openmodel.gate_guard" in target_str:
            gate_guard_count += 1
            # Verify ticket tensor args (valid, cond_byte, gov_byte, capabilities) trace to placeholders
            ticket_arg_nodes = [a for a in node.args[1:5] if hasattr(a, "op")]
            if len(ticket_arg_nodes) != 4 or any(a.op != "placeholder" for a in ticket_arg_nodes):
                dominance_ok = False
                violations.append(
                    f"gate_guard node '{node.name}' does not take dynamic placeholder ticket inputs"
                )
            g_req_mask = int(node.args[5])
            g_dom_mask = int(node.args[6])
            g_op_name = str(node.args[7])
            anc_gates.add((g_op_name, g_req_mask, g_dom_mask))

        bos_dominated[node] = has_bos
        gate_ancestors[node] = anc_gates

        if node.op != "call_function" or target_str not in AUDITED_ATEN_TARGETS:
            continue

        # Audit all neural floating-point compute/routing/masking ops and token embeddings
        if target_str != "aten.embedding.default" and not _node_has_floating_output(node):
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

        audited_ops += 1
        in_moe_router = matched_mod is None and any("GovernedDomainMoE" in st for st in stack_types)

        if matched_mod is None and not in_moe_router:
            dominance_ok = False
            violations.append(
                f"Ungoverned op '{target_str}' at node '{node.name}' with stack={list(reversed(stack_types))}"
            )
            continue

        if not any(any(g in st for g in governed_type_names) for st in stack_types):
            dominance_ok = False
            violations.append(
                f"Op '{target_str}' at node '{node.name}' outside governed module hierarchy"
            )
            continue

        if in_moe_router:
            # MoE router BOS-masking `where` and multi-expert `add` must be dominated by expert_ffn gate_guard
            expected_op = "expert_ffn"
            reg_mask = OP_MASK_REGISTRY["expert_ffn"]
            mask_matches = any(
                op_n == "expert_ffn" and r_m == reg_mask for (op_n, r_m, _) in anc_gates
            )
            mod_req_mask = reg_mask
            mod_type_name = "GovernedDomainMoE"
            matched_path = matched_path or "domain_moe"
        else:
            assert matched_mod is not None
            expected_op = matched_mod.op_name
            reg_mask = OP_MASK_REGISTRY.get(expected_op)
            mod_req_mask = matched_mod.req_mask
            mod_type_name = type(matched_mod).__name__
            mask_matches = (
                reg_mask is not None
                and mod_req_mask == reg_mask
                and any(op_n == expected_op and r_m == reg_mask for (op_n, r_m, _) in anc_gates)
            )

        node_dom_ok = has_bos and len(anc_gates) > 0 and mask_matches
        if not has_bos:
            dominance_ok = False
            violations.append(
                f"Op '{target_str}' at '{matched_path}' is not dominated by bos_prov_guard"
            )
        if not mask_matches:
            dominance_ok = False
            violations.append(
                f"Op '{target_str}' at '{matched_path}' mask {hex(mod_req_mask)} / ancestors={anc_gates} "
                f"does not match registry {hex(reg_mask) if reg_mask is not None else 'MISSING'}"
            )

        op_mask_records.append(
            {
                "node_name": node.name,
                "aten_target": target_str,
                "module_path": matched_path,
                "module_type": mod_type_name,
                "op_name": expected_op,
                "req_mask_hex": hex(mod_req_mask),
                "registry_mask_hex": hex(reg_mask) if reg_mask is not None else None,
                "mask_matches": mask_matches,
                "bos_dominated": has_bos,
                "gate_dominated": node_dom_ok,
            }
        )

    if bos_guard_count == 0 or gate_guard_count == 0:
        dominance_ok = False
        violations.append(
            f"Missing guard ops in exported graph: bos_guard={bos_guard_count}, gate_guard={gate_guard_count}"
        )

    runtime_ok = False
    max_logit_diff = 0.0
    if len(violations) == 0 and audited_ops > 0:
        runtime_ok, max_logit_diff, rt_errs = _verify_exported_runtime_equivalence_and_denials(
            exported=exported,
            wrapper=wrapper,
            model=model,
            ticket=ticket,
            dummy_ids=dummy_ids,
            dummy_prov=dummy_prov,
        )
        violations.extend(rt_errs)

    if was_training:
        model.train()

    passed = (
        len(violations) == 0
        and audited_ops > 0
        and dominance_ok
        and runtime_ok
    )
    return GraphAuditReport(
        passed=passed,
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
        dominance_verified=dominance_ok,
        exported_runtime_verified=runtime_ok,
        max_eager_export_logit_diff=max_logit_diff,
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
