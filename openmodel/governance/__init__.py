"""OpenModel governance core primitives, authority, policy, optimizer, and verification."""

from openmodel.governance.attention import GovernedCausalAttention, GovernedKVCache, KVCacheEntry
from openmodel.governance.authority import (
    BOS_PROVENANCE,
    COND_OK,
    CondBit,
    DomainRegistry,
    FULL_MASK,
    GovBit,
    INFERENCE_EXPERT_MASK,
    INFERENCE_PUBLIC_MASK,
    OP_MASK_REGISTRY,
    TRAIN_MASK,
    Ticket,
)
from openmodel.governance.optimizer import GovernedAdamW, GroupPartition, partition_model_state
from openmodel.governance.policy import GovernancePolicy, default_openmodel_policy, warshall_closure
from openmodel.governance.primitives import (
    GovernedDomainMoE,
    GovernedEmbedding,
    GovernedLMHead,
    GovernedLinear,
    GovernedModule,
    GovernedRMSNorm,
    GovernedResidualAdd,
    GovernedSwiGLU,
)
from openmodel.governance.sentinel import DENIED, PolicyViolationError, is_denied
from openmodel.governance.verification import (
    ExportableGovernedWrapper,
    GraphAuditReport,
    MultiConfigGraphAuditReport,
    audit_all_ticket_configurations,
    audit_static_graph,
)

__all__ = [
    "BOS_PROVENANCE",
    "COND_OK",
    "CondBit",
    "DENIED",
    "DomainRegistry",
    "ExportableGovernedWrapper",
    "FULL_MASK",
    "GovBit",
    "GovernancePolicy",
    "GovernedAdamW",
    "GovernedCausalAttention",
    "GovernedDomainMoE",
    "GovernedEmbedding",
    "GovernedKVCache",
    "GovernedLMHead",
    "GovernedLinear",
    "GovernedModule",
    "GovernedRMSNorm",
    "GovernedResidualAdd",
    "GovernedSwiGLU",
    "GraphAuditReport",
    "GroupPartition",
    "INFERENCE_EXPERT_MASK",
    "INFERENCE_PUBLIC_MASK",
    "KVCacheEntry",
    "MultiConfigGraphAuditReport",
    "OP_MASK_REGISTRY",
    "PolicyViolationError",
    "TRAIN_MASK",
    "Ticket",
    "audit_all_ticket_configurations",
    "audit_static_graph",
    "default_openmodel_policy",
    "is_denied",
    "partition_model_state",
    "warshall_closure",
]
