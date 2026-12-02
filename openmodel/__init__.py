"""OpenModel v1.0 — Governance-Conditioned Small Language Model."""

from openmodel.config import MODEL_PRESETS, ModelConfig, TrainingConfig
from openmodel.governance.authority import (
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
from openmodel.governance.policy import GovernancePolicy, default_openmodel_policy
from openmodel.governance.sentinel import DENIED, PolicyViolationError, is_denied
from openmodel.model.baseline import UngovernedBaselineSLM
from openmodel.model.slm import GovernedOutput, OpenModelSLM

__version__ = "1.0.0"

__all__ = [
    "COND_OK",
    "CondBit",
    "DENIED",
    "DomainRegistry",
    "FULL_MASK",
    "GovBit",
    "GovernancePolicy",
    "GovernedOutput",
    "INFERENCE_EXPERT_MASK",
    "INFERENCE_PUBLIC_MASK",
    "MODEL_PRESETS",
    "ModelConfig",
    "OP_MASK_REGISTRY",
    "OpenModelSLM",
    "PolicyViolationError",
    "TRAIN_MASK",
    "Ticket",
    "TrainingConfig",
    "UngovernedBaselineSLM",
    "default_openmodel_policy",
    "is_denied",
]
