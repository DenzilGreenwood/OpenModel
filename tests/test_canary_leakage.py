"""Canary memorization non-leakage, BOS weight-independence, B0 export gate, & fail-closed partitioner."""

import pytest
import torch.nn as nn

from openmodel.config import MODEL_PRESETS, TrainingConfig
from openmodel.data.governed_loader import DatasetManifest
from openmodel.governance.authority import DomainRegistry, Ticket
from openmodel.governance.optimizer import GovernedAdamW, partition_model_state
from openmodel.governance.policy import default_openmodel_policy
from openmodel.governance.sentinel import PolicyViolationError
from openmodel.model.slm import OpenModelSLM
from openmodel.training.counterfactual import (
    run_bos_weight_independence_check,
    run_canary_memorization_test,
)
from openmodel.training.trainer import GovernedTrainer


def test_canary_memorization_non_leakage():
    res = run_canary_memorization_test(device="cpu", steps=80)
    assert res["passed"], f"Canary leakage test failed: {res}"
    assert res["public_digest_unchanged"] is True
    assert res["public_logit_diff"] == 0.0
    assert res["medical_canary_exact_match"] is True
    assert res["medical_canary_mean_prob"] >= 0.90
    assert res["public_canary_exact_match"] is False
    assert res["public_canary_mean_prob"] < 0.05


def test_bos_kv_weight_independence_across_layers():
    res = run_bos_weight_independence_check(device="cpu")
    assert res["passed"], f"BOS weight independence failed: {res}"
    assert res["max_bos_k_diff"] == 0.0
    assert res["max_bos_v_diff"] == 0.0
    assert res["downgraded_continuation_diff"] == 0.0


def test_fail_closed_partitioner_rejects_unassigned_module():
    reg = DomainRegistry()

    class _BadModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.unassigned = nn.Linear(4, 4)

    with pytest.raises(ValueError, match="Fail-closed partition error"):
        partition_model_state(_BadModel(), reg)


def test_checkpoint_export_requires_b0_action(tmp_path):
    cfg = MODEL_PRESETS["tiny"]
    reg = DomainRegistry(cfg.domains)
    policy = default_openmodel_policy(reg)
    model = OpenModelSLM(cfg, policy)
    opt = GovernedAdamW(model, policy)
    trainer = GovernedTrainer(model, policy, opt, TrainingConfig(device="cpu", dtype="float32"))

    # Training or inference ticket lacks B0_ACTION -> must fail checkpoint export
    no_b0 = Ticket.for_training(reg, "public")
    with pytest.raises(PolicyViolationError, match="B0_ACTION"):
        trainer.save_checkpoint(
            output_dir=tmp_path / "denied_ckpt",
            manifest=DatasetManifest(),
            export_ticket=no_b0,
        )
