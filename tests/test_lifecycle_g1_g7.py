"""Tests for complete G1..G7 learning lifecycle boundaries & transition independence."""

from openmodel.config import MODEL_PRESETS
from openmodel.governance.lifecycle import verify_complete_lifecycle_g1_g7
from openmodel.training.counterfactual import run_full_learning_transition_independence


def test_complete_g1_to_g7_lifecycle_boundaries():
    res = verify_complete_lifecycle_g1_g7(MODEL_PRESETS["tiny"], device="cpu", seed=42)
    assert res["all_passed"], f"G1-G7 lifecycle failed: {res}"


def test_full_learning_transition_independence_and_followup_public():
    res = run_full_learning_transition_independence(
        config=MODEL_PRESETS["tiny"],
        device="cpu",
        medical_steps=3,
        followup_public_steps=2,
        seed=123,
    )
    assert res["passed"], f"Transition independence failed: {res}"
    assert res["after_medical_stage"]["public_state"]["max_param_diff"] == 0.0
    assert res["after_medical_stage"]["public_state"]["max_exp_avg_diff"] == 0.0
    assert res["after_followup_public_stage"]["public_state"]["max_param_diff"] == 0.0
    assert res["ungoverned_negative_control"]["public_state"]["max_param_diff"] > 0.0
