"""Tests for differential Rademacher Jacobian analysis and structural disconnection on OpenModelSLM."""

from openmodel.config import MODEL_PRESETS
from openmodel.governance.jacobian import (
    compute_prohibited_jacobians,
    run_differential_dependency_analysis,
)


def test_prohibited_jacobian_blocks_are_exact_zero():
    res = compute_prohibited_jacobians(MODEL_PRESETS["tiny"], device="cpu", seed=42)
    assert res["passed"], f"Jacobian check failed: {res}"

    g = res["governed"]
    for dom, vals in g["output_to_prohibited_weights"].items():
        assert vals["frobenius_norm"] == 0.0, f"{dom} leaked to public output"
        assert vals["classification"] == "structural_graph_disconnection"
        assert vals["max_abs"] == 0.0

    assert g["bos_kv_to_medical_weights"]["frobenius_norm"] == 0.0
    assert g["bos_kv_to_medical_weights"]["classification"] in {
        "structural_graph_disconnection",
        "numerical_zero_derivative",
    }
    assert g["bos_kv_to_public_weights"]["frobenius_norm"] > 0.0
    assert g["downgraded_query_to_quarantined_medical_input"]["frobenius_norm"] == 0.0
    assert g["downgraded_query_to_public_input"]["frobenius_norm"] > 0.0
    assert g["public_weight_update_after_medical_step"]["frobenius_norm"] == 0.0

    b = res["baseline"]
    assert b["bos_kv_to_medical_weights"]["frobenius_norm"] > 0.0
    assert b["unquarantined_query_to_medical_input"]["frobenius_norm"] > 0.0
    assert b["public_weight_update_after_medical_step"]["frobenius_norm"] > 0.0


def test_rademacher_exact_validation_and_negative_controls():
    rep = run_differential_dependency_analysis(
        MODEL_PRESETS["tiny"],
        device="cpu",
        num_probes=8,
        seed=42,
        run_negative_controls=True,
        run_exact_validation=True,
    )
    assert rep["passed"], f"Differential analysis failed: {rep}"
    assert rep["exact_validation"] is not None
    assert rep["exact_validation"]["exact_sq_frob"] > 0.0
    assert rep["exact_validation"]["estimates"]["K=64"]["rel_error_frob"] < 0.25
    assert rep["negative_controls"] is not None
    assert rep["negative_controls"]["all_negative_controls_caught"] is True
