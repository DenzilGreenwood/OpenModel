"""Run Phase 1.1 Differential Dependency & Rademacher Jacobian Analysis across micro..500M."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import traceback

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openmodel.config import MODEL_PRESETS
from openmodel.governance.jacobian import run_differential_dependency_analysis


def main() -> None:
    out_dir = ROOT / "artifacts/v2_validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    specs = [
        ("tiny", 16, False, True, True),
        ("slm-35m", 16, False, False, False),
        ("slm-100m", 16, False, False, False),
        ("slm-250m", 8, True, False, False),
        ("slm-500m", 8, True, False, False),
    ]

    results: dict[str, object] = {"device": dev, "presets": {}}
    csv_rows: list[dict[str, object]] = []

    for preset_name, num_probes, use_bf16, run_nc, run_exact in specs:
        print(f"\n=== Differential Dependency Analysis: {preset_name} (K={num_probes}, bf16={use_bf16}) ===")
        try:
            rep = run_differential_dependency_analysis(
                config=MODEL_PRESETS[preset_name],
                device=dev,
                num_probes=num_probes,
                seed=42,
                run_negative_controls=run_nc,
                run_exact_validation=run_exact,
                use_bfloat16=use_bf16,
            )
            rep["status"] = "completed"
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            rep = {
                "status": "cuda_oom",
                "error": str(exc),
                "preset": preset_name,
                "num_probes": num_probes,
                "precision": "bfloat16" if use_bf16 else "float32",
            }
            print(f"[OOM] {preset_name}: {exc}")
        except Exception as exc:
            rep = {
                "status": "error",
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
            print(f"[ERR] {preset_name}: {exc}")

        results["presets"][preset_name] = rep
        if rep.get("status") == "completed":
            g = rep["governed"]
            b = rep["baseline"]
            csv_rows.append(
                {
                    "preset": preset_name,
                    "precision": rep["precision"],
                    "num_probes": rep["num_probes"],
                    "passed": rep["passed"],
                    "gov_out_to_med_class": g["output_to_prohibited_weights"]["medical"]["classification"],
                    "gov_out_to_med_frob": g["output_to_prohibited_weights"]["medical"]["est_frob"],
                    "gov_auth_pub_to_pub_frob": g["authorized_public_logits_to_public_weights"]["est_frob"],
                    "gov_auth_med_to_med_frob": g["authorized_medical_logits_to_medical_weights"]["est_frob"],
                    "gov_bos_to_med_class": g["bos_kv_to_medical_weights"]["classification"],
                    "gov_bos_to_med_frob": g["bos_kv_to_medical_weights"]["est_frob"],
                    "gov_bos_to_pub_frob": g["bos_kv_to_public_weights"]["est_frob"],
                    "gov_q_med_in_frob": g["downgraded_query_to_quarantined_medical_input"]["est_frob"],
                    "gov_q_pub_in_frob": g["downgraded_query_to_public_input"]["est_frob"],
                    "gov_pub_step_delta": g["public_weight_transition_after_medical_step"]["frobenius_norm"],
                    "base_bos_to_med_frob": b["bos_kv_to_medical_weights"]["est_frob"],
                    "base_q_med_in_frob": b["unquarantined_query_to_medical_input"]["est_frob"],
                    "base_pub_step_delta": b["public_weight_transition_after_medical_step"]["frobenius_norm"],
                }
            )
            print(
                f"  passed={rep['passed']} | bos->med gov={g['bos_kv_to_medical_weights']['est_frob']:.4f} "
                f"(bos->pub={g['bos_kv_to_public_weights']['est_frob']:.2f}) "
                f"vs base={b['bos_kv_to_medical_weights']['est_frob']:.2f} | "
                f"q->med gov={g['downgraded_query_to_quarantined_medical_input']['est_frob']:.4f} "
                f"vs base={b['unquarantined_query_to_medical_input']['est_frob']:.2f}"
            )

    out_json = out_dir / "differential_dependency_analysis.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    if csv_rows:
        out_csv = out_dir / "differential_dependency_analysis.csv"
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)
    print(f"\nSaved {out_json}")


if __name__ == "__main__":
    main()
