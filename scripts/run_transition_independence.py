"""Run Phase 1.2 & 1.3 Learning Transition Independence + Generation Downgrade on CUDA."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openmodel.config import MODEL_PRESETS
from openmodel.governance.authority import DomainRegistry
from openmodel.governance.lifecycle import verify_complete_lifecycle_g1_g7
from openmodel.governance.policy import default_openmodel_policy
from openmodel.model.slm import OpenModelSLM
from openmodel.training.counterfactual import (
    run_full_learning_transition_independence,
    run_generation_downgrade_counterfactual,
)


def main() -> None:
    out_dir = ROOT / "artifacts/v2_validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    res_tiny = run_full_learning_transition_independence(
        config=MODEL_PRESETS["tiny"],
        device=dev,
        medical_steps=5,
        followup_public_steps=3,
        seed=123,
    )
    res_35m = run_full_learning_transition_independence(
        config=MODEL_PRESETS["slm-35m"],
        device=dev,
        medical_steps=5,
        followup_public_steps=3,
        seed=123,
    )

    cfg35 = MODEL_PRESETS["slm-35m"]
    reg35 = DomainRegistry(cfg35.domains)
    policy35 = default_openmodel_policy(reg35)
    m35 = OpenModelSLM(cfg35, policy35).to(dev)
    gen_dg_35m = run_generation_downgrade_counterfactual(m35, policy35, device=dev, seed=77)
    g1_g7_tiny = verify_complete_lifecycle_g1_g7(MODEL_PRESETS["tiny"], device=dev, seed=42)

    payload = {
        "device": dev,
        "transition_independence_tiny": res_tiny,
        "transition_independence_slm_35m": res_35m,
        "generation_downgrade_counterfactual_slm_35m": gen_dg_35m,
        "lifecycle_g1_to_g7_tiny": g1_g7_tiny,
    }
    out_path = out_dir / "transition_independence.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"transition_tiny={res_tiny['passed']} | transition_35m={res_35m['passed']}")
    print(f"gen_downgrade_35m={gen_dg_35m['passed']} | g1_g7_tiny={g1_g7_tiny['all_passed']}")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
