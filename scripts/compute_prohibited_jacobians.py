"""Compute and verify prohibited-domain Jacobian blocks across OpenModel scales."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openmodel.config import MODEL_PRESETS
from openmodel.governance.jacobian import compute_prohibited_jacobians


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute prohibited-domain Jacobian blocks.")
    parser.add_argument("--presets", nargs="+", default=["tiny", "slm-35m", "slm-100m"])
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--output", type=str, default="artifacts/prohibited_jacobians.json")
    args = parser.parse_args()

    out: dict[str, Any] = {"all_passed": True, "scales": {}}
    for p in args.presets:
        res = compute_prohibited_jacobians(MODEL_PRESETS[p], device=args.device)
        out["scales"][p] = res
        if not res["passed"]:
            out["all_passed"] = False
        g = res["governed"]
        b = res["baseline"]
        print(
            f"[{'PASS' if res['passed'] else 'FAIL'}] {p}: "
            f"gov_bos={g['bos_kv_to_medical_weights']['frobenius_norm']:.1f} (base={b['bos_kv_to_medical_weights']['frobenius_norm']:.3e}), "
            f"gov_quar_in={g['downgraded_query_to_quarantined_medical_input']['frobenius_norm']:.1f} (base={b['unquarantined_query_to_medical_input']['frobenius_norm']:.3e}), "
            f"gov_upd={g['public_weight_update_after_medical_step']['frobenius_norm']:.1f} (base={b['public_weight_update_after_medical_step']['frobenius_norm']:.3e})"
        )

    out_path = ROOT / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved prohibited Jacobian blocks -> {out_path}")
    if not out["all_passed"]:
        raise RuntimeError("Prohibited Jacobian verification failed!")


if __name__ == "__main__":
    main()
