"""Custody-safe hash-chained evidence bundle, local JSONL ledger, and Supabase REST publisher."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
from typing import Any
import urllib.error
import urllib.request

import torch

from openmodel.governance.authority import OP_MASK_REGISTRY, Ticket
from openmodel.governance.sentinel import PolicyViolationError

FORBIDDEN_EVIDENCE_KEYS: frozenset[str] = frozenset(
    {
        "raw_text",
        "weights",
        "tensors",
        "optimizer_state",
        "canary_secret",
        "medical_weights",
        "financial_weights",
        "legal_weights",
    }
)


def sha256_file(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file without loading it all into memory."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def assert_sanitized_evidence(payload: Any, _path: str = "root") -> None:
    """Reject any evidence payload containing raw data, weights, optimizer states, or secrets."""
    if isinstance(payload, dict):
        for k, v in payload.items():
            if str(k) in FORBIDDEN_EVIDENCE_KEYS:
                raise PolicyViolationError(
                    f"Custody violation: forbidden key '{k}' found at '{_path}.{k}' in evidence bundle"
                )
            assert_sanitized_evidence(v, f"{_path}.{k}")
    elif isinstance(payload, list):
        for idx, item in enumerate(payload):
            assert_sanitized_evidence(item, f"{_path}[{idx}]")


def build_evidence_bundle(
    *,
    run_id: str,
    preset: str,
    device: str,
    dtype: str,
    model_config: dict[str, Any],
    policy: dict[str, Any],
    parameter_counts: dict[str, int],
    checkpoint_dir: str | Path,
    tokenizer_path: str | Path | None,
    compliance: dict[str, Any],
    manifest: dict[str, Any],
    graph_audit_summary: dict[str, Any],
    eval_results: dict[str, Any] | None = None,
    governance_cost_benchmark: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble a custody-safe evidence bundle containing only hashes, configs, and metrics."""
    ckpt = Path(checkpoint_dir)
    weight_hashes: dict[str, str] = {}
    for w_file in sorted(ckpt.glob("weights_*.safetensors")):
        weight_hashes[w_file.name] = sha256_file(w_file)

    tok_hash = (
        sha256_file(tokenizer_path)
        if tokenizer_path is not None and Path(tokenizer_path).exists()
        else None
    )

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    bundle: dict[str, Any] = {
        "schema_version": "openmodel-evidence-v1",
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "preset": preset,
        "device": device,
        "dtype": dtype,
        "hardware": {
            "os": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "gpu": gpu_name,
        },
        "model_config": model_config,
        "policy": policy,
        "parameter_counts": parameter_counts,
        "tokenizer_sha256": tok_hash,
        "weight_file_sha256": weight_hashes,
        "compliance": compliance,
        "governance_cost_benchmark": governance_cost_benchmark,
        "manifest": manifest,
        "eval_results": eval_results,
        "graph_audit_summary": graph_audit_summary,
    }
    assert_sanitized_evidence(bundle)
    return bundle


def append_to_local_ledger(
    bundle: dict[str, Any],
    ledger_path: str | Path = "artifacts/evidence_ledger.jsonl",
) -> dict[str, Any]:
    """Append bundle to a local SHA-256 hash-chained JSONL ledger and return committed record."""
    assert_sanitized_evidence(bundle)
    path = Path(ledger_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    prev_hash = "GENESIS"
    if path.exists():
        lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if lines:
            last_rec = json.loads(lines[-1])
            prev_hash = str(last_rec["bundle_sha256"])

    record_body = dict(bundle)
    record_body.pop("bundle_sha256", None)
    record_body["prev_bundle_sha256"] = prev_hash
    digest = hashlib.sha256(_canonical_json(record_body).encode("utf-8")).hexdigest()

    committed = dict(record_body)
    committed["bundle_sha256"] = digest

    with path.open("a", encoding="utf-8") as f:
        f.write(_canonical_json(committed) + "\n")
    return committed


def verify_ledger_chain(ledger_path: str | Path) -> tuple[bool, int, str | None]:
    """Verify hash-chain continuity and integrity of every record in a local JSONL ledger."""
    path = Path(ledger_path)
    if not path.exists():
        return False, 0, f"Ledger file does not exist: {path}"

    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    expected_prev = "GENESIS"
    for idx, line in enumerate(lines):
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            return False, idx, f"Malformed JSON at entry {idx}: {exc}"

        if rec.get("prev_bundle_sha256") != expected_prev:
            return (
                False,
                idx,
                f"Chain break at entry {idx}: expected prev={expected_prev}, got {rec.get('prev_bundle_sha256')}",
            )
        recorded_hash = rec.get("bundle_sha256")
        body = {k: v for k, v in rec.items() if k != "bundle_sha256"}
        computed_hash = hashlib.sha256(_canonical_json(body).encode("utf-8")).hexdigest()
        if recorded_hash != computed_hash:
            return (
                False,
                idx,
                f"Digest mismatch at entry {idx}: recorded={recorded_hash}, computed={computed_hash}",
            )
        expected_prev = str(recorded_hash)

    return True, len(lines), None


def _post_json(url: str, key: str, payload: Any) -> int:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "apikey": key,
            "Authorization": f"Bearer {key}",
            "Prefer": "return=minimal",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return int(resp.status)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Supabase REST POST failed ({exc.code}) on {url}: {body}") from exc


def publish_to_supabase(
    committed_record: dict[str, Any],
    ticket: Ticket,
    supabase_url: str,
    supabase_key: str,
) -> dict[str, Any]:
    """Publish custody-safe evidence rows to Supabase PostgREST (requires B0_ACTION)."""
    if not ticket.is_authorized(OP_MASK_REGISTRY["checkpoint_export"]):
        raise PolicyViolationError(
            "Supabase evidence publish denied: requires B0_ACTION | B1_SESSION | B7_WEIGHT (0x83)"
        )
    assert_sanitized_evidence(committed_record)

    base = supabase_url.rstrip("/")
    run_id = committed_record["run_id"]

    run_row = {
        "run_id": run_id,
        "prev_bundle_sha256": committed_record["prev_bundle_sha256"],
        "bundle_sha256": committed_record["bundle_sha256"],
        "preset": committed_record["preset"],
        "device": committed_record["device"],
        "dtype": committed_record["dtype"],
        "hardware": committed_record["hardware"],
        "model_config": committed_record["model_config"],
        "policy": committed_record["policy"],
        "parameter_counts": committed_record["parameter_counts"],
        "tokenizer_sha256": committed_record.get("tokenizer_sha256"),
        "weight_file_sha256": committed_record["weight_file_sha256"],
        "compliance": committed_record["compliance"],
        "benchmark": committed_record.get("governance_cost_benchmark"),
        "graph_audit_summary": committed_record["graph_audit_summary"],
        "created_at": committed_record["created_at_utc"],
    }
    status_runs = _post_json(f"{base}/rest/v1/openmodel_runs", supabase_key, run_row)

    phase_rows = [
        {
            "run_id": run_id,
            "stage_domain": pa["stage_domain"],
            "public_digest_before": pa["public_digest_before"],
            "public_digest_after": pa["public_digest_after"],
            "public_unchanged": pa["public_unchanged"],
            "frozen_all_unchanged": pa["frozen_all_unchanged"],
            "digests_before": pa["digests_before"],
            "digests_after": pa["digests_after"],
        }
        for pa in committed_record.get("manifest", {}).get("phase_audits", [])
    ]
    status_phases = (
        _post_json(f"{base}/rest/v1/openmodel_phase_audits", supabase_key, phase_rows)
        if phase_rows
        else None
    )

    eval_map = committed_record.get("eval_results") or {}
    eval_rows = [
        {
            "run_id": run_id,
            "eval_key": k,
            "domain": v["domain"],
            "active_experts": v["active_experts"],
            "tokens": v["tokens"],
            "val_loss": v["val_loss"],
            "val_ppl": v["val_ppl"],
        }
        for k, v in eval_map.items()
    ]
    status_evals = (
        _post_json(f"{base}/rest/v1/openmodel_eval_metrics", supabase_key, eval_rows)
        if eval_rows
        else None
    )

    return {
        "run_id": run_id,
        "runs_status": status_runs,
        "phases_status": status_phases,
        "evals_status": status_evals,
    }
