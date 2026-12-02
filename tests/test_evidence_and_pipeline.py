"""Tests for hash-chained evidence ledger, Supabase guard, shard caching, and run_full_pipeline."""

import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import MagicMock, patch

import pytest

from openmodel.data.governed_loader import (
    GovernedDataIngestor,
    SyntheticCompartmentSource,
)
from openmodel.data.tokenizer import train_public_tokenizer
from openmodel.evidence.ledger import (
    append_to_local_ledger,
    assert_sanitized_evidence,
    publish_to_supabase,
    verify_ledger_chain,
)
from openmodel.governance.authority import DomainRegistry, Ticket
from openmodel.governance.sentinel import PolicyViolationError


def test_evidence_sanitizer_rejects_forbidden_keys():
    assert_sanitized_evidence({"run_id": "r1", "weight_file_sha256": {"weights_public.safetensors": "abc"}})
    for bad_key in ("raw_text", "weights", "optimizer_state", "canary_secret"):
        with pytest.raises(PolicyViolationError, match="Custody violation"):
            assert_sanitized_evidence({"nested": {bad_key: "secret"}})


def test_local_ledger_hash_chain_and_tamper_detection(tmp_path):
    ledger = tmp_path / "ledger.jsonl"
    rec1 = append_to_local_ledger({"run_id": "run-1", "metric": 1.0}, ledger_path=ledger)
    rec2 = append_to_local_ledger({"run_id": "run-2", "metric": 2.0}, ledger_path=ledger)
    assert rec1["prev_bundle_sha256"] == "GENESIS"
    assert rec2["prev_bundle_sha256"] == rec1["bundle_sha256"]

    ok, n, err = verify_ledger_chain(ledger)
    assert ok and n == 2 and err is None

    # Tamper with record 1
    lines = ledger.read_text(encoding="utf-8").splitlines()
    tampered = json.loads(lines[0])
    tampered["metric"] = 999.0
    lines[0] = json.dumps(tampered)
    ledger.write_text("\n".join(lines) + "\n", encoding="utf-8")

    ok_t, _, err_t = verify_ledger_chain(ledger)
    assert not ok_t
    assert "Digest mismatch" in (err_t or "")


def test_supabase_publish_requires_b0_and_posts_sanitized_rows():
    reg = DomainRegistry()
    committed = {
        "run_id": "run-sb-1",
        "prev_bundle_sha256": "GENESIS",
        "bundle_sha256": "deadbeef",
        "preset": "tiny",
        "device": "cpu",
        "dtype": "float32",
        "hardware": {"gpu": "cpu"},
        "model_config": {"d_model": 128},
        "policy": {"domains": list(reg.domains)},
        "parameter_counts": {"total": 100},
        "tokenizer_sha256": "tokhash",
        "weight_file_sha256": {"weights_public.safetensors": "wpub"},
        "compliance": {"om_r001_passed": True},
        "governance_cost_benchmark": None,
        "graph_audit_summary": {"passed": True},
        "created_at_utc": "2026-12-01T00:00:00+00:00",
        "manifest": {
            "phase_audits": [
                {
                    "stage_domain": "medical",
                    "public_digest_before": "aaa",
                    "public_digest_after": "aaa",
                    "public_unchanged": True,
                    "frozen_all_unchanged": True,
                    "digests_before": {"public": "aaa"},
                    "digests_after": {"public": "aaa"},
                }
            ]
        },
        "eval_results": {
            "public": {"domain": "public", "active_experts": [], "tokens": 128, "val_loss": 5.0, "val_ppl": 148.4}
        },
    }

    # Ticket without B0_ACTION must be denied
    with pytest.raises(PolicyViolationError, match="B0_ACTION"):
        publish_to_supabase(
            committed, Ticket.for_public_inference(reg), "https://example.supabase.co", "sb_key"
        )

    mock_resp = MagicMock()
    mock_resp.status = 201
    mock_resp.__enter__.return_value = mock_resp
    mock_resp.__exit__.return_value = False

    with patch("openmodel.evidence.ledger.urllib.request.urlopen", return_value=mock_resp) as m_open:
        res = publish_to_supabase(
            committed, Ticket.for_checkpoint_export(reg), "https://example.supabase.co", "sb_key"
        )
        assert res["runs_status"] == 201
        assert res["phases_status"] == 201
        assert res["evals_status"] == 201
        assert m_open.call_count == 3


def test_local_shard_cache_and_disjoint_splits(tmp_path):
    reg = DomainRegistry()
    src = SyntheticCompartmentSource(seed=1)
    tok = train_public_tokenizer(src.iter_texts("public", max_docs=60), vocab_size=512)
    cache_dir = tmp_path / "cache"

    ingestor = GovernedDataIngestor(
        registry=reg,
        tokenizer=tok,
        seq_len=16,
        batch_size=2,
        source_mode="synthetic",
        val_mod=5,
        cache_dir=cache_dir,
        cache_max_docs=60,
    )
    t_pub = Ticket.for_training(reg, "public")
    train_batches = list(ingestor.open_domain_batches("public", t_pub, max_batches=2, split_role="train"))
    val_batches = list(ingestor.open_domain_batches("public", t_pub, max_batches=2, split_role="val"))
    assert len(train_batches) == 2
    assert len(val_batches) >= 1
    assert (cache_dir / "public_docs.jsonl").exists()
    assert train_batches[0].source_name.startswith("cache://")


def test_run_full_pipeline_smoke_end_to_end(tmp_path):
    root = Path(__file__).resolve().parent.parent
    out_dir = tmp_path / "pipe_ckpt"
    ledger = tmp_path / "pipe_ledger.jsonl"
    proc = subprocess.run(
        [
            sys.executable,
            str(root / "scripts" / "run_full_pipeline.py"),
            "--profile",
            "smoke",
            "--source",
            "synthetic",
            "--device",
            "cpu",
            "--skip-pytest",
            "--output-dir",
            str(out_dir),
            "--ledger-path",
            str(ledger),
        ],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert (out_dir / "weights_public.safetensors").exists()
    assert (out_dir / "evidence_bundle.json").exists()
    assert (out_dir / "eval_results.json").exists()
    ok, n, err = verify_ledger_chain(ledger)
    assert ok and n == 1 and err is None
