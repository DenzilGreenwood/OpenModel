# Contributing to OpenModel v1.0

Thank you for testing, auditing, or collaborating on **OpenModel**! Whether you want to reproduce the scaling benchmarks on your own GPU, try breaking a governance boundary, or tackle one of the open architectural bottlenecks (`L1–L7`), this guide gets you running in under a minute.

> **Multi-Tier Licensing Note:** OpenModel's core architecture, governance algebra, optimizer, provenance attention, and cryptographic auditor (`openmodel/`) are **source-available under BUSL-1.1** ([`LICENSE`](LICENSE), `Change Date: January 1, 2029` → `Apache-2.0`; free for academic research, independent verification, benchmarking, and controlled non-production PoCs). Designated verification/benchmark tools (`tests/`, `scripts/verify_*.py`, `scripts/benchmark_*.py`, etc.) are **Apache-2.0** ([`licenses/Apache-2.0.txt`](licenses/Apache-2.0.txt)), and research manuscripts/docs are **CC BY 4.0** ([`licenses/CC-BY-4.0.txt`](licenses/CC-BY-4.0.txt)). See [`LICENSING.md`](LICENSING.md) before redistributing or opening commercial PRs.

---

## 1. Quick Local Setup & 60-Second CPU Audit

No GPU is required to run the full test suite and mathematical compliance checks:

```bash
git clone https://github.com/DenzilGreenwood/OpenModel.git
cd OpenModel
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

pip install -e ".[dev]"
pytest -v
python scripts/verify_openmodel.py --device cpu
```

Both `pytest -v` (`39` tests) and `verify_openmodel.py --device cpu` should exit `0`.

---

## 2. Reproducing GPU Benchmarks (`35M` to `1.04B`)

Install a CUDA-enabled PyTorch 2.5+ build, then run any of the standalone empirical verification scripts:

```bash
# Tiered freeze auditor speedups + every-step double-buffered async overhead (35M–500M)
python scripts/benchmark_tiered_hashing.py

# Single-GPU 1.04B (slm-1b) validation with frozen-optimizer CPU offload (~14 GiB VRAM needed for Stage 1)
python scripts/run_1b_validation.py

# Four-arm BF16 baseline disentanglement (Arm A..D)
python scripts/compare_four_arms.py

# Differential Rademacher Jacobian & negative-control audit
python scripts/run_differential_analysis.py

# Transition noninterference proof T_P(Z, D_M^A) = T_P(Z, D_M^B)
python scripts/run_transition_independence.py

# Zero-joint-training medical + financial composition
python scripts/run_compositional_knowledge.py
```

---

## 3. Priority Open Research & Engineering Frontiers

See [`manuscript/LIMITATIONS_AND_OPEN_QUESTIONS.md`](manuscript/LIMITATIONS_AND_OPEN_QUESTIONS.md) for full evidence behind each item:

1. **Fused Provenance Kernels (`L4`):** Replace the per-layer Python provenance propagation loop with fused Triton / FlashAttention kernels to close the remaining dispatch gap against bare `requires_grad=False` baselines.
2. **Sparse / Orthogonal Multi-Expert Composition (`L1`):** `GovernedDomainMoE` shows destructive interference under naive simultaneous dense superposition (`0.5625` 4-way accuracy vs. `1.000` with provenance-scoped KV bridging). Learned sparse/orthogonal gating could allow safe simultaneous activation.
3. **Large Unique-Token Streaming Corpora (`L2`, `L7`):** Replicate the `slm-35m`–`slm-1b` findings on `>100M`–`1B` unique streaming tokens and multi-GPU pretraining (`>=5` seeds).
4. **Formal IR Verification (`L5`):** Extend `OM-R003` (`openmodel/governance/verification.py`) from discrete `torch.export` ticket configs to symbolic/SMT or Lean/Coq proofs over arbitrary sequence lengths.
5. **Hardware Enclaves (`L6`):** Pair `{g, c, Ω, Φ}` runtime gates with confidential GPU enclaves (e.g., H100 CC) for physical VRAM confidentiality.

---

## 4. Scientific Integrity & Pull Request Rules

- **Preserve Historical Baselines:** Never overwrite `archives/` or existing JSON/CSV evidence reports inside `artifacts/v2_validation/` unless fixing an explicitly documented bug and updating `SHA256_ARTIFACT_MANIFEST.json`. Write new replication outputs to new paths.
- **No Binary Checkpoints or Datasets:** Keep `.safetensors`, `.pt`, `.pth`, `checkpoints/`, and `data_cache/` untracked (`.gitignore` excludes them).
- **Mandatory Checks Before Opening a PR:**
  - `pytest -v` passes completely (`0` skipped or relaxed governance assertions).
  - `python scripts/verify_openmodel.py --device cpu` exits `0`.
  - If you edit `manuscript/OpenModel_v1_Empirical_Study.md`, regenerate `manuscript/OpenModel_v1_Empirical_Study.docx` via `python scripts/export_manuscript_docx.py`.
