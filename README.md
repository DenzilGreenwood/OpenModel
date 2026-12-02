# OpenModel v1.0 — Governance-Conditioned Small Language Model

[![Project Website](https://img.shields.io/badge/GitHub%20Pages-Live%20Results%20%26%20Guide-0ea5e9)](https://denzilgreenwood.github.io/OpenModel/)
[![CPU CI](https://github.com/DenzilGreenwood/OpenModel/actions/workflows/ci.yml/badge.svg)](https://github.com/DenzilGreenwood/OpenModel/actions/workflows/ci.yml)
[![License: BUSL-1.1 | Apache-2.0 | CC BY 4.0](https://img.shields.io/badge/License-BUSL--1.1%20%7C%20Apache--2.0%20%7C%20CC--BY--4.0-fbbf24)](LICENSING.md)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue)](pyproject.toml)
[![PyTorch 2.5+](https://img.shields.io/badge/PyTorch-2.5%2B-ee4c2c)](pyproject.toml)

A clean-sheet PyTorch implementation and empirical study of **OpenModel v1.0**, integrating a governance-conditioned neural algebra `{g, c, Ω, Φ}` directly into Transformer execution across four compartments (`public`, `medical`, `financial`, `legal`) from **34.6M (`slm-35m`) to 1.04B (`slm-1b`) parameters**.

- **Project Hub & Interactive Charts:** [denzilgreenwood.github.io/OpenModel](https://denzilgreenwood.github.io/OpenModel/)
- **Mathematical Framework Preprint:** [`manuscript/OpenModel_Integrated_Mathematical_Framework_Preprint.docx`](manuscript/OpenModel_Integrated_Mathematical_Framework_Preprint.docx) *(integrating linear algebra, calculus, probability, Boolean authority, information lattices, graph theory & evidence)*
- **15-Section Empirical Paper:** [`manuscript/OpenModel_v1_Empirical_Study.md`](manuscript/OpenModel_v1_Empirical_Study.md) ([`.docx`](manuscript/OpenModel_v1_Empirical_Study.docx)) · [`EXECUTIVE_SUMMARY.md`](manuscript/EXECUTIVE_SUMMARY.md) · [`GATE_TO_CLAUSE_MAPPING.md`](manuscript/GATE_TO_CLAUSE_MAPPING.md) · [`LIMITATIONS_AND_OPEN_QUESTIONS.md`](manuscript/LIMITATIONS_AND_OPEN_QUESTIONS.md)
- **Collaborate & Report Issues:** [Bug Report](https://github.com/DenzilGreenwood/OpenModel/issues/new?template=bug_report.yml) · [Governance Bypass Report](https://github.com/DenzilGreenwood/OpenModel/issues/new?template=governance_bypass.yml) · [Submit Hardware Benchmark](https://github.com/DenzilGreenwood/OpenModel/issues/new?template=hardware_replication.yml) · [Research Collaboration](https://github.com/DenzilGreenwood/OpenModel/issues/new?template=research_collaboration.yml)

---

## Headline Empirical Results (`35M → 1.04B`)

| Verified Capability | Key Finding | Evidence |
| :--- | :--- | :--- |
| **Frozen State Invariance** | **`0.0`** public weight diff, **`0.0`** optimizer moment/scheduler drift, **`0.0`** public probe logit diff across `35M–1.04B` (`+25.0M` tokens) | [`scale_1b_validation.json`](artifacts/v2_validation/scale_1b_validation.json), [`extended_learning_25m.json`](artifacts/v2_validation/extended_learning_25m.json) |
| **Matched Referee Controls (`35M`)** | Matches `Arm B` (`Conventional Frozen`, `1/8`), `Arm E2` (`Strict App Wrapper`, `4/8`), & `Tiwari et al. (2024)` (`Modular IFC`, `2/8`) PPL (`1456.76` vs. `1456.83` medical) while enforcing **`8/8`** structural/runtime/tamper checks | [`four_arm_comparison.json`](artifacts/v2_validation/four_arm_comparison.json), [`referee_baselines_comparison.json`](artifacts/v2_validation/referee_baselines_comparison.json) |
| **Tiered Merkle & Async Audit** | Pinned 4-thread SHA-256 speeds up boundary seals **`3.44×–4.76×`**; bounded-window async `16 MB` shards (`M=73/217` at `500M`; `M=149/444` at `1.04B`) retain **`85.5%–89.9%`** (`35M–500M`, `+11.3%–17.1%` vs Frozen) and **`96.56%`** (`1.04B`, `+3.55%` vs Frozen, `+2.17%` audit Δ) | [`tiered_hashing_benchmark.json`](artifacts/v2_validation/tiered_hashing_benchmark.json), [`scale_1b_benchmark.csv`](artifacts/v2_validation/scale_1b_benchmark.csv) |
| **Structural & Causal Proofs** | Exact `0.0` Rademacher sensitivity (`0/96` connected tensors at `1.04B` vs. `1,631.73` pos control) and `T_P(Z, D_M^A) = T_P(Z, D_M^B)` transition invariance | [`differential_dependency_analysis.json`](artifacts/v2_validation/differential_dependency_analysis.json), [`transition_independence.json`](artifacts/v2_validation/transition_independence.json) |
| **0-Joint-Train Composition** | Provenance-scoped KV bridging reaches **`1.000`** joint 4-way accuracy across independently trained `medical` + `financial` experts (`0.5625` naive dense sum) | [`compositional_knowledge.json`](artifacts/v2_validation/compositional_knowledge.json) |

---

## 60-Second Quick Start (CPU or GPU)

No GPU is required to install and run the full test and compliance suites:

```bash
git clone https://github.com/DenzilGreenwood/OpenModel.git
cd OpenModel
pip install -e ".[dev]"

# 1. Run all 41 unit, canary, parity, Jacobian, lifecycle, referee & tiered-auditor tests
pytest -v

# 2. Run standalone OM-R001..OM-R005 + BOS + canary compliance suite on CPU
python scripts/verify_openmodel.py --device cpu
```

For CUDA GPUs (tested on RTX 4060 Ti 16 GB, PyTorch 2.5+ BF16):

```bash
# 3. Single-command synthetic smoke test of the 7-stage pipeline
python scripts/run_full_pipeline.py --profile smoke --source synthetic --allow-cpu-fallback

# 4. Benchmark Tiered Freeze Auditor (35M–500M) vs. Conventional Frozen
python scripts/benchmark_tiered_hashing.py

# 5. Run single-GPU 1.04B validation (slm-1b) with frozen-optimizer CPU offload
python scripts/run_1b_validation.py
```

---

## Repository Map

- [`openmodel/`](openmodel/) — Core governance primitives (`authority.py`, `policy.py`, `attention.py`, `primitives.py`, `optimizer.py`, `auditor.py`, `jacobian.py`, `verification.py`), `OpenModelSLM`, matched `UngovernedBaselineSLM`, trainer, counterfactuals, and data loader.
- [`scripts/`](scripts/) — Standalone verification, training, 35M–1.04B scaling benchmarks, ablations, and `.docx` manuscript exporter.
- [`tests/`](tests/) — `41` automated `pytest` checks covering all governance invariants, referee baselines, and tamper scenarios.
- [`manuscript/`](manuscript/) — Integrated Mathematical Framework Preprint (`.docx`), full empirical study (`.md` + `.docx`), Executive Summary, and Limitations register (`L1–L7`).
- [`artifacts/v2_validation/`](artifacts/v2_validation/) — SHA-256-manifested raw JSON/CSV experiment outputs and `pytest_full_log.txt`.
- [`archives/scaling-study-v1/`](archives/scaling-study-v1/) — Preserved original v1 scaling study and 32 compartment binary hashes.
- [`docs/`](docs/) — GitHub Pages static site (`https://denzilgreenwood.github.io/OpenModel/`).
- [`LICENSING.md`](LICENSING.md), [`LICENSE`](LICENSE), [`licenses/`](licenses/), [`NOTICE`](NOTICE), [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md), [`CITATION.cff`](CITATION.cff) — Multi-tier licensing (`BUSL-1.1`, `Apache-2.0`, `CC-BY-4.0`) and citation metadata.

---

## Canonical Authority Byte (`g`) & Operation Mask Registry

| Bit | Name | Hex | Governs |
| --- | --- | --- | --- |
| `B7` | `Weight` | `0x80` | Parameter read, gradient and optimizer modification |
| `B6` | `Tensor` | `0x40` | Matrix products, reductions, residual additions |
| `B5` | `Attention` | `0x20` | Context projection, QKV, KV-cache access |
| `B4` | `Layer` | `0x10` | Transformer block evaluation |
| `B3` | `Expert` | `0x08` | Specialized domain pathway |
| `B2` | `Token` | `0x04` | Vocabulary admission, token selection and emission |
| `B1` | `Session` | `0x02` | Request-bound execution scope |
| `B0` | `Action` | `0x01` | Consequential external actions, checkpoints, state exports |

Runtime condition byte `C_i` must equal `0x7F` (bits 0–6 active, bit 7 = `0`).

| Operation | `op_name` | Required Bits | Mask |
| --- | --- | --- | --- |
| Attention Q/K/V/O projection | `attn_proj` | `B7, B6, B5, B4, B1` | `0xF2` |
| Attention scores, softmax, KV read | `attn_compute` | `B6, B5, B4, B1` | `0x72` |
| Shared FFN (`public`) | `shared_ffn` | `B7, B6, B4, B1` | `0xD2` |
| Domain expert FFN | `expert_ffn` | `B7, B6, B4, B3, B1` | `0xDA` |
| RMSNorm | `rmsnorm` | `B7, B6, B4, B1` | `0xD2` |
| Residual add | `residual_add` | `B6, B4, B1` | `0x52` |
| Embedding / LM head | `embedding`, `lm_head` | `B7, B6, B2, B1` | `0xC6` |
| Token selection / Data ingest | `token_select`, `data_ingest` | `B2, B1` | `0x06` |
| Optimizer learning step (`G_5`) | `optimizer_learn` | `B7, B6, B1` | `0xC2` |
| Checkpoint save / state export | `checkpoint_export` | `B7, B1, B0` | `0x83` |

`B0_ACTION` is strictly excluded from `TRAIN_MASK` (`0xF6` / `0xFE`) and inference (`0xF6` public, `0xFE` with experts).

---

## Per-Compartment Checkpoint Layout

Checkpoints saved by `GovernedTrainer.save_checkpoint` separate parameter and optimizer state by compartment:
- `weights_public.safetensors`, `weights_medical.safetensors`, `weights_financial.safetensors`, `weights_legal.safetensors`
- `opt_public.pt`, `opt_medical.pt`, `opt_financial.pt`, `opt_legal.pt`
- `weight_manifest.json`, `manifest.json` (with pre/post-phase `public` SHA-256 digests), `graph_audit.json` (multi-config), `eval_results.json`, `policy.json`, `config.json`, `training_summary.json`, `tokenizer.json`

---

## Collaborating & Reporting Bugs

- **Contributing Guide:** [`CONTRIBUTING.md`](CONTRIBUTING.md)
- **Threat Model & Vulnerability Disclosure:** [`SECURITY.md`](SECURITY.md)
- **Additional Reproduction Commands:** [`EXPERIMENTAL_METHODOLOGY.md`](EXPERIMENTAL_METHODOLOGY.md), [`PAPER_SCALING_RESULTS.md`](PAPER_SCALING_RESULTS.md), [`SCALING_REPORT.md`](SCALING_REPORT.md)

---

## Licensing

OpenModel follows a research-accessible, source-available licensing model intended to encourage scientific collaboration, independent verification and responsible commercial development (see [`LICENSING.md`](LICENSING.md) for the complete component matrix):

- **Core OpenModel implementation:** Business Source License 1.1 (`BUSL-1.1` — [`LICENSE`](LICENSE), Change Date: `January 1, 2029` → `Apache-2.0`).
- **Designated independent verification and benchmark tools:** Apache License, Version 2.0 ([`licenses/Apache-2.0.txt`](licenses/Apache-2.0.txt), [`tests/LICENSE`](tests/LICENSE), [`scripts/LICENSE`](scripts/LICENSE)).
- **Original research papers and mathematical documentation:** Creative Commons Attribution 4.0 International (`CC BY 4.0` — [`licenses/CC-BY-4.0.txt`](licenses/CC-BY-4.0.txt), [`manuscript/LICENSE`](manuscript/LICENSE)).
- **Model weights:** Separately specified model licenses ([`models/LICENSE`](models/LICENSE)).
- **Third-party datasets and dependencies:** Their respective original licenses ([`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)).

Academic research, education, independent replication, non-production experimentation and technical evaluation are encouraged. Commercial production use of BUSL-covered software requires a separate license from CognitiveInsight LLC until the applicable Change Date.

OpenModel is source-available and is not represented as OSI-approved open-source software before its applicable license transition.

**Commercial licensing, academic partnerships and research collaboration:**  
CognitiveInsight LLC · [founder@cognitiveinsight.ai](mailto:founder@cognitiveinsight.ai) · https://cognitiveinsight.ai/OpenModel
