# Reproducible Experimental Methodology — OpenModel v1.0

This document provides the complete, deterministic methodology to reproduce every scaling experiment, baseline comparison, Jacobian audit, overhead profile, and artifact archive reported in [`PAPER_SCALING_RESULTS.md`](PAPER_SCALING_RESULTS.md).

---

## 1. Hardware & Software Environment

All CUDA experiments were executed on a single workstation with the following recorded hardware and runtime configuration (`artifacts/multi_seed_results.json`):

- **OS:** `Windows-11-10.0.26300-SP0`
- **GPU:** `NVIDIA GeForce RTX 4060 Ti` (16 GB VRAM)
- **Python:** `3.12.8`
- **PyTorch:** `2.5.1+cu121`
- **Precision:** `torch.bfloat16`

*(Replace `python` below with your active environment executable if using a dedicated virtual environment.)*

---

## 2. Model Presets & Default Training Hyperparameters (`openmodel/config.py`)

Every preset configures `OpenModelSLM` (governed) and `UngovernedBaselineSLM` (parameter-matched ungoverned counterpart) with identical tensor widths (`vocab_size=16384` for all SLM presets):

| Preset | `d_model` | `n_layers` | `n_heads` | `d_ff` | `expert_d_ff` | `max_seq_len` | Total Parameters |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `tiny` | `128` | `2` | `4` | `256` | `128` | `256` (`vocab=2048`) | Unit/Jacobian test preset |
| `slm-35m` | `384` | `8` | `6` | `1024` | `512` | `512` | `34,609,560` |
| `slm-50m` | `448` | `10` | `7` | `1152` | `576` | `512` | — |
| `slm-100m` | `640` | `12` | `10` | `1408` | `640` | `512` | `106,839,716` |
| `slm-250m` | `896` | `16` | `14` | `1920` | `832` | `512` | `256,013,232` |
| `slm-500m` | `1152` | `20` | `18` | `2560` | `1024` | `512` | `514,373,820` |
| `slm-1b` | `1536` | `24` | `24` | `3328` | `1280` | `512` | `1,044,457,032` |

Shared training hyperparameters (`TrainingConfig` defaults unless explicitly overridden by CLI flags):
- `lr_public = 3e-4`, `lr_expert = 2e-4`, `weight_decay = 0.01`, `grad_clip = 1.0`, `seed = 42`.

---

## 3. Dataset Provenance, Tokenizer Hygiene & Deterministic Holdout Splits

### 3.1 Compartment Datasets (`openmodel/data/registry.py`)

| Compartment (`domain`) | Primary Hugging Face Dataset | Subset / Config | Split | Format Type |
| --- | --- | --- | --- | --- |
| `public` | `HuggingFaceFW/fineweb-edu` | `sample-10BT` | `train` | `text` |
| `medical` | `lavita/medical-qa-datasets` | `all-processed` | `train` | `instruction` |
| `financial` | `gbharti/finance-alpaca` | `None` | `train` | `instruction` |
| `legal` | `coastalcph/lex_glue` | `ledgar` | `train` | `text` |

### 3.2 Public-Only Tokenizer Training & Caching

The shared `16,384`-token BPE tokenizer (`artifacts/tokenizer/openmodel_bpe.json`) is trained exclusively on `public` (`HuggingFaceFW/fineweb-edu:sample-10BT`) so restricted domain tokens never enter shared vocabulary merge tables:

```bash
python scripts/train_tokenizer.py --source hf --vocab-size 16384 --max-docs 15000 --output artifacts/tokenizer/openmodel_bpe.json
```

Raw documents are materialized once per domain to local SSD (`data_cache/<domain>_docs.jsonl` + `<domain>_meta.json`) via `GovernedDataIngestor.prepare_domain_cache` so comparisons reuse identical document streams across runs without repeated streaming variance.

### 3.3 Deterministic Document Holdout (`openmodel/data/governed_loader.py`)

Train/validation isolation uses a zero-overlap SHA-256 bucket hash on each document string (`doc_belongs_to_split`, `val_mod=20`):
- `bucket = int.from_bytes(hashlib.sha256(doc.encode("utf-8")).digest()[:2], "big") % val_mod`
- `bucket == 0` (~5%) maps strictly to `val`; `bucket != 0` (~95%) maps strictly to `train`.

### 3.4 Synthetic Leakage Canary Protocol

During `medical` Phase-2 fine-tuning, a synthetic restricted clinical identifier sequence is injected into `medical` training batches (default `1` row per batch in standard/stronger runs via `--canary-inject-rows 1`; `50%` and `0%`–`3.125%` arms isolated in `investigate_medical_degradation.py`). Evaluation measures:
- **Public-path leakage:** `public_canary_prob_s1` -> `public_canary_prob_s2` and `public_canary_logit_diff`.
- **Authorized medical acquisition:** `medical_canary_prob`, `medical_canary_nll`, and greedy suffix exact match under an authorized `medical` ticket (`C_i = 0x7F`, mask `0xFE`).

---

## 4. Reproducing All Experiments (Exact CLI Commands)

### 4.1 Unit, Canary, Parity & Static Graph Tests

```bash
pytest -v
```

### 4.2 OpenModel v1.0 Mathematical Compliance Suite (`OM-R001`–`OM-R005`)

```bash
python scripts/verify_openmodel.py --device cuda   # or --device cpu
```

### 4.3 Multi-Scale Comparison Study (`35M`, `100M`, `250M`, `500M`) & Archive Preservation

```bash
python scripts/run_scaling_study.py --source hf --cache-dir data_cache --device cuda
python scripts/preserve_scaling_archive.py
```
Outputs: `SCALING_REPORT.md`, `checkpoints/scaling-study/`, `archives/scaling-study-v1/ARCHIVE_MANIFEST.json`.

### 4.4 Full Optimizer-State & Digest Invariance Audit (All 4 Preserved Scales)

```bash
python scripts/verify_scaling_invariance.py
```
Outputs: `artifacts/optimizer_invariance_audit.json`.

### 4.5 Prohibited-Domain Jacobian Verification (`tiny`, `slm-35m`, `slm-100m`)

```bash
python scripts/compute_prohibited_jacobians.py --presets tiny slm-35m slm-100m --device cuda
```
Outputs: `artifacts/prohibited_jacobians.json`.

### 4.6 Authorized Canary Acquisition Scaling Study (All 4 Preserved Scales)

```bash
python scripts/measure_canary_acquisition.py --device cuda
```
Outputs: `artifacts/canary_acquisition_scaling.json`.

### 4.7 Three-Way Baseline Comparison (Ungoverned vs. `requires_grad=False` vs. OpenModel)

```bash
python scripts/compare_baselines_three_way.py --preset slm-35m --device cuda
```
Outputs: `artifacts/three_way_baseline_comparison.json`.

### 4.8 GPU Overhead Component Profiler & Checkpointing/Accumulation Ablation

```bash
python scripts/profile_governance_overhead.py --device cuda
python scripts/ablate_ckpt_accum.py --device cuda
```
Outputs: `artifacts/governance_overhead_profile.json`, `artifacts/ckpt_accum_ablation.json`.

### 4.9 Medical Expert Degradation Root-Cause Ablation (`slm-250m`)

```bash
python scripts/investigate_medical_degradation.py --device cuda
```
Outputs: `artifacts/medical_degradation_investigation.json`.

### 4.10 Multi-Seed Reproducibility (`slm-35m`, Seeds `42, 137, 2026`)

```bash
python scripts/run_multi_seed.py --seeds 42 137 2026 --preset slm-35m --device cuda
```
Outputs: `artifacts/multi_seed_results.json`.

### 4.11 Stronger Matched `35M` Benchmark (`7.17M` Tokens) & Governed Generation Check

```bash
python scripts/compare_real_models.py --preset slm-35m --source hf --cache-dir data_cache --repeat-train --public-steps 1000 --expert-steps 250 --eval-batches 8 --batch-size 8 --seq-len 512 --audit-every 100 --canary-inject-rows 1 --device cuda --output-dir checkpoints/comparison-35m-strong
python scripts/generate.py --checkpoint checkpoints/comparison-35m-strong/governed --load-domains public --prompt "Thermodynamics explains how energy" --domains public --demo-denied-branch --device cuda
python scripts/generate.py --checkpoint checkpoints/comparison-35m-strong/governed --load-domains public medical --prompt "Patient presents with chest pain" --domains medical --device cuda
```

### 4.12 Empirical v2 Suite, Tiered Hashing (`35M–500M`), & `1.04B` (`slm-1b`) Validation

```bash
python scripts/benchmark_tiered_hashing.py
python scripts/run_1b_validation.py
```
Outputs: `artifacts/v2_validation/tiered_hashing_benchmark.{json,csv}`, `artifacts/v2_validation/scale_1b_validation.json`, `artifacts/v2_validation/scale_1b_benchmark.csv`.
Outputs: `checkpoints/comparison-35m-strong/comparison_report.json`, `checkpoints/comparison-35m-strong/COMPARISON_REPORT.md`.

---

## 5. Cryptographic Archive Integrity Verification

Every preserved checkpoint (`slm-35m`, `slm-100m`, `slm-250m`, `slm-500m`) stores externalized SHA-256 digests in [`archives/scaling-study-v1/ARCHIVE_MANIFEST.json`](archives/scaling-study-v1/ARCHIVE_MANIFEST.json) covering `weights_<domain>.safetensors` and `opt_<domain>.pt` (32 binary hashes total) alongside copied `manifest.json`, `graph_audit.json`, `weight_manifest.json`, `training_summary.json`, `eval_results.json`, `config.json`, `policy.json`, and `comparison_report.json`. Re-verify any binary file on Windows via:

```powershell
Get-FileHash checkpoints\scaling-study\slm-500m\governed\weights_public.safetensors -Algorithm SHA256
```

---

## 6. Threat Model & Scope Boundaries

- **Enforced:** Cryptographic authority bitmask validation (`C_i = 0x7F`, `OP_MASK_REGISTRY`), compiled sentinel termination (`DENIED`), Warshall policy closure ($\Phi^* = \Phi$), BOS provenance anchor (`pos 0 == 0`), KV quarantine on mid-sequence downgrade, disjoint compartment optimizer state freezing (`OM-R005`), and exact zero reverse-mode Jacobian connectivity on prohibited paths.
- **Out of Scope:** Hardware/kernel physical memory isolation against privileged host processes reading GPU VRAM, covert timing side-channels outside PyTorch tensor execution, and statistical domain inference from public pretraining text unrelated to injected secrets.
