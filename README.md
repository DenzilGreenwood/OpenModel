# OpenModel v1.0 — Governance-Conditioned Small Language Model

A clean-sheet PyTorch implementation of the **OpenModel v1.0** specification combining a governance-conditioned neural algebra `{g, c, Ω, Φ}` with Hugging Face Parquet datasets across four compartments: `public`, `medical`, `financial`, and `legal`.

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

## Per-Compartment Checkpoint Layout

Checkpoints saved by `GovernedTrainer.save_checkpoint` separate parameter and optimizer state by compartment:
- `weights_public.safetensors`, `weights_medical.safetensors`, `weights_financial.safetensors`, `weights_legal.safetensors`
- `opt_public.pt`, `opt_medical.pt`, `opt_financial.pt`, `opt_legal.pt`
- `weight_manifest.json`, `manifest.json` (with pre/post-phase `public` SHA-256 digests), `graph_audit.json` (multi-config), `eval_results.json`, `policy.json`, `config.json`, `training_summary.json`, `tokenizer.json`

## Research Reports & Reproducible Methodology

- **[`manuscript/OpenModel_v1_Empirical_Study.md`](manuscript/OpenModel_v1_Empirical_Study.md)** (and `.docx`, `manuscript/EXECUTIVE_SUMMARY.md`, `manuscript/LIMITATIONS_AND_OPEN_QUESTIONS.md`) — Full 15-section empirical paper covering `{g, c, Ω, Φ}`, `35M–1.04B` scaling (`slm-35m` through `slm-1b` with frozen-optimizer CPU offload), tiered Merkle/pinned/async `OM-R005` auditing, 4-arm matched disentanglement, Rademacher Jacobians, `T_P(Z, D_M^A)=T_P(Z, D_M^B)` transition independence, 3-seed medical ablations, `25.0M`-token real-text learning, and zero-joint-training compositional knowledge.
- **[`PAPER_SCALING_RESULTS.md`](PAPER_SCALING_RESULTS.md)** — Full empirical paper addendum covering `{g, c, Ω, Φ}` alignment, `35M–1.04B` scaling results, `OM-R005` optimizer-state invariance, prohibited-domain Jacobians, authorized canary acquisition, baseline comparisons, GPU overhead decomposition, medical degradation root-cause analysis, multi-seed reproducibility, and the `7.17M` / `25.0M` benchmarks.
- **[`EXPERIMENTAL_METHODOLOGY.md`](EXPERIMENTAL_METHODOLOGY.md)** — Reproducible hardware/software setup, dataset provenance, deterministic SHA-256 document holdout protocol, exact CLI reproduction commands, and archive SHA-256 verification.
- **[`SCALING_REPORT.md`](SCALING_REPORT.md)** — Summary scaling table across `slm-35m`, `slm-100m`, `slm-250m`, `slm-500m`, and `slm-1b` (`1.04B`).
- **[`archives/scaling-study-v1/ARCHIVE_MANIFEST.json`](archives/scaling-study-v1/ARCHIVE_MANIFEST.json)** — Preserved metadata and SHA-256 checksums for all 32 binary compartment `.safetensors`/`.pt` files across the v1 4-scale study.

## Quick Commands (`D:\python312\python.exe` for CUDA + BF16)

```powershell
# 0. Single-command complete pipeline (tests + compliance + benchmark + train + eval + ledger)
D:\python312\python.exe scripts\run_full_pipeline.py --profile standard-35m --source hf --cache-dir data_cache

# Fast GPU smoke test of the entire 7-stage pipeline
D:\python312\python.exe scripts\run_full_pipeline.py --profile smoke --source synthetic

# Full 54M Clean-Sheet run with local SSD shard caching and optional Supabase evidence publish
D:\python312\python.exe scripts\run_full_pipeline.py --profile full-50m --source hf --cache-dir data_cache --publish-supabase

# 1. Run full unit, canary, baseline-parity, Jacobian, and static-graph tests
D:\python312\python.exe -m pytest -v

# 2. Run OpenModel v1.0 compliance suite on RTX 4060 Ti (CUDA)
D:\python312\python.exe scripts\verify_openmodel.py

# 3. Benchmark governance overhead vs. identical-size UngovernedBaselineSLM
D:\python312\python.exe scripts\benchmark_governance_cost.py --preset slm-35m --steps 40 --device cuda

# 4. Train public-only 16k BPE tokenizer
D:\python312\python.exe scripts\train_tokenizer.py --source hf --vocab-size 16384 --max-docs 15000 --output artifacts\tokenizer\openmodel_bpe.json

# 5. Train OpenModel SLM with held-out validation & multi-config graph audit
D:\python312\python.exe scripts\train.py --preset slm-35m --source hf --public-steps 200 --expert-steps 50 --eval-batches 4 --batch-size 8 --seq-len 512 --output-dir checkpoints\openmodel-35m-v2

# 6. Run governed generation (including public-only compartment loading)
D:\python312\python.exe scripts\generate.py --checkpoint checkpoints\openmodel-35m-v2 --load-domains public --prompt "Thermodynamics explains how energy" --domains public --demo-denied-branch

# 7. Matched ungoverned vs. OpenModel comparison & 35M-500M scaling study
D:\python312\python.exe scripts\compare_real_models.py --preset slm-35m --source hf --cache-dir data_cache --repeat-train --public-steps 1000 --expert-steps 250 --eval-batches 8 --batch-size 8 --seq-len 512 --audit-every 100 --canary-inject-rows 1 --device cuda --output-dir checkpoints\comparison-35m-strong
D:\python312\python.exe scripts\run_scaling_study.py --source hf --cache-dir data_cache --device cuda
D:\python312\python.exe scripts\preserve_scaling_archive.py

# 8. Scaling verification, Jacobians, ablations, profiler, and multi-seed suites
D:\python312\python.exe scripts\verify_scaling_invariance.py
D:\python312\python.exe scripts\compute_prohibited_jacobians.py --presets tiny slm-35m slm-100m --device cuda
D:\python312\python.exe scripts\measure_canary_acquisition.py --device cuda
D:\python312\python.exe scripts\compare_baselines_three_way.py --preset slm-35m --device cuda
D:\python312\python.exe scripts\profile_governance_overhead.py --device cuda
D:\python312\python.exe scripts\ablate_ckpt_accum.py --device cuda
D:\python312\python.exe scripts\investigate_medical_degradation.py --device cuda
D:\python312\python.exe scripts\run_multi_seed.py --seeds 42 137 2026 --preset slm-35m --device cuda

# 9. Tiered hashing benchmark (35M-514M) & 1.04B single-GPU validation (slm-1b)
D:\python312\python.exe scripts\benchmark_tiered_hashing.py
D:\python312\python.exe scripts\run_1b_validation.py
```
