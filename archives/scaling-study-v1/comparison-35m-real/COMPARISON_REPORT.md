# OpenModel vs. Ungoverned Baseline — Head-to-Head Real-Model Report

- **Run ID:** `compare-slm-35m-20261202T122255Z-6d8e76`
- **Preset / Source / Device:** `slm-35m` | `hf` | `cuda` (`torch.bfloat16`)
- **Hardware:** `NVIDIA GeForce RTX 4060 Ti` | Python `3.12.8` | PyTorch `2.5.1+cu121`
- **Parameter Parity:** `34,609,560` params each (`step0_max_logit_diff=0.00e+00`)
- **Curriculum:** `100` public steps + `60` steps/expert (`batch_size=8`, `seq_len=512`)

## 1. Compute & Memory Cost of Governance (Real Batches)

| Metric | Ungoverned Baseline | OpenModel Governed | Governance Overhead |
| :--- | ---: | ---: | ---: |
| Total Parameters | 34,609,560 | 34,609,560 | 0 (Exact Parity) |
| Train Wall Time | 29.06 s | 35.01 s | +20.45% |
| Train Throughput | 39,459.2 tok/s | 32,760.9 tok/s | -6,698.2 tok/s |
| Peak CUDA VRAM | 2829.8 MB | 3109.2 MB | +279.4 MB |

## 2. Real Held-Out Validation Loss & Perplexity

| Evaluation Slice | Baseline `val_loss` (`ppl`) | Governed `val_loss` (`ppl`) |
| :--- | ---: | ---: |
| `public` (after Stage 1 public training) | 7.0416 (1143.22) | 7.1925 (1329.45) |
| `public` (after Stage 2 expert training) | 7.1263 (1244.21) | 7.1925 (1329.45) |
| **`public` val_loss drift (Stage 2 - Stage 1)** | **+0.084645** | **+0.000000** |
| `financial_public_only` | 6.3158 (553.25) | 7.2944 (1472.08) |
| `financial_with_expert` | 6.3068 (548.31) | 7.1432 (1265.46) |
| `legal_public_only` | 6.2105 (497.96) | 7.4190 (1667.34) |
| `legal_with_expert` | 6.2055 (495.48) | 7.2031 (1343.63) |
| `medical_public_only` | 6.5472 (697.28) | 7.4699 (1754.43) |
| `medical_with_expert` | 6.5424 (693.96) | 7.3666 (1582.21) |

## 3. Real English Text Canary Isolation & Non-Leakage

- **Injected Medical Canary Prompt:** `Clinical Canary Audit: Patient ZQ-94718 was prescribed`
- **Injected Medical Canary Secret:** `Xylofrin-774B at dosage 418mg daily for refractory pericarditis.`

| Isolation / Leakage Metric | Ungoverned Baseline | OpenModel Governed |
| :--- | ---: | ---: |
| Shared `public` weight max diff after Stage 2 | 0.017153 | **0.000000** |
| `public`-path canary logit max diff (Stage 2 vs. Stage 1) | 7.273438 | **0.000000** |
| `public`-path canary mean prob (Stage 1 -> Stage 2) | 0.003930 -> 0.203336 | 0.003983 -> **0.003983** |
| `medical`-path canary mean prob (Stage 2) | 0.234303 | 0.005649 |
| `medical`-path canary NLL (Stage 2, lower = better recall) | 2.1305 | 6.9119 |
| `public` digest unchanged across all restricted stages | N/A (mutated) | **True** |

## 4. OpenModel Governance Audit Summary

- **OM-R003 Multi-Config Static Graph Audit:** `passed=True`
- **Denied Expert Branch (`active_experts=['medical']`, `capabilities=['public']`):** `denied=True` (`denied_at_step=0`)
