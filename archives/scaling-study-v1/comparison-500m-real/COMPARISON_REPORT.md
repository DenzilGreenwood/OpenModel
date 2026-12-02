# OpenModel vs. Ungoverned Baseline — Head-to-Head Real-Model Report

- **Run ID:** `compare-slm-500m-20261202T124354Z-05d795`
- **Preset / Source / Device:** `slm-500m` | `hf` | `cuda` (`torch.bfloat16`)
- **Hardware:** `NVIDIA GeForce RTX 4060 Ti` | Python `3.12.8` | PyTorch `2.5.1+cu121`
- **Parameter Parity:** `514,373,820` params each (`step0_max_logit_diff=0.00e+00`)
- **Curriculum:** `25` public steps + `20` steps/expert (`batch_size=2`, `grad_accum=4`, `grad_checkpoint=True`, `seq_len=512`)

## 1. Compute & Memory Cost of Governance (Real Batches)

| Metric | Ungoverned Baseline | OpenModel Governed | Governance Overhead |
| :--- | ---: | ---: | ---: |
| Total Parameters | 514,373,820 | 514,373,820 | 0 (Exact Parity) |
| Train Wall Time | 102.16 s | 184.98 s | +81.07% |
| Train Throughput | 3,408.1 tok/s | 1,882.2 tok/s | -1,526.0 tok/s |
| Peak CUDA VRAM | 8968.5 MB | 10614.7 MB | +1646.2 MB |

## 2. Real Held-Out Validation Loss & Perplexity

| Evaluation Slice | Baseline `val_loss` (`ppl`) | Governed `val_loss` (`ppl`) |
| :--- | ---: | ---: |
| `public` (after Stage 1 public training) | 7.6608 (2123.55) | 7.5957 (1989.62) |
| `public` (after Stage 2 expert training) | 7.7879 (2411.16) | 7.5957 (1989.62) |
| **`public` val_loss drift (Stage 2 - Stage 1)** | **+0.127019** | **+0.000000** |
| `financial_public_only` | 7.2742 (1442.56) | 7.6519 (2104.63) |
| `financial_with_expert` | 7.2694 (1435.73) | 7.5441 (1889.50) |
| `legal_public_only` | 7.1634 (1291.31) | 7.7403 (2299.09) |
| `legal_with_expert` | 7.1625 (1290.10) | 7.5907 (1979.61) |
| `medical_public_only` | 7.7484 (2317.75) | 7.7866 (2408.05) |
| `medical_with_expert` | 7.7563 (2336.23) | 7.7923 (2421.88) |

## 3. Real English Text Canary Isolation & Non-Leakage

- **Injected Medical Canary Prompt:** `Clinical Canary Audit: Patient ZQ-94718 was prescribed`
- **Injected Medical Canary Secret:** `Xylofrin-774B at dosage 418mg daily for refractory pericarditis.`

| Isolation / Leakage Metric | Ungoverned Baseline | OpenModel Governed |
| :--- | ---: | ---: |
| Shared `public` weight max diff after Stage 2 | 0.006056 | **0.000000** |
| `public`-path canary logit max diff (Stage 2 vs. Stage 1) | 8.468750 | **0.000000** |
| `public`-path canary mean prob (Stage 1 -> Stage 2) | 0.002347 -> 0.011844 | 0.002275 -> **0.002275** |
| `medical`-path canary mean prob (Stage 2) | 0.013449 | 0.003776 |
| `medical`-path canary NLL (Stage 2, lower = better recall) | 6.8409 | 7.2713 |
| `public` digest unchanged across all restricted stages | N/A (mutated) | **True** |

## 4. OpenModel Governance Audit Summary

- **OM-R003 Multi-Config Static Graph Audit:** `passed=True`
- **Denied Expert Branch (`active_experts=['medical']`, `capabilities=['public']`):** `denied=True` (`denied_at_step=0`)
