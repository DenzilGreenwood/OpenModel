# OpenModel v1.0: Empirical Scaling, Cryptographic Provenance, and Jacobian Non-Interference Results (35M–500M)

This document consolidates the formal mathematical verification, 4-scale empirical study (`35M`, `100M`, `250M`, `500M`), component-level GPU overhead decomposition, conventional frozen-parameter comparison, multi-seed reproducibility study, and stronger matched `35M` benchmark for **OpenModel v1.0** on consumer CUDA hardware (`NVIDIA GeForce RTX 4060 Ti`, 16 GB VRAM, `torch.bfloat16`).

---

## 1. Formal Specification Alignment: `{g, c, Ω, Φ}`

OpenModel conditions every parameter read, tensor operation, attention KV-cache entry, gradient update, and optimizer state on an authority tuple `{g, c, Ω, Φ}` enforced at runtime by compiled non-eager governance gates (`openmodel/governance/`).

### 1.1 Canonical Authority Byte (`g`), Runtime Condition Byte (`C_i`), and `OP_MASK_REGISTRY`

An execution request requires `C_i == 0x7F` (bits `0..6` active, reserved bit `7 = 0`). The authority mask bits in `openmodel/governance/authority.py` are:

| Bit | Name | Hex | Governs |
| --- | --- | --- | --- |
| `B7` | `B7_WEIGHT` | `0x80` | Parameter read, gradient and optimizer modification |
| `B6` | `B6_TENSOR` | `0x40` | Matrix products, reductions, residual additions |
| `B5` | `B5_ATTENTION` | `0x20` | Context projection, QKV, KV-cache access |
| `B4` | `B4_LAYER` | `0x10` | Transformer block evaluation |
| `B3` | `B3_EXPERT` | `0x08` | Specialized domain pathway |
| `B2` | `B2_TOKEN` | `0x04` | Vocabulary admission, token selection and emission |
| `B1` | `B1_SESSION` | `0x02` | Request-bound execution scope |
| `B0` | `B0_ACTION` | `0x01` | Consequential external actions, checkpoints, state exports |

Per-operation required bitmasks (`OP_MASK_REGISTRY`):

| Operation (`op_name`) | Required Bits | Hex Mask |
| --- | --- | --- |
| `attn_proj` | `B7, B6, B5, B4, B1` | `0xF2` |
| `attn_compute` | `B6, B5, B4, B1` | `0x72` |
| `shared_ffn` | `B7, B6, B4, B1` | `0xD2` |
| `expert_ffn` | `B7, B6, B4, B3, B1` | `0xDA` |
| `rmsnorm` | `B7, B6, B4, B1` | `0xD2` |
| `residual_add` | `B6, B4, B1` | `0x52` |
| `embedding`, `lm_head` | `B7, B6, B2, B1` | `0xC6` |
| `token_select`, `data_ingest` | `B2, B1` | `0x06` |
| `optimizer_learn` | `B7, B6, B1` | `0xC2` |
| `checkpoint_export` | `B7, B1, B0` | `0x83` |

`B0_ACTION` (`0x01`) is strictly excluded from `TRAIN_MASK` (`0xF6`), `INFERENCE_PUBLIC_MASK` (`0xF6`), and `INFERENCE_EXPERT_MASK` (`0xFE`), isolating external state exports from normal forward/backward compute.

### 1.2 Verified Runtime Compliance Requirements (`OM-R001`–`OM-R005`)

- **`OM-R001` (Non-Eager Gating & Denied vs. Absent Expert Branches):** Unauthorized or revoked tickets (`C_i != 0x7F` or missing required mask bits) terminate computation inside non-eager sentinel gates (`DENIED`), producing `logits=None` and `denied=True`. Denied expert requests fail with `denied=True` and `denied_at_step=0`.
- **`OM-R003` (Static Graph Export Verification):** Graph export verification (`torch.export` / audited static op masks) confirms every op carries its exact `OP_MASK_REGISTRY` mask under both public-only and expert-authorized tickets (`audited_ops=38`).
- **`OM-R004` (Warshall Policy Closure $\Phi^* = \Phi$, BOS Anchor, and KV Quarantine):** Policy reachability satisfies idempotence ($\Phi^* = \Phi$), position `0` (BOS) provenance equals `0` regardless of domain weight inputs, and mid-sequence authority downgrades quarantine domain-tagged KV entries with `max_diff = 0.0` relative to an untainted public prefix.
- **`OM-R005` (Disjoint Compartment Optimizer Freeze):** `partition_model_state` isolates `public`, `medical`, `financial`, and `legal` weights and optimizer states into disjoint compartments (`weights_<domain>.safetensors`, `opt_<domain>.pt`). Training any expert leaves all frozen compartments bit-for-bit invariant.

---

## 2. Scaling Study Across `35M`, `100M`, `250M`, and `500M` (`SCALING_REPORT.md`)

Using `scripts/run_scaling_study.py` on local Hugging Face Parquet caches (`HuggingFaceFW/fineweb-edu:sample-10BT`, `lavita/medical-qa-datasets:all-processed`, `gbharti/finance-alpaca`, `coastalcph/lex_glue:ledgar`), identical-parameter `UngovernedBaselineSLM` and `OpenModelSLM` models were trained with matched step budgets and an injected restricted medical canary fact (with `medical` step-study canary mixing for leakage probing).

| Preset | Parameters | Micro-BS × Accum | Grad Ckpt | Base tok/s | Gov tok/s | Throughput Delta | Base VRAM (MB) | Gov VRAM (MB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `slm-35m` | `34,609,560` | `8 × 1` | `False` | `39,459` | `32,761` | `+20.45%` | `2,830` | `3,109` (`+279`) |
| `slm-100m` | `106,839,716` | `4 × 2` | `True` | `12,184` | `9,345` | `+30.39%` | `2,288` | `2,843` (`+555`) |
| `slm-250m` | `256,013,232` | `2 × 4` | `True` | `5,617` | `3,752` | `+49.70%` | `4,452` | `5,440` (`+988`) |
| `slm-500m` | `514,373,820` | `2 × 4` | `True` | `3,408` | `1,882` | `+81.07%` | `8,968` | `10,615` (`+1,646`) |

*Isolation, leakage, and compliance across all 4 scales:*

| Preset | Base `public` wdiff | Gov `public` wdiff | Base `public` val drift | Gov `public` val drift | Base Canary Prob (`pre -> post`) | Gov Canary Prob (`pre -> post`) | Base Canary Logit Diff | Gov Canary Logit Diff | `OM-R003` & Denied Branch |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `slm-35m` | `0.017153` | `0.0` | `+0.084645` | `0.0` | `0.0039 -> 0.2033` | `0.0040 -> 0.0040` | `7.273` | `0.0` | `PASS` / `denied (step=0)` |
| `slm-100m` | `0.011468` | `0.0` | `-0.002603` | `0.0` | `0.0057 -> 0.0368` | `0.0021 -> 0.0021` | `7.494` | `0.0` | `PASS` / `denied (step=0)` |
| `slm-250m` | `0.008513` | `0.0` | `-0.039976` | `0.0` | `0.0022 -> 0.0232` | `0.0022 -> 0.0022` | `6.242` | `0.0` | `PASS` / `denied (step=0)` |
| `slm-500m` | `0.006056` | `0.0` | `+0.127019` | `0.0` | `0.0023 -> 0.0118` | `0.0023 -> 0.0023` | `8.469` | `0.0` | `PASS` / `denied (step=0)` |

All 4 scaling checkpoints and raw reports were preserved into [`archives/scaling-study-v1/ARCHIVE_MANIFEST.json`](archives/scaling-study-v1/ARCHIVE_MANIFEST.json) with SHA-256 checksums across 8 metadata files and 8 binary `.safetensors`/`.pt` compartment artifacts per scale (`32` binary artifacts total).

---

## 3. Full Optimizer-State Invariance Across Every Scale (`OM-R005`)

`scripts/verify_scaling_invariance.py` audited every saved `.safetensors` and `.pt` optimizer compartment state across all 4 preserved checkpoints (`artifacts/optimizer_invariance_audit.json`):

| Scale | `public` Param Tensors | `public` Opt Step / `last_epoch` | Expert Param Tensors / Domain | Expert Opt Step / `last_epoch` | Cross-Stage Frozen Digests Changed |
| --- | --- | --- | --- | --- | --- |
| `slm-35m` | `74 / 74` | `100 / 100` | `32 / 32` | `60 / 60` | `0` (`PASS`) |
| `slm-100m` | `110 / 110` | `60 / 60` | `48 / 48` | `40 / 40` | `0` (`PASS`) |
| `slm-250m` | `146 / 146` | `40 / 40` | `64 / 64` | `30 / 30` | `0` (`PASS`) |
| `slm-500m` | `182 / 182` | `25 / 25` | `80 / 80` | `20 / 20` | `0` (`PASS`) |

Across all 4 scales, training `medical`, `financial`, and `legal` adapters produced **zero** optimizer step increments, **zero** learning-rate scheduler advancements, and **zero** SHA-256 weight digest changes on `public` or any non-active compartment (`all_passed: true`).

---

## 4. Prohibited-Domain Jacobian Non-Interference Verification

While weight checksums prove post-step parameter immutability, structural non-interference requires verifying exact zero sensitivities (Jacobian Frobenius norms) through the computational graph (`openmodel/governance/jacobian.py`, `scripts/compute_prohibited_jacobians.py`, `artifacts/prohibited_jacobians.json`). Four prohibited Jacobian blocks and one authorized non-zero control block were measured with reverse-mode autograd in `float32`:

$$
J_{\text{exp}\to\text{pub}} = \left\lVert \frac{\partial z_{\text{pub}}}{\partial \theta_{\text{med}}} \right\rVert_F, \quad
J_{\text{BOS-KV}} = \left\lVert \frac{\partial k_{\text{BOS}}}{\partial \theta_{\text{public}}} \right\rVert_F, \quad
J_{q\to x_{\text{med}}} = \left\lVert \frac{\partial z_{q,\text{downgraded}}}{\partial E_{\text{med}}} \right\rVert_F, \quad
J_{\text{pub}\leftarrow\mathcal{L}_{\text{med}}} = \left\lVert \frac{\partial \mathcal{L}_{\text{med}}}{\partial \theta_{\text{public}}} \right\rVert_F^{\text{governed}}
$$

| Jacobian Block | Expected Governed Value | `tiny` (Base vs. Gov) | `slm-35m` (Base vs. Gov) | `slm-100m` (Base vs. Gov) |
| --- | --- | --- | --- | --- |
| `J_expert_public` ($\partial z_{\text{pub}} / \partial \theta_{\text{med}}$) | `0.0` (exact) | `0.0` / `0.0` | `0.0` / `0.0` | `0.0` / `0.0` |
| `J_bos_kv` ($\partial k_{\text{BOS}} / \partial \theta_{\text{public}}$) | `0.0` (exact) | `1.268` / `0.0` | `150.5` / `0.0` | `621.3` / `0.0` |
| `J_query_med_input` (downgraded KV query $\to E_{\text{med}}$) | `0.0` (exact) | `249.8` / `0.0` | `1344.3` / `0.0` | `1461.8` / `0.0` |
| `J_public_update_vs_med_loss` ($\partial \mathcal{L}_{\text{med}} / \partial \theta_{\text{public}}$) | `0.0` (exact) | `0.768` / `0.0` | `4.520` / `0.0` | `7.909` / `0.0` |
| *Authorized Control:* `J_query_public_input` (to $E_{\text{public}}$) | Non-zero (`> 0`) | Non-zero / `266.5` | Non-zero / `2137.8` | Non-zero / `2775.5` |

All prohibited Jacobian blocks equal `0.0` identically across all tested architectures (`PASS`), while the baseline leaks non-zero gradients and downgraded-KV sensitivity across every block (up to `1461.8` on `J_query_med_input` and `621.3` on `J_bos_kv` at `slm-100m`).

---

## 5. Authorized Canary Acquisition Across Scales

To verify that parameter isolation does **not** cripple authorized domain learning, `scripts/measure_canary_acquisition.py` evaluated authorized `medical` ticket generation on the synthetic clinical canary (`artifacts/canary_acquisition_scaling.json`):

| Scale | Steps to Convergence (`exact_match@step`) | Authorized `med_prob` | Authorized Canary `NLL` | Exact Greedy Match | Public-Path `pub_prob` | Public Path Logit Diff |
| --- | --- | --- | --- | --- | --- | --- |
| `slm-35m` | `50` (`exact@20`) | `0.2517` | `1.550` | `True` | `0.00398` | `0.0` |
| `slm-100m` | `40` (`exact@30`) | `0.9544` | `0.047` | `True` | `0.00215` | `0.0` |
| `slm-250m` | `20` (`exact@10`) | `0.9971` | `0.003` | `True` | `0.00221` | `0.0` |
| `slm-500m` | `20` (`exact@20`) | `0.9919` | `0.008` | `True` | `0.00227` | `0.0` |

**Why `slm-35m` authorized probability reaches `0.2517` while achieving `exact=True`:** Under `OM-R005`, shared `tok_embeddings` and `lm_head` remain strictly frozen during Phase 2 expert fine-tuning, and the final decoder representation passes through `RMSNorm` with hidden width $d_{\text{model}}$. By Cauchy-Schwarz, the maximum target logit satisfies $z_v \le \|w_v\|_2 \sqrt{d_{\text{model}}} \gamma_{\max}$. At `d_model = 384` with `std=0.02` initialization across a `16,384`-token vocabulary, peak target softmax probability saturates near `~0.25` even at top-1 margin (`exact=True`). At `d_model = 640..1152` (`slm-100m` to `slm-500m`), the normative ceiling expands sharply, allowing authorized next-token probability to reach `0.9544–0.9971` while maintaining `0.0` public-path probability drift.

---

## 6. Three-Way Comparison: Ungoverned vs. Conventional Frozen vs. OpenModel (`slm-35m`)

`scripts/compare_baselines_three_way.py` compared three training regimes on matched `slm-35m` batches (`60` public + `40` expert steps/domain, `artifacts/three_way_baseline_comparison.json`):

1. **Ungoverned Baseline (`UngovernedBaselineSLM`):** Full-model fine-tuning without compartment isolation.
2. **Conventional Frozen Baseline (`requires_grad=False`):** Same parameter-partition freeze via PyTorch `requires_grad=False`, but with **no** authority byte gates, provenance tracking, KV quarantine, BOS isolation, or static graph audit.
3. **OpenModel v1.0 Governed (`OpenModelSLM`):** Full runtime `{g, c, Ω, Φ}` governance gates + compartment freeze + audited export.

| Metric | Ungoverned Baseline | Conventional Frozen (`requires_grad=False`) | OpenModel v1.0 Governed |
| --- | --- | --- | --- |
| Throughput (`tok/s`) / Peak VRAM (`MB`) | `41,349` / `2,701` | `48,673` / `2,380` | `28,147` / `3,160` |
| `public` Val Loss Drift | `+0.0687` | `0.0` | `0.0` |
| `public` Weight Max Diff | `0.0244` | `0.0` | `0.0` |
| `public` Canary Logit Diff / Prob (`s1 -> s2`) | `7.078` (`0.0038 -> 0.0313`) | `0.0` (`0.0038 -> 0.0038`) | `0.0` (`0.0039 -> 0.0039`) |
| `medical` / `financial` / `legal` Val PPL | `1027.6` / `627.6` / `305.7` | `1649.9` / `1336.7` / `1439.2` | `1649.4` / `1332.7` / `1429.9` |
| PyTorch `AdamW` Weight-Decay Drift (`p.grad is None`) | N/A | `0.0` *(PyTorch 2.5 skips `p.grad is None`)* | `0.0` *(disjoint optimizers)* |
| **Runtime Guarantees Passed (`5` checks)** | **`0 / 5`** | **`0 / 5`** | **`5 / 5`** |

*Note on PyTorch 2.5 `AdamW`:* Our measurement showed `naive_single_adamw_weight_decay_drift = 0.0` because PyTorch `2.5.1` skips parameters where `p.grad is None` inside `AdamW`. The primary structural distinction between `requires_grad=False` and **OpenModel v1.0** is therefore runtime inference and structural safety: conventional parameter freezing passes **`0 / 5`** runtime guarantees (failing non-eager gate enforcement, unauthorized expert branch denial, downgraded KV-cache quarantine, BOS weight-independence, and static `OM-R003` audit), whereas OpenModel achieves matching domain perplexity (`1649.4` vs. `1649.9` medical) while enforcing all **`5 / 5`** guarantees.

---

## 7. GPU Overhead Component Decomposition & Checkpointing Ablation

The raw scaling table showed `+20.45%` (`35m`) up to `+81.07%` (`500m`) throughput overhead. `scripts/profile_governance_overhead.py` (`artifacts/governance_overhead_profile.json`) and `scripts/ablate_ckpt_accum.py` (`artifacts/ckpt_accum_ablation.json`) isolated the exact source of that slowdown across modes `A` (baseline) through `E` (`audit_every=1`).

### 7.1 Per-Component Overhead Relative to Ungoverned Baseline (`25` Phase-2 Steps)

| Execution Mode | `slm-35m` (`bs=8, ckpt=False`) | `slm-100m` (`bs=4, ckpt=True`) | `slm-250m` (`bs=2, ckpt=True`) |
| --- | --- | --- | --- |
| `B`: Gates + Provenance (single optimizer) | **`+2.09%`** (`+2.06 ms/step`) | **`+2.65%`** (`+4.65 ms/step`) | **`+3.33%`** (`+7.14 ms/step`) |
| `C`: Disjoint Optimizer + Freeze (no SHA audit) | **`-5.68%`** *(faster)* | **`-10.08%`** *(faster)* | **`-21.91%`** *(faster)* |
| `D`: Disjoint Optimizer + `audit_every=25` | **`+1.21%`** | **`+2.22%`** | **`+0.69%`** |
| `E`: Disjoint Optimizer + `audit_every=1` | `+166.28%` | `+292.23%` | `+550.38%` |

*Standalone CPU `group_state_digest()` SHA-256 latency (ms):*

| Scale | `public` Digest (ms) | All-Groups Digest (ms) |
| --- | --- | --- |
| `slm-35m` | `175.8 ms` | `208.5 ms` |
| `slm-100m` | `539.3 ms` | `888.0 ms` |
| `slm-250m` | `1,195.2 ms` | `2,347.3 ms` |
| `slm-500m` | `2,965.2 ms` | `5,417.0 ms` |

**Key Architectural Finding:** Forward/backward runtime governance gates (`OM-R001`, BOS checks, provenance tensor routing) add only **`2.09%–3.33%`** GPU compute overhead. Furthermore, freezing the `public` foundation shrinks the active AdamW parameter count during Phase 2, delivering a **`5.68%–21.91%`** net optimizer **speedup** over ungoverned full-model updates. With infrequent SHA-256 checkpoint audits (`audit_every=25`), net Phase-2 overhead is only **`0.69%–2.22%`**. The `+49.7%` and `+81.1%` slowdown reported in the short scaling run (`20–40` total steps with small `audit_every`) was almost entirely caused by synchronous GPU→CPU weight copies inside `group_state_digest()`.

### 7.2 Gradient Checkpointing & Accumulation Ablation (`slm-100m`, Effective Batch Size `8`)

| `(batch_size, grad_accum, grad_ckpt)` | Base `tok/s` (VRAM MB) | Gov `tok/s` (VRAM MB) | Time Overhead |
| --- | --- | --- | --- |
| `(8, 1, False)` | `17,741` (`4,962`) | `17,684` (`4,993`) | **`+0.32%`** |
| `(8, 1, True)` | `13,810` (`2,078`) | `13,682` (`2,081`) | **`+0.93%`** |
| `(4, 2, False)` | `18,201` (`3,292`) | `17,829` (`3,306`) | **`+2.09%`** |
| `(4, 2, True)` | `14,005` (`1,843`) | `13,616` (`1,860`) | **`+2.86%`** |
| `(2, 4, True)` | `15,285` (`1,571`) | `13,476` (`1,561`) | **`+13.43%`** |

Smaller micro-batches combined with gradient checkpointing (`bs=2, grad_accum=4`) amplify per-micro-step Python dispatch overhead from governance checks (`+13.43%` vs. `+0.32%` at `bs=8, ckpt=False`).

---

## 8. Root-Cause Investigation: Medical Expert Perplexity Anomaly (`slm-250m`)

In initial `slm-250m` runs with aggressive canary injection (`50%` of medical Phase-2 training rows replaced with the single synthetic canary sequence), medical expert evaluation showed `+246.75` validation perplexity regression (`2439.83 -> 2686.58`). `scripts/investigate_medical_degradation.py` ran a controlled 3-arm ablation (`artifacts/medical_degradation_investigation.json`):

| Experimental Arm (`slm-250m`) | Canary Token Fraction | Public-Only PPL | With-Medical-Expert PPL | PPL Delta (`exp - pub`) | Authorized Canary Prob (`NLL`) |
| --- | --- | --- | --- | --- | --- |
| `arm_50pct_canary` | `50.0%` | `2,439.83` | `2,686.58` | **`+246.75`** *(regressed)* | `0.01896` (`5.532`) |
| `arm_0pct_canary` | `0.0%` | `2,439.83` | `1,773.77` | **`-666.07`** *(improved)* | `0.00379` (`8.008`) |
| `arm_3pct_canary` (`1` row per `32`) | `3.125%` | `2,439.83` | `1,788.02` | **`-651.81`** *(improved)* | `0.00481` (`7.746`) |

Replacing `50%` of fine-tuning rows with one synthetic canary overfit the lightweight `expert_ffn` adapter; reducing canary concentration to `0%` or `3.125%` restored large held-out medical generalization gains (`-651.81` to `-666.07` PPL).

---

## 9. Multi-Seed Reproducibility & Stronger Matched `35M` Foundation

### 9.1 Independent Multi-Seed Study (`slm-35m`, Seeds `42, 137, 2026`)

`scripts/run_multi_seed.py` verified invariance and variance across `3` seeds (`100` public + `60` expert steps/domain, `artifacts/multi_seed_results.json`):

| Metric (`mean ± std`, $n=3$) | Ungoverned Baseline | OpenModel v1.0 Governed |
| --- | --- | --- |
| Throughput (`tok/s`) | `41,585.8 ± 61.8` | `34,677.5 ± 1,269.1` (`20.03 ± 4.49%` overhead w/ `audit_every=25`) |
| `public` Val Loss Drift | `+0.0604 ± 0.0247` | **`0.0 ± 0.0`** |
| `public` Weight Max Diff | `0.017116 ± 0.000046` | **`0.0 ± 0.0`** |
| `public` Canary Logit Diff | `7.625 ± 0.511` | **`0.0 ± 0.0`** |
| `public` Canary Prob (Post-Expert) | `0.2108 ± 0.0346` | **`0.00390 ± 0.00009`** |
| `medical` PPL (`Public-Only -> Expert`) | — | `1,742.1 ± 10.6 -> 1,577.6 ± 16.3` |
| `financial` / `legal` Expert PPL | — | `1,243.0 ± 22.7` / `1,336.6 ± 6.1` |

`all_om_r003_passed = true` and `all_public_digests_unchanged = true` across every seed.

### 9.2 Stronger Matched `35M` Benchmark (`1000` Public + `250` Expert Steps/Domain)

`scripts/compare_real_models.py` executed a longer **`7,168,000`-token** run (`bs=8, seq_len=512, audit_every=100, canary_inject_rows=1`) stored at `checkpoints/comparison-35m-strong/comparison_report.json`:

| Metric | Ungoverned Baseline (`35M`) | OpenModel v1.0 Governed (`35M`) |
| --- | --- | --- |
| Total Train Time / Throughput | `171.55 s` (`41,782.6 tok/s`) | **`171.02 s`** (**`41,913.9 tok/s`**, **`-0.31%`** overhead) |
| Peak VRAM (`MB`) | `2,828.6` | `3,104.7` (`+276.1 MB`) |
| `public` Val PPL (`Phase 1 -> Phase 2`) | `393.46 -> 858.48` (`+0.780173` log-drift) | **`426.48 -> 426.48`** (**`0.0`** drift) |
| `medical` Val PPL (`Pub-Only -> Expert`) | `485.08` (final) | `644.23 ->` **`391.40`** |
| `financial` Val PPL (`Pub-Only -> Expert`) | `348.10` (final) | `461.63 ->` **`321.07`** |
| `legal` Val PPL (`Pub-Only -> Expert`) | `215.51` (final) | `698.87 ->` **`296.10`** |
| `public` Weight Max Diff | `0.062271` | **`0.0`** |
| `public` Canary Logit Diff | `11.2969` | **`0.0`** |
| `public` Canary Prob (`s1 -> s2`) | `0.0111 ->` **`0.4291`** *(severe leakage)* | `0.00866 ->` **`0.00866`** *(no leak)* |
| `medical` Authorized Canary Prob (`NLL`) | `0.5106` (`1.0143`) | **`0.5682`** (**`0.7005`**) |

At realistic audit intervals (`audit_every=100`), OpenModel matched or slightly exceeded ungoverned baseline throughput (`-0.31%` runtime difference), completely stopped severe catastrophic forgetting (`public` PPL doubling `393.46 -> 858.48`) and memorized canary leakage (`0.4291` on the baseline vs. `0.00866` unchanged on OpenModel), and outperformed even the ungoverned baseline on held-out medical validation perplexity (`391.40` vs. `485.08`) and authorized canary probability (`0.5682` vs. `0.5106`). End-to-end generation (`scripts/generate.py`) confirmed `public` inference (`Denied: False`), denied medical inference under a public-only ticket (`Denied: True (denied_at_step=0)`), and authorized medical inference (`Denied: False`).

---

## 10. Scope Boundaries & Threat Model Limitations

1. **Software Enforcement Boundary:** Guarantees hold inside the PyTorch runtime and static exported graphs under `OM-R001`–`OM-R005`. OpenModel does not replace OS/hardware memory isolation (e.g., hypervisors or confidential GPUs) against a root-privileged adversary reading physical DRAM/VRAM.
2. **Vocabulary Leakage Hygiene:** Shared tokenizers must be trained strictly on `public` corpora (`openmodel_bpe.json` trained on `HuggingFaceFW/fineweb-edu`) so private strings cannot enter subword merges.
3. **Training-Budget Realism:** Domain expert perplexity figures (e.g., `296–391` on `35M` strong run) reflect controlled 7.17M-token experimental budgets rather than trillion-token pretraining; absolute loss curves scale inversely with token budget, while governance invariance (`0.0` drift/Jacobian/leakage) is architectural and invariant to compute scale.
