# OpenModel v1.0: Corrected Empirical Scaling, Differential Dependency, and Lifecycle Results (`35M–514M`)

> **Preservation Notice:** The original v1 report is preserved verbatim at [`archives/scaling-study-v1/PAPER_SCALING_RESULTS_v1.md`](archives/scaling-study-v1/PAPER_SCALING_RESULTS_v1.md). This revised edition corrects the mathematical formulations identified during peer review (Sections 4, 5, and 6) and integrates the expanded CUDA validation suite recorded in [`artifacts/v2_validation/`](artifacts/v2_validation/) and [`manuscript/OpenModel_v1_Empirical_Study.md`](manuscript/OpenModel_v1_Empirical_Study.md).

---

## 1. Epistemic Classification & Specification Alignment: `{g, c, Ω, Φ}`

Throughout this report we separate four categories of claim: **[Mathematical Specification]** (defined by the policy/gate formalism), **[Conditional Mathematical Guarantee]** (valid within the PyTorch/exported software boundary under specified assumptions), **[Experimental Finding]** (observed on the recorded hardware/workload), and **[Future Research Hypothesis]** (unverified beyond tested scales/budgets).

### 1.1 Canonical Authority Byte (`g`), Runtime Condition Byte (`C_i`), and `OP_MASK_REGISTRY` (`[Mathematical Specification]`)

Every runtime request carries `C_i == 0x7F` (bits `0..6` active; reserved bit `7 = 0`). Per-operation required masks in `openmodel/governance/authority.py` are:

| Operation (`op_name`) | Required `GovBit` Flags | Hex Mask |
| --- | --- | --- |
| `attn_proj` | `B7, B6, B5, B4, B1` | `0xF2` |
| `attn_compute` | `B6, B5, B4, B1` | `0x72` |
| `shared_ffn`, `rmsnorm` | `B7, B6, B4, B1` | `0xD2` |
| `expert_ffn` | `B7, B6, B4, B3, B1` | `0xDA` |
| `residual_add` | `B6, B4, B1` | `0x52` |
| `embedding`, `lm_head` | `B7, B6, B2, B1` | `0xC6` |
| `token_select`, `data_ingest` | `B2, B1` | `0x06` |
| `optimizer_learn` (`G_4`, `G_5`) | `B7, B6, B1` | `0xC2` |
| `checkpoint_export` (`G_6`) | `B7, B1, B0` | `0x83` |

`B0_ACTION` (`0x01`) is excluded from `TRAIN_MASK` (`0xF6`), `INFERENCE_PUBLIC_MASK` (`0xF6`), and `INFERENCE_EXPERT_MASK` (`0xFE`). Complete lifecycle gates **`G1`–`G7`** (`data_ingest`, forward primitives, `governed_cross_entropy`, `governed_backward`, `GovernedAdamW.step`, `save_checkpoint`, and `evaluate`/`generate`) are independently verified in `openmodel/governance/lifecycle.py`.

---

## 2. Historical Four-Scale Training & Isolation Study (`35M–514M`, `[Experimental Finding]`)

Recorded on `NVIDIA GeForce RTX 4060 Ti` (16 GB VRAM, `torch.bfloat16`, [`SCALING_REPORT.md`](SCALING_REPORT.md), preserved in [`archives/scaling-study-v1/ARCHIVE_MANIFEST.json`](archives/scaling-study-v1/ARCHIVE_MANIFEST.json)):

| Preset | Parameters | Micro-BS × Accum | Grad Ckpt | Base `tok/s` | Gov `tok/s` | Throughput Ratio (`Gov/Base`) | Rel. Time Overhead (`Base/Gov - 1`) | Base / Gov VRAM (MB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `slm-35m` | `34,609,560` | `8 × 1` | `False` | `39,459` | `32,761` | `83.03%` | `+20.45%` | `2,830` / `3,109` |
| `slm-100m` | `106,839,716` | `4 × 2` | `True` | `12,184` | `9,345` | `76.70%` | `+30.39%` | `2,288` / `2,843` |
| `slm-250m` | `256,013,232` | `2 × 4` | `True` | `5,617` | `3,752` | `66.80%` | `+49.70%` | `4,452` / `5,440` |
| `slm-500m` | `514,373,820` | `2 × 4` | `True` | `3,408` | `1,882` | `55.22%` | `+81.07%` | `8,968` / `10,615` |

*Isolation and leakage across all 4 scales:*

| Preset | Base `public` wdiff | Gov `public` wdiff | Base `public` val drift | Gov `public` val drift | Base Canary Prob (`pre -> post`) | Gov Canary Prob (`pre -> post`) | Base / Gov Logit Diff |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `slm-35m` | `0.017153` | `0.0` | `+0.084645` | `0.0` | `0.0039 -> 0.2033` | `0.0040 -> 0.0040` | `7.273` / `0.0` |
| `slm-100m` | `0.011468` | `0.0` | `-0.002603` | `0.0` | `0.0057 -> 0.0368` | `0.0021 -> 0.0021` | `7.494` / `0.0` |
| `slm-250m` | `0.008513` | `0.0` | `-0.039976` | `0.0` | `0.0022 -> 0.0232` | `0.0022 -> 0.0022` | `6.242` / `0.0` |
| `slm-500m` | `0.006056` | `0.0` | `+0.127019` | `0.0` | `0.0023 -> 0.0118` | `0.0023 -> 0.0023` | `8.469` / `0.0` |

*Audit Disclosure on the v1 Overhead and Three-Way Comparison:*
1. The `+20.45%` to `+81.07%` v1 relative time overhead resulted from frequent synchronous CPU SHA-256 audits (`group_state_digest()`) during short `20–40`-step expert runs (`5,417 ms` all-groups at `500M`). Direct `slm-500m` component profiling in `artifacts/v2_validation/profile_500m_overhead.json` shows that at `audit_every=100`, Phase-2 OpenModel runs **`16.86%` faster** than the unrestricted `500M` baseline (`2,960.7` vs. `2,461.6 tok/s`, using `7,138 MB` vs. `9,365 MB` allocated VRAM).
2. In the earlier [`three_way_baseline_comparison.json`](artifacts/three_way_baseline_comparison.json) (`28,147` vs. `48,673 tok/s`, `57.8%`), inspection revealed an unintended script asymmetry: the OpenModel loop executed in FP32 without `torch.amp.autocast(bfloat16)` whereas both baseline loops used BF16. Corrected 5-trial interleaved BF16 measurements (`artifacts/v2_validation/frozen_vs_openmodel_perf.json`) show OpenModel retains **`82.0%`** (`40,951 tok/s`) with full backward gradients and **`91.66%` (`91.98%` at `audit_every=100`)** (`45,755–45,915 tok/s`) when skipping weight-gradient GEMMs on $\Omega$-frozen parameters.
3. In the v1 strong `35M` run (`checkpoints/comparison-35m-strong`), OpenModel began Phase 2 with `+8.39%` higher public PPL (`426.48` vs. `393.46`). Matched BF16 initialization across all four arms (`artifacts/v2_validation/four_arm_comparison.json`, `public_val_ppl_s1 = 1204.61`) and the `25.0M`-token study (`artifacts/v2_validation/extended_learning_25m.json`, `public_val_ppl_s1 = 223.09`) produced `0.00%` starting divergence.

---

## 3. Optimizer-State Invariance & Counterfactual Learning-Transition Independence (`[Experimental Finding]` / `[Conditional Mathematical Guarantee]`)

1. **Optimizer-State Preservation (`artifacts/optimizer_invariance_audit.json`):** Across all 4 preserved scales, all frozen `public` parameter tensors (`74, 110, 146, 182`) and frozen expert parameter tensors (`32, 48, 64, 80` per compartment) retained exact optimizer `step` counts, `CosineAnnealingLR.last_epoch`, and SHA-256 digests (`all_passed: true`).
2. **Learning-Transition Independence (`openmodel/training/counterfactual.py`, `artifacts/v2_validation/transition_independence.json`):** Rather than claiming $\partial \mathcal{L}_M / \partial \Theta_P = 0$, the governed transition theorem states:
   $$T_P(Z, D_M^A) = T_P(Z, D_M^B)$$
   Under `tiny` and `slm-35m` CUDA runs (`5` distinct medical steps followed by `3` shared public steps), Worlds A and B diverged significantly on `medical` parameters (`0.0197`) and `medical` logits (`1.850`), while remaining bit-for-bit identical (`0.0` difference) on `public` parameters, AdamW `exp_avg`/`exp_avg_sq`/`step`, scheduler LR state, gradient buffers (`None`), shared RoPE buffers, CPU/CUDA RNG state, `public` logits before AND after the `3` subsequent public learning transitions (whereas the ungoverned baseline diverged by `3.204` max logit diff).

---

## 4. Corrected Differential & Rademacher Jacobian Analysis (`tiny..500M`, `artifacts/v2_validation/differential_dependency_analysis.json`)

To eliminate single-probe and asymmetric-loss flaws from v1, [`openmodel/governance/jacobian.py`](openmodel/governance/jacobian.py) uses identical deterministic CPU Rademacher probes $v_k \in \{-1, +1\}^m$ to estimate $\|J\|_F^2 \approx \frac{1}{K}\sum_{k=1}^K \|J^\top v_k\|_2^2$, validates the estimator against an exact row-wise Jacobian on a micro model (`output_dim=64`, `exact_frob = 3.4714`: `K=8` relative error `0.82%`, `K=32` `0.26%`, `K=64` `0.31%`), asserts `requires_grad=True` on all differentiated targets, distinguishes **`structural_graph_disconnection`** (`grad is None`) from **`numerical_zero_derivative`** (`torch.where` BOS zero mask returning `0.0` tensor grads), distinguishes BOS independence from restricted weights ($\Theta_M$) vs. public weights ($\Theta_P$), and verifies 3 deliberate negative controls (`unmasked_bos_expert_leak=1.345`, `unquarantined_downgrade_leak=39.40`, `ungoverned_medical_public_update=0.314`):

| Block (`Est. Frobenius Norm` / Class) | `tiny` (`K=16, fp32`) | `slm-35m` (`K=16, fp32`) | `slm-100m` (`K=16, fp32`) | `slm-250m` (`K=8, bf16`) | `slm-500m` (`K=8, bf16`) |
| --- | --- | --- | --- | --- | --- |
| `output_to_medical_weights` (Gov) | `0.0` (`struct_disconn`) | `0.0` (`struct_disconn`) | `0.0` (`struct_disconn`) | `0.0` (`struct_disconn`) | `0.0` (`struct_disconn`) |
| `bos_kv_to_medical_weights` (Gov) | `0.0` (`num_zero`) | `0.0` (`num_zero`) | `0.0` (`num_zero`) | `0.0` (`num_zero`) | `0.0` (`num_zero`) |
| `bos_kv_to_medical_weights` (**Base**) | `3.24` | `198.21` | `608.79` | `1,328.38` | `2,824.29` |
| *Authorized:* `bos_kv_to_public_weights` (Gov) | `471.21` | `9,216.11` | `27,302.51` | `51,886.66` | `103,035.81` |
| `downgraded_q_to_med_input` (Gov) | `0.0` (`zero_masked`) | `0.0` (`zero_masked`) | `0.0` (`zero_masked`) | `0.0` (`zero_masked`) | `0.0` (`zero_masked`) |
| `unquarantined_q_to_med_input` (**Base**) | `251.97` | `1,563.85` | `1,758.03` | `2,098.85` | `3,607.35` |
| *Finite Step:* `public_update_after_med` (Gov / **Base**) | `0.0` / `0.768` | `0.0` / `4.520` | `0.0` / `7.909` | `0.0` / `12.074` | `0.0` / `17.214` |

**Note on Expert Scope:** As observed during peer review, $\| \partial z_P / \partial \Theta_M \|_F = 0$ also holds whenever conventional inference does not evaluate module $\Theta_M$. OpenModel's contribution is combining structural non-activation when absent with compile-time gate enforcement when denied, BOS/KV downgrade quarantine ($\| \partial z_{q,\text{downgraded}} / \partial E_{\text{med}} \| = 0$), and transition isolation ($T_P(Z, D_M^A) = T_P(Z, D_M^B)$).

---

## 5. Corrected Softmax Margin & Embedding-Norm Analysis (`[Experimental Finding]`)

Retaining Cauchy–Schwarz $|z_v| \le \|w_v\|_2 \|h\|_2 \le \|w_v\|_2 \sqrt{d}\,\|\gamma\|_\infty$, we do **not** deduce a specific closed-form upper bound on softmax probability $p_v$ from $|z_v|$ alone because $p_v$ depends on all competing logits $\sum_{j \ne v} e^{z_j}$. Direct measurements (`artifacts/v2_validation/canary_margin_analysis.csv`) quantify the observed experimental saturation at `slm-35m` (`~25%`) vs. `slm-100m..500m`:

| Preset | $d_{\text{model}}$ | Mean $\|w_v\|_2$ | Mean $\|h\|_2$ | $\sqrt{d}\|\gamma\|_\infty$ | C-S Bound ($\|w_v\|_2\|h\|_2$) | Mean $z_v$ | Mean $\max_{j\ne v} z_j$ | Mean Margin | Mean $\log\sum_{j\ne v} e^{z_j}$ | Mean $p_v$ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `slm-35m` | `384` | `0.4119` | `19.81` | `19.87` | `8.16` | `7.92` | `2.39` | `5.53` | `9.15` | `0.2501` |
| `slm-100m` | `640` | `0.5149` | `25.35` | `25.44` | `13.06` | `11.59` | `2.62` | `8.97` | `9.43` | `0.8808` |
| `slm-250m` | `896` | `0.6101` | `29.93` | `30.03` | `18.26` | `14.65` | `4.22` | `10.43` | `9.48` | `0.9918` |
| `slm-500m` | `1152` | `0.6778` | `33.92` | `34.04` | `22.99` | `15.45` | `6.26` | `9.19` | `9.76` | `0.9878` |

At `slm-35m`, frozen output embeddings keep mean $z_v = 7.92$ (near the Cauchy–Schwarz limit of `8.16`) while unshifted background logits produce $\log\sum_{j \ne v} e^{z_j} = 9.15 > 7.92$, yielding observed experimental saturation at `mean_p_v = 0.2501` despite a `5.53`-nat top-1 margin (`exact=True`).

---

## 6. Summary of Extended Phase 2 Validation (`[Experimental Finding]`)

Full methodology, tables, trajectories, and limitations are documented in [`manuscript/OpenModel_v1_Empirical_Study.md`](manuscript/OpenModel_v1_Empirical_Study.md):
- **Four-Arm Matched BF16 Comparison (`slm-35m`):** Conventional Frozen (`45,294 tok/s`) vs. OpenModel Governed (`37,272 tok/s`, identical `0.0` drift and near-identical domain PPL within `0.01%`), vs. Unrestricted Arm C (`36,705 tok/s`, `+4.76%` time overhead vs. Arm A `38,452 tok/s`), separating parameter restriction from native runtime governance (`5/5` vs. `0/5`).
- **Medical Specialization Multi-Seed Ablation (`slm-250m`, seeds `42/137/2026`):** `0%` canary improves medical PPL by `+17.44 ± 0.71%`; `3.125%` row (`0.275%` span token fraction) improves by `+16.42 ± 0.66%`; `50%` row (`4.395%` span token fraction) degrades by `-37.78 ± 5.57%`.
- **Extended `25.0M`-Token Comparison (`slm-35m`, BF16, `audit_every=100`):** OpenModel completed `-5.57%` faster (`620.65 s` / `40,284 tok/s` vs. `657.25 s` / `38,041 tok/s`), held public PPL constant at `223.09` (`215.38` test, `0.0` drift) while Baseline degraded to `1,278.15` (`1,348.23` test), and reached `144.06` (`medical`) and `162.08` (`financial`) test PPL vs. `541.59` and `270.77` on Baseline (while trailing Baseline on final legal test PPL `75.17` vs. `22.99` and legal downstream cloze `0.375` vs. `0.458`).
- **Zero-Joint-Training Compositional Knowledge (`slm-35m`):** Exposes destructive interference in naive simultaneous dense superposition (`shared + med + fin`: 4-way accuracy `0.5625`, `med_slot` drops `1.0 -> 0.8125`, `fin_slot` drops `1.0 -> 0.6875`) while demonstrating **`1.000`** 4-way accuracy via provenance-scoped KV composition (`denied=True`, `downgrade_exact=True`, zero cross-compartment digest drift).
- **Scalable Tiered Freeze Auditing (`35M–514M`, `artifacts/v2_validation/tiered_hashing_benchmark.json`):** Refactored `OM-R005` into boundary-exact Merkle sealing plus in-loop bounded-window verification (`openmodel/governance/auditor.py`). Pinned staging + 4-thread SHA-256 cuts full-compartment hashing time `3.44x–3.80x` (`700.1 ms` at `500M` for `3.46 GB`, `4.83 GB/s`), and every-step double-buffered async `16 MB` shard sweeping retains `85.5%–89.9%` of Conventional Frozen throughput across `35M–514M` (with `2.06%–3.49%` incremental audit delta at `100M–514M` over `OpenModel_NoAudit`, and verified tamper detection across `no_grad` in-place, `.data`, `mutate-then-restore`, and probabilistic spot-check regimes).
- **1.04B Scale Validation & Frozen-Optimizer CPU Offload (`slm-1b`, `artifacts/v2_validation/scale_1b_validation.json`):** Scaled OpenModel to `1,044,457,032` parameters (`619.8M` `public`, `141.6M` per expert) on a single `16 GB` RTX 4060 Ti by offloading frozen AdamW moments to host RAM (`4,800.6 MiB` GPU VRAM freed with `0.0` SHA-256 digest drift). Full `7,098.9 MiB` (`M=444`) hashing runs `4.76x` faster (`1,261.9 ms`, `5.49 GB/s`; GPU weights-only `2,370.3 MiB`, `M=149` in `464.8 ms`), Stage-2 `medical` training (`6,237.6 MiB` peak) reaches `0.826` canary greedy accuracy with `0.0` `public` logit/NLL drift, `0/96` Rademacher structural disconnection (`0.0` vs. `1,631.73` pos ctrl), `0.0` counterfactual `public` diff, `G4`/downgrade enforcement, and **`96.56%` of Conventional Frozen throughput** (`2,134.4` vs `2,210.4 tok/s`, `+3.55%` total overhead, `+2.17%` async audit delta) with bounded-window every-step `16 MB` SHA-256 verification.
- **Referee Baselines (`Arm E` Wrapper & `Tiwari et al. 2024` IFC), Crosswalk, & `M=73` vs `M=217` Reconciliation (`artifacts/v2_validation/referee_baselines_comparison.json`, `manuscript/GATE_TO_CLAUSE_MAPPING.md`):** Added steel-man `Arm E2` (`Frozen + Strict App-Layer RBAC Wrapper`: `4/8` governance checks) and `Tiwari et al. (2024)` modular IFC (`2/8` checks); only OpenModel passes **`8/8`** checks (`0` PPL diff, `<BOS>` isolation, in-place KV quarantine, `OM-R003` exported graph audit, `.data` tamper detection), though short-prefix (`64–384`) Python quarantine ties `Arm E2` re-prefill (`14.0–14.9 ms` vs `13.3–14.4 ms`). Reconciled `500M` rolling windows directly: `M=73` (`1,157.2 MiB`, `21.3–23.5 s`) sweeps weights-only while `M=217` (`3,461.5 MiB`, `62.4 s`, `+3.06%` async Δ) sweeps weights+AdamW moments—explicitly framed as bounded-window coverage plus `G1–G7` ↔ `ISO/IEC 42001` / `NIST AI RMF` / `EU AI Act` evidentiary crosswalk.
