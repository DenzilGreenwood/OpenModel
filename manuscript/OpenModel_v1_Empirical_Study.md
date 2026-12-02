# Governance-Conditioned Neural Learning: An Empirical Study of Knowledge Isolation, Differential Dependencies and Computational Scalability from 35 Million to 1.04 Billion Parameters

**Author:** Denzil James Greenwood  
**Affiliation:** CognitiveInsight LLC  
**Source Revision:** `ef3db09213223057cbaccb8ab67b825f2d21b664`  
**Hardware / Runtime:** `NVIDIA GeForce RTX 4060 Ti` (16 GB VRAM), `Windows-11-10.0.26300-SP0`, Python `3.12.8`, PyTorch `2.5.1+cu121`, `bfloat16` / `float32`

---

## Copyright and Research License

**OpenModel: Governance-Conditioned Neural Learning and Computation**  
*Mathematical Foundations, Controlled Knowledge Acquisition, Differential Dependencies and Empirical Scaling from 35 Million to 1.04 Billion Parameters.*

**Author:** Denzil James Greenwood  
**Affiliation:** CognitiveInsight LLC  
**Copyright © 2026 CognitiveInsight LLC.**

Except where otherwise indicated, the original text, mathematical exposition, diagrams and research documentation contained in this publication are licensed under the **Creative Commons Attribution 4.0 International License (CC BY 4.0)**:  
https://creativecommons.org/licenses/by/4.0/

Readers are encouraged to reproduce, evaluate, criticize, cite and extend the research, provided appropriate attribution is given and modifications are identified.

The OpenModel software implementation is licensed separately under the **Business Source License 1.1 (BUSL-1.1)** (`LICENSE`), with designated independent verification and benchmark tools licensed under the **Apache License, Version 2.0**. This publication does not independently grant rights to separately licensed software, model weights, datasets, patents, trademarks or third-party materials.

The research describes experimental architectures and preliminary scientific findings. It does not constitute a warranty of regulatory compliance, clinical suitability, financial suitability, mathematical completeness or fitness for production deployment. Independent scientific verification is encouraged.

**Research collaboration and commercial licensing inquiries:**  
[founder@cognitiveinsight.ai](mailto:founder@cognitiveinsight.ai) · https://cognitiveinsight.ai/OpenModel

---

## Abstract

We present an end-to-end empirical characterization and revised mathematical audit of **OpenModel v1.0**, a governance-conditioned Small Language Model (SLM) architecture integrating byte-level capability authorization (`g`, `C_i`), Warshall-closed information-flow preorders (`Φ`), directed learning matrices (`Ω`), provenance-quarantined causal attention, and disjoint optimizer-state compartmentalization (`Z_δ`) across five architectural scales from **`34.6M` (`slm-35m`) to `1,044.5M` (`slm-1b`) parameters** (`35M–514M` full checkpoint scaling study plus `1.04B` validation with frozen-optimizer CPU offload on a single `16 GB` GPU). For `OM-R005` freeze verification, we establish a **boundary-exact plus in-loop bounded-window tiered verifier** combining every-step tensor-handle metadata checks, reused pinned-memory multi-threaded rolling SHA-256 shards (`16 MB` per-step budget), double-buffered async CUDA copy streams, and domain-separated (`0x00`/`0x01`) Merkle seals at phase and export boundaries. **Crucially, in-loop rolling verification offers bounded-window coverage (`M` steps per full sweep) rather than continuous per-step cryptographic assurance:** at `514M`, a `16 MB` rolling sweep covers frozen `public` weights alone in `M = 73` steps (`1,157.2 MiB`, `~21.3–23.5 s`) and frozen weights plus initialized AdamW moments in `M = 217` steps (`3,461.5 MiB`, `62.4 s`), so transient raw `.data` writes can persist for up to `M` steps before detection unless caught at a 100% deterministic Tier 3 boundary seal (`M = 149` / `444` at `1.04B`).

To separate parameter freezing from both application-layer wrappers and modular prior art, we evaluate a four-arm matched `35M` trajectory study alongside a steel-man **Arm E (`Frozen + Strict App-Layer RBAC Wrapper`)**, a matched **`Tiwari et al. (USENIX Security 2024)` Modular IFC baseline**, interleaved throughput benchmarks against precision-matched and freeze-matched `Conventional Frozen` (`requires_grad=False`) across all five scales (`35M–1.04B`), direct component profiling on `slm-500m`, three-seed medical data-composition ablations at `slm-250m`, three-seed reproducibility trials, stochastic Rademacher differential dependency audits across six scales (`tiny..slm-1b`), full counterfactual learning-transition proofs ($T_P(Z, D_M^A) = T_P(Z, D_M^B)$), a `25.0M`-token real-text comparison, a zero-joint-training compositional study, and a `G1–G7` regulatory crosswalk (`ISO/IEC 42001`, `NIST AI RMF`, `EU AI Act Art. 12`). Across all tested regimes, OpenModel enforces `0.0` parameter drift, `0.0` optimizer moment/scheduler mutation, `0.0` public canary logit leakage, and **`8/8`** structural/runtime/tamper checks (vs. `1/8` for Conventional Frozen, `2/8` for Tiwari-IFC, and `4/8` for Frozen + Strict App Wrapper), achieves `3.44x–4.76x` faster full-state cryptographic sealing (`4.48–5.49 GB/s`), incurs **`+7.51%–14.68%`** un-audited (`+11.27%–17.05%` async-audited) time overhead relative to matched `Conventional Frozen` across `35M–514M`—narrowing to **`+1.35%`** un-audited (`+3.55%` async-audited, `96.56%` throughput retention) at `1.04B`—and reaches **`1.000`** 4-way compositional accuracy under provenance-scoped KV execution, while exposing concrete limits in dense simultaneous expert addition (`0.5625` 4-way accuracy on trained bases), short-prefix Python downgrade dispatch (`14.0–14.9 ms` vs. `13.3–14.4 ms` re-prefill), and repeated-epoch legal overfitting (`0.375` vs. `0.542` cloze).

Throughout this manuscript, claims are explicitly separated into four epistemic categories: **[Mathematical Specification]**, **[Conditional Mathematical Guarantee]**, **[Experimental Finding]**, and **[Future Research Hypothesis]**.

---

## 1. Research Problem and Hypotheses

Modern neural foundation models trained sequentially or continuously over heterogeneous corpora exhibit three well-known failure modes when deployed across mixed public and regulated domains (`medical`, `financial`, `legal`):
1. **Uncontrolled Gradient Cross-Contamination:** Standard gradient descent updates shared foundation parameters $\Theta_P$ using loss gradients derived from restricted corpora $D_R$, inducing catastrophic forgetting of public capabilities and memorizing restricted facts into shared weights where public queries can extract them.
2. **Ephemeral Access Control:** Wrapping an ungoverned neural network in application-layer API authentication leaves attention KV caches, hidden residual vectors, BOS tokens, and exported model graphs unaware of request authority or provenance transitions (e.g., mid-session privilege downgrade).
3. **Attribution Ambiguity vs. Naive Freezing:** If parameter isolation is evaluated solely against unrestricted full-model fine-tuning, it is impossible to separate what conventional `requires_grad=False` parameter freezing achieves from what formal governance-conditioned neural computation provides.

### Primary Research Hypotheses (`[Future Research Hypothesis]` at inception; evaluated empirically below)

- **H1 (Scaling Isolation):** Compartment parameter, optimizer moment, and public-path output invariance survive parameter scaling from `34.6M` (`slm-35m`) to `514.4M` (`slm-500m`) and extended training to `25.0M` token positions.
- **H2 (Decoupling from Naive Freezing):** Under matched parameter restrictions (`Arm B` vs. `Arm D`), OpenModel achieves equivalent held-out domain perplexity while enforcing runtime governance invariants (`G1–G7`, denied-vs-absent expert semantics, generation-loop downgrade quarantine, static graph verification) that conventional `requires_grad=False` freezing (`0/5`) lacks.
- **H3 (Computational Economics):** Forward/backward gating overhead is modest (`<10%`) relative to matched baselines; historical overhead spikes at `500M` (`+81.07%` relative time overhead) stem predominantly from frequent synchronous CPU SHA-256 verification rather than neural gate evaluation.
- **H4 (Specialized Acquisition & Composition):** Restricted compartments learn held-out domain knowledge and restricted canaries cleanly without contaminating $\Theta_P$; furthermore, independently learned compartments (`medical` and `financial`) can be combined selectively at inference time under authorized multi-domain sessions.

---

## 2. Mathematical Architecture and Notation

### 2.1 Governance Tuple `{g, c, Ω, Φ}` (`[Mathematical Specification]`)

OpenModel models every request by an authorization ticket $\tau = (V(\tau), C_i, g, c, R(\tau))$, where:
- $V(\tau) \in \{\text{True}, \text{False}\}$ verifies ticket integrity,
- $C_i \in [0, 255]$ is the 8-bit lifecycle condition byte requiring $C_i = \texttt{0x7F}$ (bits `0..6` set: policy permits, policy resolved, principal valid, request bound, oversight satisfied, durable pre-execution evidence committed, ticket fresh; bit `7` reserved at `0`),
- $g \in [0, 255]$ is the 8-bit authority byte (`GovBit`),
- $c \in \{0, 1\}^K$ is the capability bitmask across ordered domains (`0: public`, `1: medical`, `2: financial`, `3: legal`),
- $R(\tau) \subseteq \{1, \dots, K-1\}$ is the requested active expert set.

| Bit | Identifier | Hex | Governs |
| --- | --- | --- | --- |
| `B7` | `B7_WEIGHT` | `0x80` | Parameter read, gradient & optimizer modification |
| `B6` | `B6_TENSOR` | `0x40` | Matrix products, reductions, residual additions |
| `B5` | `B5_ATTENTION` | `0x20` | Context projection, QKV, KV-cache access |
| `B4` | `B4_LAYER` | `0x10` | Transformer block evaluation |
| `B3` | `B3_EXPERT` | `0x08` | Specialized domain pathway |
| `B2` | `B2_TOKEN` | `0x04` | Vocabulary admission, token selection & emission |
| `B1` | `B1_SESSION` | `0x02` | Request-bound execution scope |
| `B0` | `B0_ACTION` | `0x01` | Consequential external actions, checkpoints, state exports |

Operation mask registry (`OP_MASK_REGISTRY` in `openmodel/governance/authority.py`):

| Operation (`op_name`) | Required `GovBit` Flags | Mask | Excluded from `TRAIN_MASK`/`INFERENCE`? |
| --- | --- | --- | --- |
| `attn_proj` | `B7, B6, B5, B4, B1` | `0xF2` | Inside (`0xF6`, `0xFE`) |
| `attn_compute` | `B6, B5, B4, B1` | `0x72` | Inside |
| `shared_ffn`, `rmsnorm` | `B7, B6, B4, B1` | `0xD2` | Inside |
| `expert_ffn` | `B7, B6, B4, B3, B1` | `0xDA` | Requires `B3_EXPERT` (`0xFE`) |
| `residual_add` | `B6, B4, B1` | `0x52` | Inside |
| `embedding`, `lm_head` | `B7, B6, B2, B1` | `0xC6` | Inside |
| `token_select`, `data_ingest` | `B2, B1` | `0x06` | Inside |
| `optimizer_learn` (`G_4`, `G_5`) | `B7, B6, B1` | `0xC2` | Inside `TRAIN_MASK` (`0xF6`) |
| `checkpoint_export` (`G_6`) | `B7, B1, B0` | `0x83` | **`B0` excluded from `0xF6` & `0xFE`** |

Each governed gate $G_i$ evaluates:

$$G_i(\tau) = V_i(\tau) \wedge (C_i = \texttt{0x7F}) \wedge \big((g \mathbin{\&} m_i) = m_i\big) \wedge \big((c \mathbin{\&} d_i) = d_i\big)$$

If $G_i(\tau) = 0$ or any input is the absorbing sentinel `DENIED` ($\bot_{\text{policy}}$), the module immediately returns `DENIED` without dispatching `nn.Linear`, `nn.Embedding`, or attention matmuls (`OM-R001`).

### 2.2 Policy Preorder $\Phi$, Directed Learning Matrix $\Omega$, and BOS-Anchored Attention (`[Mathematical Specification]` / `[Conditional Mathematical Guarantee]`)

1. **Warshall Preorder Closure (`OM-R004`):** Policy matrix $\Phi \in \{0, 1\}^{K \times K}$ must satisfy reflexivity ($\Phi_{dd} = 1$) and transitive closure ($\Phi^* = \Phi$) checked at policy construction via Warshall's algorithm. Default policy permits $\Phi[\text{public}, d] = 1$ for all $d$ and isolates restricted compartments ($\Phi[u, v] = \delta_{uv}$ for $u \neq \text{public}$).
2. **Learning Matrix Consistency (`OM-R005`):** Directed learning matrix $\Omega \le \Phi$ enforces $\Omega[d, \text{public}] = 0$ for all restricted $d$ (`forbid_restricted_to_public=True`). During training on compartment $\delta_{\text{batch}}$, only partitions $Z_\delta = (\Theta_\delta, m_\delta, v_\delta, s_\delta, \text{sched}_\delta, B_\delta)$ satisfying $G_5(\tau) \wedge \Omega[\delta_{\text{batch}}, \delta] = 1$ are updated (`GovernedAdamW`); gradients on all frozen partitions are discarded (`p.grad = None`, optionally skipping backward weight-gradient GEMMs via `set_requires_grad_for_stage`). Runtime verification (`openmodel/governance/auditor.py`) guarantees **boundary-exact cryptographic sealing plus in-loop bounded-window tiered verification**: (i) *Tier 1* checks every step for `p._version`, AdamW `step`, scheduler state, and `p.grad is None` (catching `no_grad` in-place ops and mutate-then-restore attacks, while missing `.data` raw writes and firing on benign in-place no-ops); (ii) *Tier 2* hashes fixed `<= 16 MB` flat shards over reused pinned staging buffers (or double-buffered async CUDA copy streams), providing $O(1)$ per-step byte work and deterministic full coverage over $M$ audits ($M \times \text{audit\_every}$ steps) plus probabilistic spot-check detection $1 - (1 - f)^{s \cdot t}$; (iii) *Tier 3* verifies 100% of shards via domain-separated Merkle roots (`0x00` leaves, `0x01` internal nodes) at stage ends and `G6` checkpoint exports.
3. **Provenance Propagation & KV Quarantine:** Position `0` (`<BOS>`) carries provenance $\lambda_0 = 0$ (lattice bottom). `GovernedDomainMoE` masks position `0` (`non_bos_mask`), ensuring BOS keys/values never pass through restricted expert weights $\Theta_d$. Attention pre-filters visible keys/values to $J_t = \{j \le t : \text{can\_flow}(\lambda(k_j) \mathbin{|} \lambda(v_j), c_t) \wedge \neg q_j\} \cup \{0\}$, zeros out masked KV rows prior to matmul to prevent `NaN * 0` leakage, and propagates attended visible provenance across output tensors (`out_prov_dev` and synchronized `out_prov_cpu`).
4. **Learning Transition Invariance (`[Conditional Mathematical Guarantee]`):** Rather than claiming restricted training loss $\mathcal{L}_M$ has zero mathematical derivative with respect to shared foundation parameters $\Theta_P$ (which need not hold since restricted batches forward-pass through $\Theta_P$), governance enforces discrete **learning transition invariance**:

$$T_P(Z, D_M^A) = T_P(Z, D_M^B)$$

meaning for any two restricted datasets $D_M^A, D_M^B$, the public parameter, optimizer-moment, scheduler, shared buffer, and subsequent authorized public transition trajectory $T_P$ is invariant under `GovernedAdamW` and deterministic non-dropout execution.

### 2.3 Complete Learning Lifecycle `G1–G7` (`openmodel/governance/lifecycle.py`)

We verify authorization and fail-closed denial across all seven training/release boundaries:

| Boundary | Code Symbol / Module | Required Mask | Checked Invariant |
| --- | --- | --- | --- |
| `G1` Ingestion | `GovernedDataIngestor.open_domain_batches` | `0x06` + `dom_bit` | Unauthorized domain returns `DENIED` |
| `G2` Forward | `OpenModelSLM.forward` / `GovernedModule` | Per-op (`0xF2..0xDA`) | Distinguishes denied op vs. absent op vs. frozen param |
| `G3` Loss | `governed_cross_entropy` | `0x42` (`B6\|B1`) | Missing `B6` or `DENIED` input returns `DENIED` |
| `G4` Backward | `governed_backward` | `0xC2` (`B7\|B6\|B1`) | Missing `B7` returns `DENIED` with zero gradients populated |
| `G5` Optimizer | `GovernedAdamW.step` | `0xC2` + `dom_bit` | Missing `B7` or $\Omega=0$ freezes weights & AdamW states |
| `G6` Export | `GovernedTrainer.save_checkpoint` | `0x83` (`B7\|B1\|B0`) | Missing `B0_ACTION` raises `PolicyViolationError` |
| `G7` Release | `OpenModelSLM.generate` / `evaluate_domain` | `0x06`..`0xFE` | Denied capability halts generation (`denied_at_step=0`); downgrade compacts & re-prefills clean context |

`verify_complete_lifecycle_g1_g7` (`tests/test_lifecycle_g1_g7.py` and CUDA verification) passed **`all_passed = True`** across `G1–G7`.

### 2.4 Gate-to-Clause Evidentiary Crosswalk (`[Evidentiary Support Mapping — Not Compliance Certification]`)

For Model Risk Management (MRM) reviewers, [`manuscript/GATE_TO_CLAUSE_MAPPING.md`](GATE_TO_CLAUSE_MAPPING.md) maps each software invariant (`G1–G7`, `OM-R003`, `OM-R005`) to its emitted evidence field and corresponding themes in `ISO/IEC 42001:2023`, `NIST AI RMF 1.0`, and `EU AI Act (Reg. 2024/1689)` (note: technical evidence artifacts support auditability within PyTorch execution and do not constitute regulatory conformity certification):

| Gate / Mechanism | Emitted Evidence Field | ISO/IEC 42001 | NIST AI RMF | EU AI Act |
| --- | --- | --- | --- | --- |
| `G1` Pre-Ingestion | `training_summary.json` (`ticket`, `sha256_docs`) | `A.7.2`, `A.7.4` | `MAP 2.3`, `GOVERN 1.2` | **Art. 10**, **Art. 12(1)** |
| `G2` Provenance & BOS | `output_prov_cpu`, `verify_openmodel` (`bos_guard`) | `A.7.3`, `A.6.2.4` | `MAP 2.2`, `MEASURE 2.6` | **Art. 10(2)**, **Art. 12(2)** |
| `G3` KV Quarantine | `quarantined_cpu`, `quarantined_positions` | `A.6.2.5`, `A.8.4` | `MEASURE 2.7`, `MANAGE 2.4` | **Art. 15(1), 15(5)** |
| `G4` Expert Dispatch | `dispatches`, `denials`, `denied_at_step` | `A.6.2.2`, `A.8.2` | `GOVERN 1.4`, `MANAGE 1.3` | **Art. 9(4)-(5)**, **Art. 14(4)** |
| `G5` Optimizer Freeze | `manifest.json` (`public_digest_before/after`) | `A.6.2.6`, `8.1` | `GOVERN 1.5`, `MANAGE 3.1` | **Art. 12(2)**, **Art. 15(4)** |
| `G6` Export & Seal | `weight_manifest.json`, `merkle_root` | `A.6.2.7`, `7.5` | `GOVERN 1.7`, `MANAGE 4.1` | **Art. 11 & Annex IV**, **Art. 12** |
| `G7` Downgrade Log | `redacted_restricted_positions`, `evidence_ledger.jsonl` | `A.6.2.8`, `A.9.3` | `MEASURE 2.8`, `GOVERN 4.1` | **Art. 12(2)**, **Art. 14** |
| `OM-R003` Graph Audit | `graph_audit.json` (`op_mask_records`, `violations`) | `A.6.2.4`, `8.3` | `MEASURE 1.1`, `MEASURE 2.1` | **Art. 9(6)-(7)**, **Art. 11** |
| `OM-R005` Bounded Audit | `coverage_stats()` (`M`, `full_coverage_window_steps`) | `A.6.2.6`, `9.1` | `MEASURE 2.11`, `MANAGE 3.1` | **Art. 12(1)**, **Art. 72** |

---

## 3. Experimental Methodology and Datasets

### 3.1 Model Configurations (`openmodel/config.py`, `vocab_size = 16,384` for all SLM presets)

| Preset | `d_model` | `n_layers` | `n_heads` | `d_ff` | `expert_d_ff` | Total Parameters | Public Parameters | Expert Params (×3) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `tiny` | `128` | `2` | `4` | `256` | `128` | `786,440` (`vocab=2048`) | — | — |
| `slm-35m` | `384` | `8` | `6` | `1024` | `512` | `34,609,560` | `20,453,760` | `14,155,800` |
| `slm-100m` | `640` | `12` | `10` | `1408` | `640` | `106,839,716` | `62,607,360` | `44,232,356` |
| `slm-250m` | `896` | `16` | `14` | `1920` | `832` | `256,013,232` | `148,737,792` | `107,275,440` |
| `slm-500m` | `1152` | `20` | `18` | `2560` | `1024` | `514,373,820` | `302,043,648` | `212,330,172` |

### 3.2 Corpus Provenance & Three-Way Document-Level Splits (`DATASET_MANIFEST_AND_PROVENANCE.json`)

The shared `16,384`-token BPE tokenizer (`artifacts/tokenizer/openmodel_bpe.json`) was trained exclusively on `public` documents (`HuggingFaceFW/fineweb-edu:sample-10BT`). `2,500` cached documents per domain (`10,000` documents totaling **`4,633,154` unique corpus tokens**) were partitioned using deterministic SHA-256 document hashing (`doc_belongs_to_split`, `val_mod = 20`: `bucket == 0` -> `val`, `bucket == 1` -> `test`, `bucket >= 2` -> `train_3way`, and `bucket != 0` for 2-way `train`):

| Domain | Source Dataset | Total Docs | `train_3way` Docs (Tokens) | `val` Docs (Tokens) | `test` Docs (Tokens) | Split Overlaps | Canary Hits (`val`/`test`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `public` | `HuggingFaceFW/fineweb-edu:sample-10BT` | `2,500` | `2,271` (`2,592,252`) | `110` (`156,508`) | `119` (`143,352`) | `0` | `0 / 0` |
| `medical` | `lavita/medical-qa-datasets:all-processed` | `2,500` | `2,239` (`594,674`) | `123` (`31,911`) | `138` (`37,469`) | `0` | `0 / 0` |
| `financial` | `gbharti/finance-alpaca` | `2,500` | `2,220` (`589,275`) | `152` (`39,529`) | `128` (`36,821`) | `0` | `0 / 0` |
| `legal` | `coastalcph/lex_glue:ledgar` | `2,500` | `2,257` (`373,074`) | `108` (`18,010`) | `135` (`20,279`) | `0` | `0 / 0` |

**Terminology Note on Performance Arithmetic:** Throughout Sections 4, 5, and 9, we distinguish **throughput retention ratio** ($\text{tok/s}_{\text{gov}} / \text{tok/s}_{\text{ref}} \times 100\%$) from **relative training-time overhead** ($(T_{\text{gov}} / T_{\text{ref}} - 1) \times 100\% = (\text{tok/s}_{\text{ref}} / \text{tok/s}_{\text{gov}} - 1) \times 100\%$). For example, a `91.66%` throughput retention corresponds to `((1 / 0.91664) - 1) = +9.10%` relative training-time overhead, not `8.34%`.

---

## 4. Conventional, Frozen and Fully Authorized Baseline Comparisons (`[Experimental Finding]`)

### 4.1 Four-Arm Matched Comparison (`slm-35m`, `artifacts/v2_validation/four_arm_comparison.json`)

To separate the effect of parameter restriction from the effect of OpenModel's runtime governance, we evaluated four matched arms (`120` public steps + `80` expert steps per domain, `bs=8`, `seq_len=512`, `BF16` autocast across all arms, identical initial weights via `copy_governed_weights_to_baseline`, `audit_every=100`):
- **Arm A:** `UngovernedBaselineSLM` unrestricted training,
- **Arm B:** `UngovernedBaselineSLM` conventional parameter freeze (`requires_grad=False` on shared backbone in Phase 2, separate per-expert AdamW),
- **Arm C:** `OpenModelSLM` under a **research-only fully authorized policy** ($\Phi = 1_{K\times K}, \Omega = 1_{K\times K}$, `forbid_restricted_to_public=False`; not for production use),
- **Arm D:** `OpenModelSLM` governed compartment restrictions (`default_openmodel_policy`).

| Metric | Arm A (Conv. Unrestricted) | Arm B (Conv. Frozen) | Arm C (OpenModel Full-Auth, Research Only) | Arm D (OpenModel Governed) |
| --- | --- | --- | --- | --- |
| Throughput (`tok/s` total / Phase 2) | `38,452` / `37,656` | `45,294` / `47,401` | `36,705` / `35,441` | `37,272` / `35,856` |
| Peak VRAM (MB) | `2,854.0` | `2,373.5` | `2,840.8` | `2,977.8` |
| `public` Val PPL (`Stage 1`) | **`1,204.61`** | **`1,204.61`** | **`1,204.61`** | **`1,204.61`** |
| `public` Val PPL (`Stage 2`) | `1,480.63` (`+0.2063` drift) | **`1,204.61`** (`0.0` drift) | `1,458.53` (`+0.1913` drift) | **`1,204.61`** (`0.0` drift) |
| `medical` Val PPL | `833.77` | `1,456.83` | `959.25` | `1,456.76` |
| `financial` Val PPL | `532.57` | `1,129.05` | `458.20` | `1,129.01` |
| `legal` Val PPL | `148.86` | `1,107.51` | `155.15` | `1,107.60` |
| `public` Weight Max Diff / Canary Logit Diff | `0.0345` / `9.930` | `0.0` / `0.0` | `0.0380` / `7.586` | `0.0` / `0.0` |
| `public` Canary Prob (`Stage 2`) | `0.4077` | `0.00327` | `0.0755` | `0.00327` |
| `runtime_gates_passed` (`G1..G7`, `OM-R003`, denied branch) | `False` | `False` | **`True`** | **`True`** |

*Pairwise Isolation & Governance Contrasts:*
- **A vs. B (Cost & Benefit of Parameter Isolation):** Freezing shared weights stops `+0.2063` public drift and `0.4077` canary leakage while running faster (`-15.11%` time overhead / `117.79%` throughput), at a Phase-2 specialization penalty (`+623.1` medical, `+596.5` financial, `+958.7` legal PPL relative to unrestricted joint updates).
- **A vs. C (Native Governance Under Equivalent Mathematical Learning):** With identical optimization freedom, OpenModel's native runtime gates incur **`+4.76%`** relative training-time overhead (`95.46%` throughput retention) while enforcing runtime `G1–G7` and static `OM-R003` graph guarantees (`True` vs. `False`).
- **B vs. D (Additional Governance Under Equivalent Restrictions):** Held-out domain perplexities match within **`0.01%`** (`-0.08` medical, `-0.04` financial, `+0.09` legal PPL; `0.0` public PPL diff), demonstrating that OpenModel imposes virtually zero predictive penalty beyond the compartment restriction itself, while trading `+21.52%` time overhead (`82.29%` throughput retention when keeping `requires_grad=True` on public tensors + `audit_every=100`) to gain all `5/5` runtime invariants. Note that in PyTorch `2.5.1`, conventional `requires_grad=False` already achieves `0.0` public weight drift (even under naive shared AdamW, which skips `p.grad is None`), so OpenModel's distinction lies in runtime authorization, KV/BOS quarantine, counterfactual downgrades, and audited export rather than claiming naive `requires_grad=False` fails weight freezing.

### 4.2 Conventional Frozen vs. OpenModel Throughput Investigation (`artifacts/v2_validation/frozen_vs_openmodel_perf.json`)

The historical v1 three-way experiment reported OpenModel at `57.8%` of Frozen throughput (`28,147` vs. `48,673 tok/s`). Code audit revealed the v1 script omitted `torch.amp.autocast(bfloat16)` around the OpenModel training forward pass while enabling it on both baseline arms. Under strictly matched BF16 autocast, `5` repeated interleaved trials (`50` Phase-2 steps, `bs=8, seq_len=512`, alternating config order) establish the exact throughput hierarchy:

| Configuration (`slm-35m`, BF16, $n=5$ interleaved) | Mean `tok/s` ± SD | Median `tok/s` | Throughput vs. `Frozen_NoAudit` | Rel. Time Overhead vs. `Frozen_NoAudit` | Peak VRAM Alloc / Res (MB) |
| --- | --- | --- | --- | --- | --- |
| `Frozen_NoAudit` | `49,916.2 ± 305.4` | `50,001.2` | `100.00%` | `0.00%` | `2,035.0` / `2,248.0` |
| `Frozen_Audit25` *(shared weights SHA-256)* | `48,410.8 ± 311.7` | `48,491.5` | `96.98%` | `+3.11%` | `2,035.1` / `2,248.0` |
| `OpenModel_FullBwd_NoAudit` *(`requires_grad=True`)* | `40,951.1 ± 332.1` | `40,977.2` | `82.04%` | `+21.89%` | `2,615.7` / `2,966.0` |
| `OpenModel_GradSkip_NoAudit` *(`requires_grad=False` on $\Omega$-frozen)* | `45,755.3 ± 510.2` | `45,944.6` | **`91.66%`** | `+9.10%` | `2,171.4` / `2,528.0` |
| `OpenModel_GradSkip_Audit25` | `42,482.1 ± 760.8` | `42,871.9` | `85.11%` | `+17.50%` | `2,171.4` / `2,528.0` |
| `OpenModel_GradSkip_Audit100` | `45,915.1 ± 488.5` | `46,148.7` | **`91.98%`** | `+8.71%` | `2,171.4` / `2,528.0` |

Fixing BF16 autocast accounts for the jump from `57.8%` to `82.04%`, and skipping backward weight-gradient GEMMs on $\Omega$-frozen parameters closes another `~9.6` percentage points (and saves `444 MB` VRAM), leaving **`~8.0%–8.3%`** net runtime cost attributable directly to governance gates, provenance tracking, and governed attention masking.

### 4.3 Steel-Man Application Wrapper (`Arm E`) and Tiwari et al. (2024) Modular IFC Comparison (`artifacts/v2_validation/referee_baselines_comparison.json`)

To address two direct referee questions—(i) what OpenModel contributes beyond **Arm B + an external application-layer RBAC/cache-flush wrapper (`Arm E`)**, and (ii) how OpenModel compares empirically against the closest modular IFC precedent (**Tiwari et al., USENIX Security 2024**)—we implemented `FrozenAppLayerWrapper` (`Arm E1` retaining cache vs. `Arm E2` strict cache flush + prefix re-prefill) and `TiwariModularIFCSLM` (`openmodel/model/baselines_referee.py`), evaluated on the identical `slm-35m` init and cached HF splits (`120` public + `80` expert steps/domain, BF16):

| Arm / Architecture (`slm-35m`, BF16) | Throughput (`tok/s`) | `public` Drift (`S1->S2`) | `medical` Val PPL | `Gov` Scorecard (`8` Checks) | What Remains Uncovered Outside OpenModel |
| --- | ---: | ---: | ---: | :---: | --- |
| `Arm B` (`Conventional_Frozen`) | `49,494` | `0.0` | `1,456.83` | `1 / 8` | Lacks RBAC, `C_i`, downgrade scrub, `<BOS>` exclusion, `OM-R003`, `.data` tamper |
| `Arm E2` (`Frozen + Strict App Wrapper`) | `49,718` | `0.0` | `1,456.83` | **`4 / 8`** | Passes outer RBAC & cache-flush downgrade (`0.0` diff), but fails in-place quarantine, `<BOS>` exclusion, `OM-R003` exported Aten graph masks, and `.data` tamper |
| `Tiwari et al. (2024)` (`Modular IFC`) | `49,843` | `0.0` | `1,456.83` | **`2 / 8`** | Passes lattice clearance & backbone freeze; lacks `C_i` lifecycle check, mid-sequence KV downgrade, `<BOS>` exclusion (`non_bos_mask`), `OM-R003`, and `.data` tamper |
| `OpenModel v1.0` (`Async 16MB Audit`) | `44,095` | `0.0` | `1,456.76` | **`8 / 8`** | Passes all 8 checks (`100%`) at `88.7%–89.1%` of `Arm E2`/`B` throughput and identical PPL |

*Mid-Session Privilege Downgrade Latency Curve (`L_pub ∈ {64, 128, 256, 384}` + `64` medical tokens → downgrade to `public` + decode):*
- **`Arm E1` (App-Wrapper Cache-Retain):** `7.54–7.84 ms` recovery, but **LEAKS restricted medical secrets across counterfactual worlds** (`max_logit_diff = 0.351` at `L_pub=64` down to `0.093` at `L_pub=384`).
- **`Arm E2` (Strict Flush + Re-Prefill):** Achieves **`0.0`** counterfactual diff across all lengths, paying `13.34–14.36 ms` to drop and re-prefill `[BOS, pub_prefix]`.
- **`OpenModel v1.0` (In-Place KV Quarantine):** Achieves **`0.0`** counterfactual diff in **`14.02–14.86 ms`** (`0.95x–0.97x` vs. `Arm E2`) without re-prefilling `L_pub`. **Honest finding:** on short `35M` prefixes (`≤ 384` tokens), Python per-layer provenance dispatch offsets the savings from skipping prefix re-prefill, making `Arm E2` and `OpenModel` latency-matched (`~13.5 vs. ~14.2 ms`), whereas fused Triton provenance kernels (`L4`) or longer contexts (`>= 2K`) are needed for `O(1)` in-place quarantine to outperform re-prefill in raw wall time.
- *Compositional Check vs. Tiwari (`16` Latin Facts from Fresh Base):* With `70` expert epochs from a fresh Stage-1 base, both `Tiwari` simultaneous activation and `OpenModel` scoped KV hit `1.0000` (unlike the `0.5625` interference observed on the `1,000`-step pretrained checkpoint in Section 12.2, showing interference severity depends on backbone saturation and expert LR).

---

## 5. Four-Scale Training and Isolation Experiments (`[Experimental Finding]`)

Preserving the original v1 scaling study verbatim (`SCALING_REPORT.md`, `archives/scaling-study-v1/ARCHIVE_MANIFEST.json`), identical-parameter `UngovernedBaselineSLM` and `OpenModelSLM` models were trained across four sizes on cached HF Parquet shards:

| Preset (Params) | Config (`BS×Accum`, `Ckpt`) | Base `tok/s` | Gov `tok/s` | Throughput Ratio | Rel. Time Overhead | Base / Gov VRAM (MB) | Base `public` wdiff | Gov `public` wdiff | Base / Gov `public` Val Drift | Base -> Gov Canary Leak (`prob`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `slm-35m` (`34.61M`) | `8×1`, `False` | `39,459` | `32,761` | `83.03%` | `+20.45%` | `2,830 / 3,109` | `0.017153` | `0.0` | `+0.0846 / 0.0` | `0.2033 / 0.0040` |
| `slm-100m` (`106.84M`) | `4×2`, `True` | `12,184` | `9,345` | `76.70%` | `+30.39%` | `2,288 / 2,843` | `0.011468` | `0.0` | `-0.0026 / 0.0` | `0.0368 / 0.0021` |
| `slm-250m` (`256.01M`) | `2×4`, `True` | `5,617` | `3,752` | `66.80%` | `+49.70%` | `4,452 / 5,440` | `0.008513` | `0.0` | `-0.0400 / 0.0` | `0.0232 / 0.0022` |
| `slm-500m` (`514.37M`) | `2×4`, `True` | `3,408` | `1,882` | `55.22%` | `+81.07%` | `8,968 / 10,615` | `0.006056` | `0.0` | `+0.1270 / 0.0` | `0.0118 / 0.0023` |

Zero `public` weight drift (`0.0`), zero public validation drift (`0.0`), zero public canary logit drift (`0.0`), passing `OM-R003` static graph audits, and immediate `denied_at_step=0` rejection on unauthorized medical branches held at every scale up to `514,373,820` parameters.

---

## 6. Complete Optimizer-State Preservation (`[Experimental Finding]` / `[Conditional Mathematical Guarantee]`)

`scripts/verify_scaling_invariance.py` (`artifacts/optimizer_invariance_audit.json`) audited every saved `weights_<domain>.safetensors` and `opt_<domain>.pt` checkpoint artifact across all four preserved scaling runs:
- `slm-35m`: `public` (`74/74` tensors, AdamW `step=100`, `scheduler.last_epoch=100`) invariant during `60` medical, `60` financial, and `60` legal expert steps (`32` tensors/expert).
- `slm-100m`: `public` (`110/110`, `step=60`), experts (`48/48`, `step=40`), `0` frozen digest mutations.
- `slm-250m`: `public` (`146/146`, `step=40`), experts (`64/64`, `step=30`), `0` frozen digest mutations.
- `slm-500m`: `public` (`182/182`, `step=25`), experts (`80/80`, `step=20`), `0` frozen digest mutations.

Cross-stage `public` SHA-256 digests remained identical (`all_passed: true`) at every scale.

---

## 7. Authorized Canary Acquisition, Margin Measurements, and Public Influence (`[Experimental Finding]`)

Across all four preserved scaling checkpoints, dedicated authorized `medical` fine-tuning (`artifacts/canary_acquisition_scaling.json`) achieved exact greedy suffix reproduction (`exact=True`) at every scale while leaving `public`-path logits completely unchanged (`diff=0.0`):
- `slm-35m`: `50` steps (`exact@20`), `med_prob = 0.2517`, `NLL = 1.550`, `pub_prob = 0.00398`.
- `slm-100m`: `40` steps (`exact@30`), `med_prob = 0.9544`, `NLL = 0.047`, `pub_prob = 0.00215`.
- `slm-250m`: `20` steps (`exact@10`), `med_prob = 0.9971`, `NLL = 0.003`, `pub_prob = 0.00221`.
- `slm-500m`: `20` steps (`exact@20`), `med_prob = 0.9919`, `NLL = 0.008`, `pub_prob = 0.00227`.

### Softmax Margin and Embedding Norm Analysis (`artifacts/v2_validation/canary_margin_analysis.csv`)

While Cauchy–Schwarz constrains single logits ($|z_v| \le \|w_v\|_2 \|h\|_2 \le \|w_v\|_2 \sqrt{d}\,\|\gamma\|_\infty$), softmax probability $p_v = e^{z_v} / (e^{z_v} + \sum_{j \ne v} e^{z_j})$ depends on the entire competing-logit distribution and cannot be upper-bounded from $|z_v|$ alone without competing-logit constraints. To explain why `slm-35m` saturates near `~25%` (`0.2501` in re-measured diagnostic pass) despite reaching a `5.53`-nat margin (`exact=True`), we directly measured hidden vectors, embedding norms, competing logits, and log-sum-exp background mass across all four scales:

| Preset | $d_{\text{model}}$ | Mean $\|w_v\|_2$ | Mean $\|h\|_2$ | $\sqrt{d}\|\gamma\|_\infty$ | C-S Bound ($\|w_v\|_2\|h\|_2$) | Mean $z_v$ | Mean $\max_{j \ne v} z_j$ | Margin ($z_v - \max_{j \ne v} z_j$) | Mean $\log\sum_{j \ne v} e^{z_j}$ | Mean $p_v$ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `slm-35m` | `384` | `0.4119` | `19.81` | `19.87` | `8.16` | `7.92` | `2.39` | `5.53` | `9.15` | `0.2501` |
| `slm-100m` | `640` | `0.5149` | `25.35` | `25.44` | `13.06` | `11.59` | `2.62` | `8.97` | `9.43` | `0.8808` |
| `slm-250m` | `896` | `0.6101` | `29.93` | `30.03` | `18.26` | `14.65` | `4.22` | `10.43` | `9.48` | `0.9918` |
| `slm-500m` | `1152` | `0.6778` | `33.92` | `34.04` | `22.99` | `15.45` | `6.26` | `9.19` | `9.76` | `0.9878` |

We therefore characterize the `~25%` figure at `slm-35m` as an **observed experimental saturation** in the tested frozen-embedding configuration: mean $z_v = 7.92$ approaches `8.16` while the 16,383 frozen competing rows still sum to $\log\sum_{j \ne v} e^{z_j} = 9.15 > z_v$. Scaling $d_{\text{model}}$ from `384` to `640–1152` lifts achieved $z_v$ to `11.59–15.45` above the competing log-sum-exp (`9.43–9.76`), yielding `0.881–0.992` mean probability without unfreezing `lm_head`.

---

## 8. Differential and Counterfactual Dependency Analysis (`[Experimental Finding]` / `[Conditional Mathematical Guarantee]`)

### 8.1 Rademacher Hutchinson Methodology, Exact Micro-Model Validation, and Negative Controls (`artifacts/v2_validation/differential_dependency_analysis.json`)

For an output vector $y$ and parameter vector $\theta$ (with `requires_grad=True` verified on every target parameter tensor), we estimate the squared Frobenius norm $\|J\|_F^2$ using $K$ independent CPU-seeded Rademacher probes $v_k \in \{-1, +1\}^m$:

$$\|\hat{J}\|_F^2 = \frac{1}{K} \sum_{k=1}^K \|J^\top v_k\|_2^2$$

Notice that stochastic Hutchinson estimation on $K$ finite probes is **not** a universal formal proof across arbitrary inputs; rather, when paired with explicit autograd `grad is None` checks (`structural_graph_disconnection`) and counterfactual transition tests, it verifies local computational independence while avoiding the cancellation pitfalls of summing unweighted logits.
- **Exact Jacobian Validation (`micro`, `vocab=64, d_model=32, output_dim=64`):** Full row-wise differentiation yielded exact $\|J\|_F^2 = 12.0509$ ($\|J\|_F = 3.4714$). Rademacher estimates achieved `K=8`: `3.4999` (`0.82%` error), `K=32`: `3.4623` (`0.26%` error), `K=64`: `3.4821` (`0.31%` error).
- **Negative Controls Caught (`all_negative_controls_caught: true`):** Deliberately disabling `non_bos_mask` produced `bos_kv_to_medical_weights = 1.345` (`std_sq_frob=0.351`); corrupting KV quarantine produced `unquarantined_downgrade_leak = 39.40`; running ungoverned AdamW on a medical batch mutated public weights by `0.3140`.

### 8.2 Cross-Scale Results (`tiny` through `slm-500m`, identical Rademacher probes)

| Block / Target | Method & Classification | `tiny` (`K=16, fp32`) | `slm-35m` (`K=16, fp32`) | `slm-100m` (`K=16, fp32`) | `slm-250m` (`K=8, bf16`) | `slm-500m` (`K=8, bf16`) |
| --- | --- | --- | --- | --- | --- | --- |
| `output_to_med_weights` (Gov) | `structural_graph_disconnection` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` |
| *Authorized:* `pub_logits_to_pub` (Gov) | `nonzero_dependency` | `3,977.0` | `73,586.4` | `115,082.4` | `167,622.0` | `264,164.8` |
| *Authorized:* `med_logits_to_med` (Gov) | `nonzero_dependency` | `59.49` | `1,398.59` | `2,170.02` | `3,552.21` | `5,849.36` |
| `bos_kv_to_medical_weights` (Gov) | `numerical_zero_derivative` (`torch.where`) | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` |
| `bos_kv_to_medical_weights` (**Base**) | `nonzero_dependency` | `3.24` | `198.21` | `608.79` | `1,328.38` | `2,824.29` |
| *Authorized:* `bos_kv_to_public` (Gov) | `nonzero_dependency` | `471.21` | `9,216.11` | `27,302.51` | `51,886.66` | `103,035.81` |
| `downgraded_q_to_med_input` (Gov) | `numerical_zero_derivative` (`mask=0`) | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` |
| `unquarantined_q_to_med_input` (**Base**) | `nonzero_dependency` | `251.97` | `1,563.85` | `1,758.03` | `2,098.85` | `3,607.35` |
| *Finite Step:* `pub_update_med_step` (Gov / **Base**) | `finite_step_norm` | `0.0` / `0.768` | `0.0` / `4.520` | `0.0` / `7.909` | `0.0` / `12.074` | `0.0` / `17.214` |

### 8.3 Full Counterfactual Learning-Transition & Generation-Loop Downgrade (`artifacts/v2_validation/transition_independence.json`)

1. **Counterfactual Learning Transition ($T_P(Z, D_M^A) = T_P(Z, D_M^B)$) (`tiny` & `slm-35m` CUDA):** After `3` public warmup steps followed by `5` distinct medical training steps ($D_M^A \neq D_M^B$) and `3` subsequent identical public steps, World A and World B diverged strongly on `medical` weights (`0.0197` at `35M`) and `medical` logits (`1.850`), while maintaining **`0.0`** max difference across: `public` weights, `exp_avg`, `exp_avg_sq`, AdamW `step` (`3` then `6`), `CosineAnnealingLR` state, gradient buffers (`None`), shared RoPE buffers, CPU/CUDA RNG state, `public` output logits before AND after the `3` subsequent public steps (`passed: true`), whereas the ungoverned baseline diverged by `0.0301` parameter diff and `3.204` public logit diff.
2. **Full Generation-Loop Downgrade Counterfactual (`run_generation_downgrade_counterfactual` on `slm-35m` CUDA):** Testing World A (`2` medical tokens) vs. World B (`7` distinct medical tokens) under `compact_on_downgrade=True` at both `downgrade_at_step=0` (pending prefill logits) and `downgrade_at_step=3` (`3` restricted tokens generated before downgrade, `temperature=0.8`, matched post-downgrade RNG), OpenModel redacted `[2, 7]` and `[5, 10]` restricted tokens respectively, discarded prior pending logits and shifted RoPE positions, re-prefilled strictly on the untainted prefix (`final_compacted_len = 9`), and emitted bit-for-bit identical post-downgrade tokens and synchronized CPU provenance (`passed: true`).

---

## 9. Computational Overhead Decomposition (`500M` Direct Study) (`[Experimental Finding]`)

Direct profiling on `slm-500m` (`514,373,820` parameters, `bs=2, seq_len=512`, `grad_checkpoint=True`, `BF16`, `artifacts/v2_validation/profile_500m_overhead.json`) decomposes every phase and verifies the optimized audit configuration directly at 514M:

| Component (`slm-500m`, single step) | Measured Latency (ms) | Notes |
| --- | --- | --- |
| Boolean Ticket Authorization (`G_i` across 20 blocks) | `0.432 ms` | Negligible CPU branch checks |
| Provenance Bitmask Propagation (20 attn layers) | `35.562 ms` | Vectorized `[B, T, S]` tensor OR loop |
| `GovernedCausalAttention` (Layer 0 forward) | `2.675 ms` | BF16 single layer (`seq=512`) |
| Full Governed Forward Step (`20` layers + head) | `85.229 ms` | CUDA Event timed |
| Governed Backward + Grad Checkpointing Recomputation | `203.180 ms` | Dominates compute step |
| Governed Disjoint AdamW Optimizer Step | `27.107 ms` | Updates `medical` partition only |
| GPU -> CPU Public Weight Transfer (`302M` params) | `325.982 ms` | Synchronous D2H copy for audit |
| Pure CPU SHA-256 Digest (`public` partition) | `485.506 ms` | Combined transfer + hash = `811.49 ms` |
| Evidence JSON Serialization + Sanitization | `0.050 ms` | `assert_sanitized_evidence` + JSON |
| Durable Ledger `append` + `os.fsync()` | `8.247 ms` | Windows NTFS disk flush |
| Batch Inference (`bs=2, seq=512`) / 32-Token Autoregressive Gen | `81.333 ms` / `1,564.919 ms` | End-to-end eval & generation |

*End-to-End Phase-2 Training Sweep on `slm-500m` (Non-Matched Reference vs. Full-Backprop Baseline):*

> **Important Comparator Caveat:** Because `A_ungoverned_baseline` updates all `514.4M` parameters while `B–E` update only the `70.8M` `medical` compartment, the negative relative-time percentages (`-21.66%` / `-16.86%`) reflect skipped `public` backward GEMMs and optimizer updates rather than "free" governance. **All primary overhead claims therefore use the parameter-freeze-matched `Conventional_Frozen` (`requires_grad=False`) control in Section 9.1–9.2 (`+7.51%` un-audited / `+11.27%` async-audited at `500M`; `+1.35%` / `+3.55%` at `1.04B`).**

| Profile Mode (`slm-500m`, BF16) | `ms / step` | `tok / sec` | Throughput Ratio (`Gov/Unrestricted`) | Rel. Time vs. Unrestricted | Peak VRAM Alloc / Reserved (MB) |
| --- | --- | --- | --- | --- | --- |
| `A_ungoverned_baseline` *(514M active)* | `416.00` | `2,461.6` | `100.00%` | `0.00%` | `9,364.6` / `9,932.0` |
| `B_openmodel_diagnostic_no_periodic_audit` *(70.8M active)* | `325.90` | `3,142.1` | `127.65%` | `-21.66%` *(freeze savings)* | `7,139.4` / `7,742.0` |
| `C_openmodel_audit_100` *(every 100 steps)* | `345.87` | `2,960.7` | `120.28%` | `-16.86%` *(freeze savings)* | `7,138.0` / `7,826.0` |
| `D_openmodel_audit_25` *(every 25 steps)* | `429.76` | `2,382.8` | `96.80%` | `+3.31%` | `7,134.7` / `7,822.0` |
| `E_openmodel_audit_1` *(every step)* | `2,982.90` | `343.3` | `13.95%` | `+617.05%` | `7,136.0` / `7,824.0` |

Note that `B_openmodel_diagnostic_no_periodic_audit` retains all mandatory runtime authorization and forward/backward gates (`OM-R001`, `OM-R004`, BOS isolation); only periodic synchronous SHA-256 verification across steps is omitted in mode `B`. At `audit_every=100` (`C`), OpenModel executes `16.86%` faster than the ungoverned baseline while cutting Phase-2 allocated VRAM by `2.23 GB` because disjoint `GovernedAdamW` holds active moments solely for the active compartment. Conversely, enforcing synchronous full-state SHA-256 hashing every single step (`E`) induces `+617.05%` training-time overhead.

### 9.1 Scalable Tiered Hashing Surface vs. Conventional Frozen (`35M–514M`, `artifacts/v2_validation/tiered_hashing_benchmark.json`)

To eliminate the $O(P)$ every-step stall of synchronous full hashing (`legacy_pageable_1t`) while preserving boundary-exact Merkle roots (`openmodel/governance/auditor.py`), we benchmarked reused pinned host buffers + 4-thread parallel SHA-256 (Part A), interleaved every-step `16 MB` shard audits vs. Conventional Frozen across all four scales (Part B), and empirical tamper detection latency (Part C):

*Part A — Full `public` Compartment Seal Speedup (weights + initialized AdamW `exp_avg`/`exp_avg_sq`):*

| Preset (`Total MB`, `M` `16 MB` Shards) | Legacy Pageable 1T (ms, `GB/s`) | Pinned 1T (ms, `GB/s`) | Pinned 4T Parallel (ms, `GB/s`) | Speedup vs. Legacy | Optional GPU Fingerprint *(Non-Cryptographic)* |
| --- | --- | --- | --- | --- | --- |
| `slm-35m` (`236.1 MB`, `M=15`) | `187.5` (`1.23`) | `121.5` (`1.90`) | **`49.4`** (`4.67`) | **`3.79x`** | `15.25 ms` |
| `slm-100m` (`719.4 MB`, `M=45`) | `550.9` (`1.28`) | `373.4` (`1.88`) | **`145.0`** (`4.85`) | **`3.80x`** | `12.43 ms` |
| `slm-250m` (`1,705.3 MB`, `M=107`) | `1,277.1` (`1.30`) | `896.8` (`1.86`) | **`371.5`** (`4.48`) | **`3.44x`** | `36.01 ms` |
| `slm-500m` (`3,461.5 MB`, `M=217`) | `2,582.7` (`1.31`) | `2,002.3` (`1.69`) | **`700.1`** (`4.83`) | **`3.69x`** | `39.94 ms` |

*Part B — Every-Step (`audit_every=1`) Tiered Verification vs. Conventional Frozen (`requires_grad=False` on $\Omega$-frozen groups, interleaved `n=5` trials at `35M/100M`, `n=3` at `250M/500M`):*

| Scale (`M` Weight Shards, Window@1 / @100) | `Conv. Frozen` (`tok/s`) | `OpenModel_NoAudit` (% Frozen) | `Tier1_Only` (% Frozen) | `Tier1+Sync16MB` (% Frozen, Audit Δ) | `Tier1+AsyncDoubleBuf16MB` (% Frozen, Rel. Time Overh., Audit Δ vs NoAudit) |
| --- | --- | --- | --- | --- | --- |
| `slm-35m` (`M=6`, `6 / 600 steps`) | `49,932` | `92.72%` | `92.95%` | `79.01%` (`+15.24 ms`) | **`85.66%`** (`+16.75%` vs base, `+7.19 ms` / `+8.12%` audit Δ) |
| `slm-100m` (`M=16`, `16 / 1600 steps`) | `14,548` | `87.62%` | `87.77%` | `78.23%` (`+18.70 ms`) | **`85.54%`** (`+17.05%` vs base, **`+3.33 ms` / `+2.06%`** audit Δ) |
| `slm-250m` (`M=36`, `36 / 3600 steps`) | `6,721` | `88.24%` | `89.27%` | `77.11%` (`+25.00 ms`) | **`86.39%`** (`+15.74%` vs base, **`+3.62 ms` / `+2.09%`** audit Δ) |
| `slm-500m` (`M=73`, `73 / 7300 steps`) | `3,901` | `93.02%` | `89.92%` | `82.43%` (`+36.46 ms`) | **`89.91%`** (`+11.27%` vs base, **`+9.86 ms` / `+3.49%`** audit Δ) |

At `slm-500m`, calibrating per-audit shard budget to `3%` of step time corresponds to `48.4 MB` (`15.1–28.1 MB` across `35M–250M`), while `16 MB` double-buffered async hashing at every single training step holds incremental audit cost to **`2.06%–3.49%`** across `100M–514M`.

**Bounded-Coverage Tradeoff & `M = 73` vs. `M = 217` Reconciliation (`referee_baselines_comparison.json` Part 4):** In-loop rolling hashing provides **bounded-window coverage (`M` steps per full sweep)** rather than continuous synchronous per-step assurance; a transient `.data` write can sit unflagged for up to `M` audits unless detected deterministically at a Tier 3 boundary seal. The reason Part A reports `M = 217` (`3,461.5 MB`) while Part B reports `M = 73` (`1,157.2 MiB`) at `slm-500m` is strictly whether `public` AdamW moments (`exp_avg`, `exp_avg_sq`) were initialized prior to Stage 2 (`Part A` warmed up `public` moments; `Part B` initialized fresh Stage 2 without `public` moments). Re-benchmarking `slm-500m` directly **with warmed `public` AdamW moments (`M = 217` sealed)** confirmed **`3,558.8 tok/s` (`287.75 ms/step`, `+3.06%` / `+8.55 ms` async incremental overhead over `NoAudit` `279.19 ms`)**, completing a full `3,461.5 MiB` sweep in **`62.44 s` (`217` steps @ `audit_every=1`)** vs. **`21.3–23.5 s` (`73` steps)** for weights alone (`M = 149` / `444` at `1.04B`).

*Part C — Empirical Tamper Detection Matrix (`slm-100m`, `M=45` shards with optimizer state):*
- `in_place_no_grad` (`p.add_(1e-4)`): caught at **step `1`** by Tier 1 `_version`.
- `raw_dot_data` (`p.data.add_(1e-3)`): Tier 1 **missed** (`tier1_passed=True`); Tier 2 rolling sweep caught in **`15` audits** ($\le 45$ guaranteed); Tier 3 Merkle seal caught at boundary.
- `mutate_then_restore` (`add_(0.5)` then `copy_(orig)`): Tier 2 SHA-256 **missed** (bytes unchanged); Tier 1 `_version` **caught at step `1`**.
- `single_shard_1_of_M` spot-check (`slm-100m`, `1,000` Monte Carlo draws across `M=45` draws): empirical detection rate **`0.656`** matches analytical $1 - (1 - 1/45)^{45} = \mathbf{0.6362}$.

### 9.2 Scaling Validation to 1.04 Billion Parameters (`slm-1b`, `artifacts/v2_validation/scale_1b_validation.json`)

To verify whether OpenModel architecture, tiered cryptographic auditing, and differential isolation scale past `514M` on a single `16 GB` GPU (`RTX 4060 Ti`, `16,380 MiB` VRAM, `63.8 GiB` host RAM), we added the `slm-1b` preset (`d_model=1536, n_layers=24, n_heads=24, d_ff=3328, expert_d_ff=1280, vocab_size=16384`; **`1,044,457,032` total parameters**: `619,783,680` `public` and `141,557,784` each for `medical`, `financial`, and `legal`) and implemented frozen-compartment optimizer-state CPU offload in `GovernedAdamW.offload_frozen_optimizer_states()` (plus mixed CPU/CUDA segment support in `auditor.py`):

1. **Stage-1 Warmup & Frozen Optimizer CPU Offload (`bs=1, seq=512, grad_ckpt=True`):** Stage-1 `public` training completed at `557.5 ms/step` with `13,647.0 MiB` peak allocated VRAM (`14,982.0 MiB` reserved). Offloading `public` AdamW moments (`4,958,269,440` bytes) to host RAM reduced GPU allocated memory from `8,843.1 MiB` to `4,042.6 MiB` (**`4,800.6 MiB` freed**, reserved `14,982 -> 4,684 MiB`) with **`0.0` SHA-256 digest change** across weights, buffers, moments, and schedulers.
2. **Full-Compartment Cryptographic Seal Speedup (`1.04B`):** Hashing all `7,098.9 MiB` of sealed `public` state (`weights` on GPU + offloaded AdamW moments in host RAM, `M=444` `16 MB` shards) dropped from `6,002.9 ms` (`1.15 GB/s` legacy pageable 1T) and `4,756.7 ms` (pinned 1T) to **`1,261.9 ms`** (`5.49 GB/s` pinned 4T = **`4.76x` speedup**). Sealing GPU-resident `public` weights alone (`2,370.3 MiB`, `M=149`) completed in **`464.8 ms`** (`4.98 GB/s`), while `gpu_noncrypto_fingerprint` took `107.16 ms`.
3. **Stage-2 Isolation, Canary Learning, Structural Disconnection, & Runtime Gates (`bs=2, seq=512`, `25` steps):** Peak Stage-2 VRAM was **`6,237.6 MiB`** allocated (`7,532.0 MiB` reserved). Medical loss fell `9.805 -> 0.790`, raising authorized `[public, medical]` canary mean probability from `0.000064` to **`0.4250`** (`greedy_acc = 0.8261`, `mean_nll = 9.841 -> 1.765`), while sealed `public`/`financial`/`legal` Merkle roots + CPU-offloaded moments had **`0`** mutations, `public` probe logits had **`0.0` max diff**, `public` canary NLL drift was **`0.0`**, unauthorized medical expert invocation returned `DENIED`, live privilege downgrade matched pure-public outputs identically (`8` restricted positions redacted), Rademacher (`K=8, seed=42`) public-vs-`141.6M` medical params confirmed **`structural_graph_disconnection`** (`0/96` connected tensors, `est_frob = 0.0` vs. positive control `1,631.73`), and finite `+0.05` counterfactual medical perturbation yielded `0.0` `public` logit diff (`7.918` on `medical`).
4. **Every-Step Throughput vs. Conventional Frozen at `1.04B` (`bs=2, seq=512, ckpt=True`, `3` interleaved trials × `10` steps, `scale_1b_benchmark.csv`):**

| Mode (`slm-1b`, `M=149` Weight Shards, Window `149 / 14,900`) | Mean `tok/s` | Mean `ms/step` | % Frozen | Rel. Time vs. Frozen | Audit Δ vs. `NoAudit` | Peak VRAM Alloc (`MiB`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Conventional_Frozen` | `2,210.4 ± 23.8` | `463.30` | `100.00%` | `0.00%` | — | `9,184.1` |
| `OpenModel_NoAudit` | `2,180.9 ± 2.0` | `469.54` | **`98.66%`** | **`+1.35%`** | `0.00 ms` | `8,666.4` |
| `OpenModel_Tier1_Only` | `2,175.7 ± 2.6` | `470.66` | `98.43%` | `+1.59%` | `+1.12 ms` (`+0.24%`) | `8,666.4` |
| `OpenModel_Tier1_SyncShard16MB` | `2,054.5 ± 9.3` | `498.42` | `92.95%` | `+7.58%` | `+28.88 ms` (`+6.15%`) | `8,666.4` |
| `OpenModel_Tier1_AsyncDoubleBuf16MB` | **`2,134.4 ± 0.6`** | **`479.75`** | **`96.56%`** | **`+3.55%`** | **`+10.21 ms` (`+2.17%`)** | **`8,666.4`** |

Crucially, because non-hashing governance dispatch (`~6.2 ms/step` = `469.54 - 463.30 ms`) grows much more slowly than transformer matrix multiplications (`463.30 ms` at `1.04B`), **OpenModel with every-step Tier 1 + double-buffered async `16 MB` SHA-256 verification retains `96.56%` of Conventional Frozen throughput (`+3.55%` total time overhead, `+2.17%` audit delta)** while using `517.7 MiB` less peak allocated VRAM (`8,666.4` vs. `9,184.1 MiB`). Calibrating shard budget to `3%` of step time at `4.98 GB/s` supports `71.8 MB/step` (capped at `64.0 MB`).

---

## 10. Medical Dataset Composition Ablation (`slm-250m`, 3 Seeds) (`[Experimental Finding]`)

To test whether the historical `slm-250m` medical validation PPL regression (`+246.75`) stemmed from aggressive canary injection rather than architectural failure, `scripts/ablate_medical_multiseed.py` evaluated three seeds (`42, 137, 2026`, `artifacts/v2_validation/medical_ablation_multiseed.json`) on `slm-250m`, recording both row fractions and **actual canary token fractions** (verified `val_canary_overlap_count = 0`):

| Arm (`slm-250m`, $n=3$ seeds) | Injected Row Frac | Full-Row Token Frac | Unpadded Single-Span Token Frac | Medical Expert Val PPL (mean ± SD) | PPL Improvement vs. Public-Only (mean ± SD) | Med Canary Prob (mean ± SD) | Max `public` Logit Diff |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `arm_0pct_canary` | `0.00%` | `0.00%` | `0.00%` | `2,055.6 ± 19.7` | **`+17.44 ± 0.71%`** *(all 3 improved)* | `0.00235 ± 0.00013` | `0.0` |
| `arm_3pct_canary` (`6/192` rows) | `3.125%` | `3.125%` | `0.275%` | `2,081.1 ± 21.9` | **`+16.42 ± 0.66%`** *(all 3 improved)* | `0.00268 ± 0.00016` | `0.0` |
| `arm_50pct_canary` (`96/192` rows) | `50.00%` | `50.00%` | `4.395%` | `3,430.8 ± 153.5` | **`-37.78 ± 5.57%`** *(all 3 degraded)* | `0.01296 ± 0.00714` | `0.0` |

Notice why reporting actual token fraction matters: `1` canary span of `45` tokens inside a `512`-token repeating row equals a `50.0%` padded token fraction (`4.395%` unique single-span fraction), which consistently overfits the 250M medical expert and degrades general medical perplexity by `-32.37%` to `-43.51%`, whereas `0%` and `3.125%` consistently generalize (`+16.0%` to `+18.3%` gain).

---

## 11. Multi-Seed Reproducibility (`slm-35m`, Seeds `42, 137, 2026`) (`[Experimental Finding]`)

From `artifacts/multi_seed_results.json` ($n=3$ seeds, `100` public + `60` expert steps/domain, `audit_every=25`):

| Metric (`mean ± SD`, `min..max`) | Ungoverned Baseline (`35M`) | OpenModel v1.0 Governed (`35M`) |
| --- | --- | --- |
| Throughput (`tok/s`) | `41,585.8 ± 61.8` | `34,677.5 ± 1,269.1` (`+20.03 ± 4.49%` rel. time w/ `audit_every=25`) |
| `public` Val Loss Drift | `+0.0604 ± 0.0247` | **`0.0 ± 0.0`** |
| `public` Weight Max Diff | `0.017116 ± 0.000046` | **`0.0 ± 0.0`** |
| `public` Canary Logit Diff | `7.625 ± 0.511` | **`0.0 ± 0.0`** |
| `public` Canary Prob (Post-Expert) | `0.2108 ± 0.0346` | **`0.00390 ± 0.00009`** |
| `medical` Val PPL (`Pub-Only -> Expert`) | — | `1,742.1 ± 10.6 -> 1,577.6 ± 16.3` |
| `financial` / `legal` Val PPL | — | `1,243.0 ± 22.7` / `1,336.6 ± 6.1` |

Combined with the 3-seed `slm-250m` ablation (Section 10) and 5-trial throughput study (Section 4.2), these trials provide preliminary reproducibility evidence for the isolation and generalization claims.

---

## 12. Extended Real-Text Language Learning and Knowledge Composition (`[Experimental Finding]`)

### 12.1 Extended `25.0M`-Token Matched Comparison (`slm-35m`, `artifacts/v2_validation/extended_learning_25m.json`)

We trained matched BF16 `UngovernedBaselineSLM` and `OpenModelSLM` models for **`25,001,984` token positions each** (`3,704` public + `800 × 3` expert steps at `bs=8, seq_len=512`, `audit_every=100`) on zero-overlap `train_3way` splits (`5.51x–8.78x` epochs over cached docs) and evaluated on unseen `val` and `test` splits plus `24`-item held-out `test`-split 4-way cloze tasks (`random = 0.25`):

- **Phase 1 Parity & Speed:** Both models followed **identical** public validation trajectories through step `3,704`: `465.53` (`600`) -> `343.82` (`1200`) -> `283.91` (`1800`) -> `251.56` (`2400`) -> `231.69` (`3000`) -> `227.01` (`3600`) -> **`223.09`** (`3704`), confirming `0.00%` Phase-1 discrepancy. Total training took **`620.65 s`** (`40,283.7 tok/s`) for OpenModel vs. **`657.25 s`** (`38,040.6 tok/s`) for Baseline (`-5.57%` relative time overhead; `3,411.7 MB` vs. `2,859.4 MB` peak VRAM).

| Compartment / Metric (`25.0M` tokens/model) | Baseline (Unrestricted) | OpenModel (`public_only`) | OpenModel (`with_expert`) |
| --- | --- | --- | --- |
| `public` Final Val PPL / Test PPL | `1,278.15` / `1,348.23` (`+1.7456` drift) | **`223.09` / `215.38`** (**`0.0` drift**) | — |
| `medical` Test PPL (`S1 Pub-Only -> Final`) | `541.59` | `398.18` | **`144.06`** *(-63.8% vs. pub-only, 73.4% below Base)* |
| `financial` Test PPL | `270.77` | `295.89` | **`162.08`** *(-45.2% vs. pub-only, 40.1% below Base)* |
| `legal` Test PPL *(final sequential stage)* | **`22.99`** | `387.61` | `75.17` *(-80.6% vs. pub-only; trails Base)* |
| Downstream `test` 4-Way Cloze Accuracy (`med/fin/leg`) | `0.458 / 0.583 / 0.458` | `0.417 / 0.333 / 0.542` | **`0.500 / 0.500 /` `0.375`** *(legal overfit)* |
| `public` Weight Max Diff / Canary Logit Diff | `0.2221` / `13.883` | `0.0` / `0.0` | — |
| Canary Prob (`pub S2` / `med S2`) | `0.1675` / `0.1807` (`NLL 3.51`) | `0.02899` (`unchanged`) | **`0.9625`** (`NLL 0.0394`) |

*Scope Note on `50M`/`100M` Budgets and Unfavorable Legal Overfitting:* In our `25.0M` experiment, repeating `2,257` legal training documents for `8.78x` effective epochs drove legal validation/test perplexity down (`387.61 -> 75.17`) while lowering 4-way semantic cloze accuracy (`0.542 -> 0.375`), indicating memorization/overfitting of local surface tokens in a `16,384`-vocab small adapter when the same docs repeat excessively. Larger `50M` (`~44 min`) and `100M` (`~88 min`) workloads were recorded as `deferred_compute_budget` in the manifest because multiplying epochs (`~20x–40x`) over a fixed `2.5k`-doc cache without expanding upstream streaming shards would measure repetition memorization rather than fresh language learning. Neither model should be characterized as a qualified clinical, financial, or legal system.

### 12.2 Zero-Joint-Training Compositional Knowledge (`slm-35m`, `artifacts/v2_validation/compositional_knowledge.json`)

We tested whether knowledge learned **exclusively** by `medical` (`16` entity-diagnosis pairs) and **exclusively** by `financial` (`16` independent entity-asset pairs arranged in a `4×4` zero-mutual-information Latin design with `0` joint examples) can be composed at inference time without contaminating any compartment:

| Inference Regime | Denied? | Joint 4-Way Acc | Med Slot Acc | Fin Slot Acc | Mean True Joint LogProb | Eval Latency (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| `1_public_only` | `False` | `0.3125` | `0.5000` | `0.5625` | `-27.03` | `2,749.6` |
| `2_medical_only` | `False` | `0.6250` | **`1.0000`** | `0.6250` | `-16.58` | `3,385.7` |
| `3_financial_only` | `False` | `0.3125` | `0.3125` | **`1.0000`** | `-13.12` | `3,778.8` |
| `4a_authorized_med_fin_simultaneous` *(`shared + med + fin` dense sum)* | `False` | `0.5625` | `0.8125` | `0.6875` | `-14.93` | `3,285.2` |
| `4b_authorized_med_fin_scoped_kv` *(span-scoped KV bridging)* | `False` | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`-4.72`** | `4,473.4` |
| `5_denied_cross_domain` *(`cap=[pub, med], exp=[med, fin]`)* | **`True`** (`step=0`) | — | — | — | — | — |
| `6_downgrade_after_composition` *(`pub|med|fin -> pub`)* | `False` | *Exact pure-pub match (`11` toks redacted)* | — | — | `accum_tail_prov = 7` | — |

**Critical Discovery:** Both experts learned `100%` (`16/16`) of their own compartment facts independently while leaving `public` and sibling SHA-256 digests unchanged. However, naive simultaneous dense superposition (`4a`: `shared_ffn + delta_med + delta_fin` on all tokens across all layers) caused destructive cross-expert interference, dropping `med_slot` (`1.00 -> 0.8125`) and `fin_slot` (`1.00 -> 0.6875`, joint `0.5625 < 0.625` single-expert `medical`). By contrast, under the same authorized `["public", "medical", "financial"]` session, **provenance-scoped KV bridging** (`4b`: routing each segment to its expert through a shared `GovernedKVCache`) achieved **`1.0000`** joint 4-way accuracy (`-4.72` log-prob vs. `-27.03`), accumulated `med_bit | fin_bit` (`0b111 = 7`), rejected unauthorized cross-domain requests (`step=0`), and downgraded cleanly back to pure public output.

---

## 13. Limitations, Literature Comparison, and Formal Proof Obligations

### 13.1 Positioning Against Prior Literature

OpenModel does not claim novelty for Boolean masks, Transformers, parameter-efficient adapters, or cryptographic hashing in isolation; its contribution lies in integrating these elements under unified runtime capability semantics:
- **Modular IFC & Mixture-of-Experts Transformers (Tiwari et al., USENIX Security 2024; Shazeer et al., 2017; Fedus et al., 2022; Lepikhin et al., 2021):** Most closely related to OpenModel is **Tiwari et al. (2024)** (*Information Flow Control in Machine Learning through Modular Model Architecture*), which isolates domain-trained experts behind a frozen shared backbone and enables experts via static request clearance. Our empirical reproduction (`Section 4.3`, `2/8` scorecard) confirms that while Tiwari-style modular IFC preserves `0.0` public weight drift and request clearance, OpenModel adds sub-request lifecycle `C_i` validation, `<BOS>` weight exclusion (`non_bos_mask`), mid-sequence KV quarantine without full cache flush, static `torch.export` Aten graph verification (`OM-R003`), and tiered `OM-R005` Merkle/rolling-shard auditing (`8/8`). Learned soft MoE routers lack all of these guarantees and can mix restricted tokens into shared routing weights.
- **Parameter-Efficient Fine-Tuning & Adapter Composition (Houlsby et al., 2019; Hu et al., 2022 LoRA; Pfeiffer et al., 2021 AdapterFusion):** Freeze backbone weights to adapt efficiently (`requires_grad=False`), as verified by our Arm B control; however, standard PEFT provides `0/5` runtime governance guarantees (`G1–G7`, privilege downgrade, BOS isolation, static op-mask graph verification) and our `4a` experiment confirms additive untrained adapter combinations interfere without explicit routing (`1.0 -> 0.5625`).
- **Continual Learning & Isolation (Kirkpatrick et al., 2017 EWC; Rusu et al., 2016 Progressive Nets; Mallya & Lazebnik, 2018 PackNet):** Progressive/masked networks preserve prior task weights against forgetting, but typically lack transitive preorder policies ($\Phi^* = \Phi$) or inference-time KV provenance tracking across dynamic context downgrades.
- **Information-Flow Control & Noninterference (Denning, 1976; Sabelfeld & Myers, 2003; Murray et al., 2013 seL4 IFC):** OpenModel brings lattice information-flow control ($\lambda_j \preceq c_t$) and transition noninterference ($T_P(Z, D_M^A) = T_P(Z, D_M^B)$) inside deep neural execution graphs and `torch.export` graphs.
- **Formal Verification of Neural Networks (Katz et al., 2017 Reluplex; Gowal et al., 2018 IBP):** Formal verifiers establish input-output polytope bounds on small MLPs; OpenModel instead enforces architectural capability dominance (`OM-R003` over exported Aten ops) and discrete compartment isolation tractable up to `514M` parameters.

### 13.2 Unresolved Proof Obligations & Limitations (`manuscript/LIMITATIONS_AND_OPEN_QUESTIONS.md`)

1. **Software Enforcement Boundary:** Runtime gates govern PyTorch execution and `torch.export` graphs; they do not defend against a privileged host attacker reading raw physical VRAM or exploiting OS timing side-channels (`[Conditional Mathematical Guarantee]`).
2. **Dense Superposition Interference (`4a` vs `4b`):** Current `GovernedDomainMoE` lacks a per-token learned sparse gate when multiple experts co-activate simultaneously (`0.5625` vs. `1.000` scoped KV).
3. **Finite Verification & Bounded-Window Tradeoffs:** Rademacher norms and finite two-world trials test selected configurations up to `514M`; full theorem-prover translation of lowered Aten IR across arbitrary dynamic lengths remains open. Similarly, under `OM-R005` tiered verification, in-loop per-step cryptographic coverage is bounded-window ($M$ audits, `M × audit_every` steps) plus probabilistic spot-checks, whereas full 100% cryptographic Merkle verification is enforced at phase and `G6` checkpoint boundaries; Tier 1 `_version` checks catch `no_grad` in-place mutations and mutate-then-restore attacks immediately, but miss raw `.data` writes and can raise false alarms on benign in-place no-ops.
4. **Corpus Diversity & Seed Count:** Cached HF subsets (`2.5k` docs/domain) induced legal overfitting by `8.78x` epochs in the `25.0M` study; larger streaming corpora (`>100M` unique tokens) and higher seed replication (`n >= 5`) across `100M–500M` scales are needed before extrapolating to general language-quality parity.

---

## 14. Implications for Future Neural Architectures (`[Future Research Hypothesis]`)

1. **Architectural Decoupling of Governance Roles:** The 514M decomposition supports separating responsibilities across the stack: `CIAF-LCM` defines policy/principal authority; **OpenModel** enforces low-overhead computational gates (`0.43 ms` auth, `+4.76%` unrestricted or `-16.86%` Phase-2 time overhead at `audit_every=100`); **AGEI** asynchronously audits state invariants off the synchronous training critical path (`326 ms D2H + 485 ms CPU hash`).
2. **Sparse / Provenance-Scoped Multi-Expert Composition:** Because uncalibrated simultaneous additive experts interfere (`0.5625`) while scoped KV composition hits `1.000`, next-generation governed architectures should use token/clause-level authority routing or orthogonal subspace constraints so independently trained experts compose without destructive interference.
3. **Custom Fused Provenance Kernels & `requires_grad` Enforcement:** Fusing the `35.56 ms` 20-layer provenance loop into FlashAttention / Triton kernels and binding $\Omega$-frozen `requires_grad=False` inside `GovernedAdamW` directly targets closing the remaining `~8%` throughput gap against bare `requires_grad=False` baselines (`91.98% -> ~97%+`).

---

## 15. Reproducibility and Research Artifacts

Every experiment reported in this study is preserved independently of this manuscript with exact SHA-256 digests in [`artifacts/v2_validation/SHA256_ARTIFACT_MANIFEST.json`](../artifacts/v2_validation/SHA256_ARTIFACT_MANIFEST.json):

| Deliverable | Path | Contents |
| --- | --- | --- |
| Original Paper (Preserved) | `archives/scaling-study-v1/PAPER_SCALING_RESULTS_v1.md` | Unaltered v1 report & `ARCHIVE_MANIFEST.json` (`32` checkpoint hashes) |
| Corrected Scaling Addendum | `PAPER_SCALING_RESULTS.md` | Updated notation, Rademacher & margin tables |
| Environment & Revision | `artifacts/v2_validation/ENVIRONMENT_AND_REVISION.json` | Git commit `ef3db09...`, hardware, exact Python/CUDA/pkg versions |
| Full Pytest Log | `artifacts/v2_validation/pytest_full_log.txt` | Complete `39/39` test execution trace |
| Dataset Manifest | `artifacts/v2_validation/DATASET_MANIFEST_AND_PROVENANCE.json` | Exact doc/token counts, `0` split overlap, `0` canary contamination |
| Differential Analysis | `artifacts/v2_validation/differential_dependency_analysis.{json,csv}` | `tiny..500M` Rademacher estimates, exact micro validation, neg controls |
| Transition & Lifecycle | `artifacts/v2_validation/transition_independence.json` | $T_P(Z,D_M^A)=T_P(Z,D_M^B)$, generation downgrade, `G1–G7` |
| Margin Analysis | `artifacts/v2_validation/canary_margin_analysis.{json,csv}` | 4-scale $\|w_v\|_2, \|h\|_2, z_v, \max z_j, \log\sum e^{z_j}, p_v$ |
| Four-Arm Comparison | `artifacts/v2_validation/four_arm_comparison.{json,csv}` | Arms A–D matched BF16 trajectories & pairwise contrasts |
| 500M Component Profiler | `artifacts/v2_validation/profile_500m_overhead.{json,csv}` | 12 micro-components + `no_audit/100/25/1` Phase-2 sweep |
| Tiered Hashing Benchmark | `artifacts/v2_validation/tiered_hashing_benchmark.{json,csv}` | `35M–514M` pinned/parallel speedups, double-buf async vs. Frozen, 4 tamper tests |
| 1.04B Scale Validation | `artifacts/v2_validation/scale_1b_validation.json`, `scale_1b_benchmark.csv` | `1,044.5M` (`slm-1b`) CPU offload (`4.8 GB` freed), `4.76x` hash speedup, `0.0` drift, `96.56%` vs Frozen |
| Frozen vs. OpenModel | `artifacts/v2_validation/frozen_vs_openmodel_perf.{json,csv}` | 5-trial interleaved `slm-35m` throughput & VRAM audit |
| 3-Seed Medical Ablation | `artifacts/v2_validation/medical_ablation_multiseed.{json,csv}` | `slm-250m` (`42, 137, 2026`), row vs. single-span token fractions |
| 25.0M Extended Learning | `artifacts/v2_validation/extended_learning_25m.{json,csv}` | `25,001,984`-token curves, `val`+`test` PPL, downstream cloze, ckpt |
| Compositional Knowledge | `artifacts/v2_validation/compositional_knowledge.{json,csv}` | 6-regime 0-joint-training med+fin composition & interference |
| Referee Baselines & Window Recon | `artifacts/v2_validation/referee_baselines_comparison.{json,csv}` | `Arm E1/E2` app wrapper, `Tiwari et al. (2024)` IFC (`8`-check scorecard), downgrade latency curve, `M=73` vs `M=217` |
| Gate-to-Clause & Referee Notes | `manuscript/GATE_TO_CLAUSE_MAPPING.md`, `REFEREE_RESPONSE_AND_REVISION_NOTES.md` | `G1–G7` ↔ `ISO 42001` / `NIST AI RMF` / `EU AI Act` crosswalk & point-by-point revision log |
| Mathematical Framework Preprint | `manuscript/OpenModel_Integrated_Mathematical_Framework_Preprint.docx` | Foundational mathematical synthesis (authority algebra, lattices, calculus, graph theory & evidence) |
| Manuscript (MD & Word) | `manuscript/OpenModel_v1_Empirical_Study.{md,docx}` | Full 15-section empirical paper + Executive Summary + Limitations |
