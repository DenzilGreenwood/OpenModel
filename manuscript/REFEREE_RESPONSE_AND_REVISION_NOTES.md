# Referee Response & Revision Notes — OpenModel v1.0

This note documents how all five points raised during the independent referee / Model Risk Management (MRM) review have been resolved with new code, empirical runs on `NVIDIA GeForce RTX 4060 Ti`, updated documentation, and new regression tests.

---

## 1. Frozen Baseline vs. `Frozen + App-Layer RBAC Wrapper` (Arm E1 / Arm E2)

- **Referee Critique:** Conventional freezing (`Arm B`) already achieves `0.0` weight drift and matches medical perplexity, only trailing OpenModel on five runtime tests `Arm B` was never designed to pass. Adding a steel-man **Frozen + Application-Layer Wrapper** tests what native in-model governance actually contributes.
- **Resolution:** Implemented `FrozenAppLayerWrapper` in `openmodel/model/baselines_referee.py` with full outer RBAC (`cond_byte`, capability bitmasks, provenance checks) and two KV downgrade policies:
  - **Arm E1 (`retain_cache`):** Drops active experts on downgrade while retaining KV cache (`7.54–7.84 ms` recovery, **fails isolation**: leaks restricted medical secrets across counterfactual worlds with `max_logit_diff = 0.093–0.351`).
  - **Arm E2 (`strict_flush + re-prefill`):** Drops the tainted KV cache completely and re-prefills the public prefix from scratch (`0.0` world diff, `4/8` on the 8-check governance scorecard vs. `1/8` for `Arm B` and **`8/8`** for `OpenModel v1.0`).
- **Measured Empirical Separation (`artifacts/v2_validation/referee_baselines_comparison.json`):**
  - On `slm-35m` matched HF training, `Arm E2` hits identical perplexity (`1456.83` medical vs. `1456.76` OpenModel) at `49,718 tok/s` vs. `44,095 tok/s` (`OpenModel + Async16MB`).
  - Even with strict outer RBAC + full cache flushing, `Arm E2` **still fails 4 structural guarantees** inside the model boundary: (i) in-place downgrade without `O(L_pub)` re-prefill, (ii) `<BOS>` K/V weight-independence (`non_bos_mask`), (iii) exported `torch.export` Aten IR op-mask dominance (`OM-R003`), and (iv) runtime `.data` tamper detection (`OM-R005`).
  - **Honest Latency Finding on Downgrade Recovery:** For short `slm-35m` prefixes (`L_pub = 64..384`), OpenModel's in-place KV quarantine (`14.02–14.86 ms`) is roughly **matched (`0.95x–0.97x`)** with `Arm E2`'s full GPU re-prefill (`13.34–14.36 ms`) because Python per-layer provenance dispatch balances small-batch prefix compute; `O(1)` quarantine avoids re-prefill compute and scales independently of `L_pub`, motivating fused Triton kernels (`L4`).

---

## 2. Faithful Reproduction & Comparison vs. Tiwari et al. (USENIX Security 2024)

- **Referee Critique:** *Tiwari et al. (2024), "Information Flow Control in Machine Learning through Modular Model Architecture"* (cited in the Mathematical Preprint `[10]`) is the closest prior art and was missing from the empirical manuscript and baseline suite.
- **Resolution:**
  - Implemented `TiwariModularIFCSLM` in `openmodel/model/baselines_referee.py` (frozen shared backbone + per-domain residual experts + static lattice clearance routing, omitting OpenModel's `<BOS>` exclusion, `GovBit`/`C_i` masks, mid-sequence KV quarantine, `OM-R003`, and `OM-R005`), tested in `tests/test_referee_baselines.py`.
  - Benchmarked directly in `scripts/run_referee_baselines.py`: scores **`2/8`** on the Governance Capability Scorecard (passing request-level clearance check and static backbone freeze while failing `C_i` lifecycle check, mid-sequence downgrade, `<BOS>` K/V isolation, `OM-R003`, and `OM-R005`).
  - Added full explicit discussion and citation of Tiwari et al. (2024) to `OpenModel_v1_Empirical_Study.md` (Sections 1, 6.3, 13.1, and 15), `EXECUTIVE_SUMMARY.md`, `PAPER_SCALING_RESULTS.md`, and `cognitiveinsight.ai/OpenModel`.

---

## 3. Correcting the `514M` Table & Abstract Overhead Framing

- **Referee Critique:** Leading with `-21.66%` / `-16.86%` relative to an *unrestricted* full-update baseline creates a misleading first impression that governance is free.
- **Resolution:**
  - All abstracts and summaries now lead **exclusively with the frozen-matched comparator**: across `35M–500M`, `OpenModel_NoAudit` vs. `Conventional_Frozen` (`requires_grad=False`) takes `+7.51%–14.68%` extra time (`+11.27%–17.05%` with every-step async `16 MB` auditing), narrowing to **`+1.35%` un-audited / `+3.55%` async-audited (`96.56%` throughput) at `1.04B` (`slm-1b`)**.
  - The unrestricted `514M` full-update comparison is explicitly labeled as a non-matched full-backprop comparator (reflecting skipped frozen `public` weight gradients and smaller optimizer footprint rather than free governance execution).

---

## 4. `G1–G7` Regulatory Crosswalk (`ISO/IEC 42001`, `NIST AI RMF`, `EU AI Act`)

- **Referee Critique:** The manuscript mentions `ISO/IEC 42001` and `NIST AI RMF` without mapping individual gates (`G1`–`G7`) to specific clauses and emitted artifacts.
- **Resolution:** Created [`manuscript/GATE_TO_CLAUSE_MAPPING.md`](GATE_TO_CLAUSE_MAPPING.md) and embedded the compact summary crosswalk in Section 2.4 of `OpenModel_v1_Empirical_Study.md`, explicitly framed as **Evidentiary Support Mapping (Not Legal or Compliance Certification)**.

---

## 5. Rolling-Audit Bounded-Coverage Caveat & `M = 73` vs. `M = 217` Reconciliation

- **Referee Critique:** `73 × 16 MB = 1,168 MB` does not reconcile with `3,461.5 MB`, and rolling sweeps offer bounded-window rather than continuous every-step assurance.
- **Resolution:**
  - Directly measured BOTH scopes in `scripts/run_referee_baselines.py` (Part 4) and explained the exact discrepancy: `M = 73` (`1,157.2 MiB`, `21.3–23.5 s` sweep at `audit_every=1`) audits **GPU `public` weights only** (because Part B of `tiered_hashing_benchmark.py` did not warm up `public` AdamW moments), whereas **full weights + initialized `public` AdamW moments** (`3,461.5 MiB`) spans **`M = 217` shards** (`62.4 s` sweep at `audit_every=1`, measured `+3.06%` / `+8.55 ms` async overhead at `500M`; **`M = 149` weights-only vs. `M = 444` w/ offloaded moments at `1.04B`**).
  - Rolled the **bounded-window coverage caveat** (`M` steps per sweep; transient `.data` writes can slip between sweeps until hit within `<= M` audits or deterministically at the Tier 3 boundary Merkle seal) prominently into all Abstracts, `EXECUTIVE_SUMMARY.md`, `LIMITATIONS_AND_OPEN_QUESTIONS.md`, `docs/`, and `cognitiveinsight.ai/src/app/OpenModel/page.tsx`.

---

## Copy-Ready Patch for `OpenModel_Integrated_Mathematical_Framework_Preprint.docx`

*(Preserved outside automated XML rewriting so Word OMML math equations stay intact — paste these two updated passages into your Word master before journal/preprint export):*

1. **Abstract Update (replace the `-16.86%` / `73`-step sentence):**
   > Against a precision-matched and parameter-freeze-matched baseline (`requires_grad=False`), governed execution incurs `+7.51%–14.68%` runtime overhead without periodic auditing across `35M–514M` parameters (`+11.27%–17.05%` with every-step async `16 MB` rolling audits), narrowing to `+1.35%` un-audited (`+3.55%` async-audited) at `1.04B`. In-loop rolling verification provides **bounded-window coverage (`M` steps per full sweep)** rather than continuous synchronous per-step assurance: at `514M`, a `16 MB` sweep covers frozen weights alone in `M = 73` steps (`1,157 MiB`) and frozen weights plus initialized AdamW moments in `M = 217` steps (`3,461.5 MiB`), while 100% deterministic Merkle verification is enforced at phase and export boundaries. A follow-up referee comparison adding a `Frozen + Strict App-Layer RBAC Wrapper` (`4/8` governance checks) and a `Tiwari et al. (2024)` modular IFC baseline (`2/8`) confirms equivalent held-out perplexity (`0.005%` difference) while isolating OpenModel's architectural additions (`8/8`: `<BOS>` K/V independence, in-place KV quarantine, `OM-R003` exported Aten graph masks, and runtime `.data` tamper detection).

2. **Section 10 Rolling-Window Clarification (reconciling ¶172):**
   > Reconciling the `514M` shard counts: `1,157.2 MiB` corresponds strictly to GPU-resident `public` weights (`M = 73` shards of `16 MiB`, `21.3 s` full sweep at `audit_every=1` / `292 ms` step time), whereas sealing `public` weights together with initialized `exp_avg` and `exp_avg_sq` AdamW moments (`3,461.5 MiB`) spans `M = 217` shards (`62.4 s` full sweep at `287.7 ms/step`, `+3.06%` async incremental overhead). Correspondingly, at `1.04B` (`slm-1b`), weights alone span `M = 149` shards (`2,370.3 MiB`) and weights plus CPU-offloaded moments span `M = 444` shards (`7,098.9 MiB`).
