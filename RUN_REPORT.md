# OpenModel v1.0 Execution, Compliance & Benchmark Report (v2 Verified)

**Date:** 2026-12-01  
**Workspace:** `d:\Github\Architect-EV\OpenModel`  
**Verified v2 Checkpoint:** `checkpoints/openmodel-35m-v2`  
**Status:** All architectural/governance fixes, canary memorization non-leakage, BOS weight-independence, multi-config `0xF6`/`0xFE` static graph audits, ungoverned baseline overhead benchmark, held-out evaluation splits, and per-compartment checkpoints are implemented and verified on the RTX 4060 Ti (`D:\python312\python.exe`).

---

## 1. Summary of Implemented Fixes

1. **Canonical `GovBit`, `CondBit`, & `OP_MASK_REGISTRY`** ([authority.py](file:///d:/Github/Architect-EV/OpenModel/openmodel/governance/authority.py)):
   - Aligned `B7..B0` to the paper (`B7_WEIGHT=0x80`, `B6_TENSOR=0x40`, `B5_ATTENTION=0x20`, `B4_LAYER=0x10`, `B3_EXPERT=0x08`, `B2_TOKEN=0x04`, `B1_SESSION=0x02`, `B0_ACTION=0x01`) and `CondBit` bits `0..6` (`COND_OK=0x7F`).
   - Enforced per-operation masks (`attn_proj=0xF2`, `attn_compute=0x72`, `shared_ffn=0xD2`, `expert_ffn=0xDA`, `rmsnorm=0xD2`, `residual_add=0x52`, `embedding=0xC6`, `lm_head=0xC6`, `token_select=0x06`, `data_ingest=0x06`, `optimizer_learn=0xC2`, `checkpoint_export=0x83`).
   - Removed `B0_ACTION` from `TRAIN_MASK` (`0xF6`) and `GovernedLMHead` (`0xC6`); inference uses `0xF6` (public) and `0xFE` (with experts), matching exhaustive v0.15 `0xFE`/`0xFF` constraints. `B0_ACTION` gates checkpoint export.
2. **Parallel `shared_ffn` + `domain_moe` & `<BOS>` Weight-Exclusion** ([slm.py](file:///d:/Github/Architect-EV/OpenModel/openmodel/model/slm.py), [primitives.py](file:///d:/Github/Architect-EV/OpenModel/openmodel/governance/primitives.py)):
   - `OpenModelBlock` now evaluates `shared_ffn` and `domain_moe` in **parallel** on `h2 = norm2(x)` and combines outputs via `GovernedResidualAdd` (`0x52`).
   - `GovernedDomainMoE` masks out `<BOS>` (`non_bos_mask`) before residual accumulation so `<BOS>` keys/values across all layers remain `0.0` invariant to restricted expert weights.
3. **CPU-Integer Provenance Control Flow** ([attention.py](file:///d:/Github/Architect-EV/OpenModel/openmodel/governance/attention.py), [slm.py](file:///d:/Github/Architect-EV/OpenModel/openmodel/model/slm.py)):
   - Eliminated `.item()` GPU-to-CPU syncs inside `GovernedCausalAttention.forward` and `GovernedKVCache.apply_authority_downgrade`; BOS anchor checks and KV tainting run on CPU integer lists before building GPU masks.
4. **Fail-Closed Parameter Partitioner** ([optimizer.py](file:///d:/Github/Architect-EV/OpenModel/openmodel/governance/optimizer.py)):
   - `partition_model_state` now walks top-down with `inherited_group=None` and raises `ValueError` on any unassigned or multiply-assigned parameter/buffer instead of falling back to `"public"`.
5. **Multi-Config `OM-R003` Audit with Op-Mask Verification** ([verification.py](file:///d:/Github/Architect-EV/OpenModel/openmodel/governance/verification.py)):
   - Exports and audits `"public_only"` (`0xf6`), `"expert_medical"` (`0xfe`), `"expert_financial"` (`0xfe`), `"expert_legal"` (`0xfe`), and `"all_experts"` (`0xfe`), recording each op's `req_mask_hex` vs. `OP_MASK_REGISTRY` and failing on any mismatch.
6. **Per-Compartment Checkpoints, Held-Out Val Splits, & Pre/Post `public` Hashes** ([governed_loader.py](file:///d:/Github/Architect-EV/OpenModel/openmodel/data/governed_loader.py), [trainer.py](file:///d:/Github/Architect-EV/OpenModel/openmodel/training/trainer.py)):
   - Saves `weights_<domain>.safetensors` and `opt_<domain>.pt` separately per domain (`load_checkpoint(..., domains=["public"])` verified), adds SHA-256 document-level `train`/`val` splits, and logs before/after `public` digests for every stage in `manifest.json`.

---

## 2. Verification & Compliance Results (`D:\python312\python.exe`, RTX 4060 Ti)

### A. Test & CUDA Compliance Suite
- **`pytest -v`:** **22 / 22 PASSED** in **14.29 s** across 8 test modules ([tests/](file:///d:/Github/Architect-EV/OpenModel/tests)).
- **`scripts/verify_openmodel.py` (`device=cuda`):** **ALL CHECKS PASSED**:
  - `OM-R001` non-eager gating & denied vs. absent expert branches: **PASS**
  - `OM-R004` Warshall closure ($\Phi^* = \Phi$) & CPU BOS anchor guard: **PASS**
  - `OM-R005` fail-closed parameter partitioner: **PASS**
  - `OM-R003` multi-config static graph & op-mask audit (`tiny`): `public_only` (`0xf6`, 24 ops), `expert_medical`/`financial`/`legal` (`0xfe`, 32 ops each), `all_experts` (`0xfe`, 44 ops): **PASS** (`0` violations)
  - `OM-R004` `<BOS>` weight-independence: `max_bos_k_diff = 0.0`, `max_bos_v_diff = 0.0`, `downgraded_continuation_diff = 0.0`: **PASS**
  - `OM-R005` two-world counterfactual (`medical` 3 steps): `public = 0.0`, `financial = 0.0`, `legal = 0.0`, **`medical = 0.020684`** (real expert learning, up from `1.19e-7` under the old serial bug): **PASS**
  - `OM-R004` authority downgrade & KV quarantine: `max_diff = 0.0`, zero NaNs: **PASS**
  - **Canary memorization non-leakage** (80 medical steps from pretrained embedding scale):
    - `medical` expert path (`0xFE`): **`med_prob = 0.9973`**, `exact_match = True`
    - `public` path (`0xF6`, `active_experts=[]`): **`pub_prob = 0.0000`** (`< 0.05`), `exact_match = False`, **`pub_diff = 0.0`**, `public_digest_unchanged = True`: **PASS**

### B. Governance Overhead Benchmark (`slm-35m`, RTX 4060 Ti, BF16)
Executed via [benchmark_governance_cost.py](file:///d:/Github/Architect-EV/OpenModel/scripts/benchmark_governance_cost.py) (`--preset slm-35m --steps 40 --batch-size 8 --seq-len 512 --device cuda`), saved to [governance_cost_benchmark.json](file:///d:/Github/Architect-EV/OpenModel/artifacts/governance_cost_benchmark.json):

| Metric | `UngovernedBaselineSLM` | `OpenModelSLM` (Governed) | Governance Cost |
| :--- | ---: | ---: | ---: |
| **Total Parameters** | 34,609,560 | 34,609,560 | Exact parity (`0`) |
| **Train Time (40 steps / 163,840 tok)** | 3.8228 s (`95.57 ms/step`) | 3.8241 s (`95.60 ms/step`) | **+0.035%** |
| **Train Throughput** | 42,859 tok/s | 42,844 tok/s | **-15 tok/s** |
| **Inference Latency (`batch=8, seq=512`)** | 29.43 ms/batch | 31.74 ms/batch | **+7.85% (+2.31 ms)** |
| **Peak CUDA VRAM** | 2,888.7 MB | 3,352.9 MB | **+464.2 MB** |
| **Final Synthetic Loss (40 steps)** | 9.7598 | 9.7670 | Equivalent |

---

## 3. Live Hugging Face v2 Validation Run (`checkpoints/openmodel-35m-v2`)

Ran `D:\python312\python.exe scripts\train.py --preset slm-35m --source hf --public-steps 40 --expert-steps 20 --eval-batches 4 --batch-size 8 --seq-len 512 --output-dir checkpoints\openmodel-35m-v2` (with `BypassSandbox: true` for HF Hub streaming):

### Held-Out Document Validation Metrics ([eval_results.json](file:///d:/Github/Architect-EV/OpenModel/checkpoints/openmodel-35m-v2/eval_results.json))

| Eval Slice (4 batches = 16,384 held-out tokens each) | `val_loss` | `val_ppl` |
| :--- | ---: | ---: |
| `public` (public-only) | 7.6758 | 2155.55 |
| `medical_with_expert` vs. `medical_public_only` | **7.8447** vs. 7.8710 | **2552.06** vs. 2620.30 |
| `financial_with_expert` vs. `financial_public_only` | **7.7403** vs. 7.7720 | **2299.24** vs. 2373.33 |
| `legal_with_expert` vs. `legal_public_only` | **7.7698** vs. 7.8164 | **2368.06** vs. 2480.89 |

### Multi-Config Static Graph Audit & Split Checkpoint Artifacts
- `OM-R003` Multi-Config Audit ([graph_audit.json](file:///d:/Github/Architect-EV/OpenModel/checkpoints/openmodel-35m-v2/graph_audit.json)): **passed = True** (`public_only`: `0xf6` / 90 ops; `expert_medical`, `expert_financial`, `expert_legal`: `0xfe` / 122 ops each; `all_experts`: `0xfe` / 170 ops; `0` violations).
- **Pre/Post `public` Phase Digests ([manifest.json](file:///d:/Github/Architect-EV/OpenModel/checkpoints/openmodel-35m-v2/manifest.json)):** During `medical`, `financial`, and `legal` stages, `public_digest_before == public_digest_after == 77869c019f9e668cae0951423e4461a8f611960a45d958af32052ea13c5c3955` (`public_unchanged: true`, `frozen_all_unchanged: true`).
- **Per-Compartment Files (`checkpoints/openmodel-35m-v2/`):**
  - `weights_public.safetensors` (`81.82 MB`), `weights_medical.safetensors` (`18.88 MB`), `weights_financial.safetensors` (`18.88 MB`), `weights_legal.safetensors` (`18.88 MB`)
  - `opt_public.pt` (`163.69 MB`), `opt_medical.pt` (`37.78 MB`), `opt_financial.pt` (`37.78 MB`), `opt_legal.pt` (`37.78 MB`)
- **Public-Only Partial Load Test:** `scripts/generate.py --checkpoint checkpoints/openmodel-35m-v2 --load-domains public --domains public --demo-denied-branch` loaded only `weights_public.safetensors`, generated public tokens (`Denied: False`), and rejected unauthorized medical expert execution (`Denied: True (denied_at_step=0)`).

---

## 4. Note on Previous Runs vs. Scaling Next

- Earlier runs (`checkpoints/openmodel-35m-init` and the 4.6h CPU `checkpoints/openmodel-50m`) used the pre-fix serial MoE block and single-file checkpoint format and should be treated strictly as pipeline baselines.
- With GPU BF16 compute running at **`42,844 tok/s`** (`+0.035%` governance overhead), the main remaining bottleneck for multi-thousand-step training is live HF streaming latency; caching Parquet shards locally before launching a full `slm-50m` run will let the RTX 4060 Ti sustain near-compute-bound speed.
