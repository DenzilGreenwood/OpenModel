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

## Quick Commands (`D:\python312\python.exe` for CUDA + BF16)

```powershell
# 0. Single-command complete pipeline (tests + compliance + benchmark + train + eval + ledger)
D:\python312\python.exe scripts\run_full_pipeline.py --profile standard-35m --source hf --cache-dir data_cache

# Fast GPU smoke test of the entire 7-stage pipeline
D:\python312\python.exe scripts\run_full_pipeline.py --profile smoke --source synthetic

# Full 54M Clean-Sheet run with local SSD shard caching and optional Supabase evidence publish
D:\python312\python.exe scripts\run_full_pipeline.py --profile full-50m --source hf --cache-dir data_cache --publish-supabase

# 1. Run full unit, canary, baseline-parity, and static-graph tests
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
```
