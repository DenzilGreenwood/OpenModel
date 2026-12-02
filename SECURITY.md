# Security & Governance Threat Model Policy

OpenModel is an empirical AI governance and isolation research codebase implementing `{g, c, Ω, Φ}` capability masks, Warshall policy closure, BOS provenance anchoring, attention KV quarantine, and `OM-R005` tiered freeze auditing.

---

## Scope & Threat Model Boundaries

| In Scope (Software Enforcement Boundary) | Out of Scope (`L6`) |
| --- | --- |
| Capability byte validation (`C_i = 0x7F`, `GovBit`, `OP_MASK_REGISTRY`) and `DENIED` sentinel termination (`OM-R001`) | Compromised root host OS, kernel-level DMA, or physical DRAM/VRAM inspection |
| Warshall closure enforcement ($\Phi^* = \Phi$) and BOS provenance anchoring (`pos 0 == 0`) | Covert microarchitectural or wall-clock timing side channels |
| Disjoint parameter/optimizer/buffer partitioning (`Z_δ`) and fail-closed `partition_model_state` checks | Statistical world knowledge learned *legitimately* from clean public corpora |
| Attention KV taint propagation and live privilege downgrade quarantine (`OM-R004`) | Attacks executed outside Python/PyTorch/exported Aten IR boundaries |
| Tier 1 (`_version`), Tier 2 (rolling `16 MB` SHA-256 shards), and Tier 3 (domain-separated Merkle roots) freeze verification (`OM-R005`) | — |

*(Note: Tier 1 `_version` checks are explicitly documented not to detect raw `.data` writes—those are caught in-loop within `M` audits by Tier 2 SHA-256 shards and deterministically by Tier 3 boundary Merkle seals.)*

---

## Reporting a Governance Bypass or Security Issue

If you discover a way to leak restricted domain provenance into `public` outputs, mutate a frozen compartment without triggering `OM-R005`, or bypass `OM-R001`–`OM-R004` gates:

1. **For public research reproducibility bugs & non-production bypasses:** Open an issue using the **[Governance / Isolation Bypass Report](https://github.com/DenzilGreenwood/OpenModel/issues/new?template=governance_bypass.yml)** template with a minimal deterministic PyTorch reproduction script.
2. **For sensitive vulnerabilities you prefer to disclose privately first:** Use GitHub's **Private Vulnerability Reporting** ("Security" tab → "Report a vulnerability") on https://github.com/DenzilGreenwood/OpenModel if enabled, or summarize without secret payloads and tag `[private-disclosure]` so maintainers can coordinate a fix and regression test.
