# Licensing Overview — CognitiveInsight OpenModel v1.0

OpenModel follows a **multi-tier, research-accessible, source-available licensing model** designed to align with CognitiveInsight's broader **CIAF-LCM** and **AGEI** portfolio: encouraging researchers to examine, reproduce, criticize, benchmark, and extend the science while retaining commercial production rights to the core implementation until the applicable Change Date.

> **Important:** Core OpenModel software under **BUSL-1.1** is **source-available** and is **not** represented as OSI-approved open-source software prior to its Change Date transition (`January 1, 2029` → `Apache-2.0`).

---

## 1. Component-by-Component Licensing Structure

| Component / Directory | License | License Text | Notes |
| --- | --- | --- | --- |
| **Core Architecture, Governance Algebra, Optimizer, Provenance Attention & Auditor** (`openmodel/config.py`, `openmodel/model/`, `openmodel/governance/{authority,policy,primitives,sentinel,lifecycle,optimizer,attention,auditor}.py`, `openmodel/training/`, `openmodel/evidence/`, `openmodel/data/`, core pipeline entrypoints `scripts/{train,train_tokenizer,generate,run_full_pipeline}.py`) | **BUSL-1.1** *(Change Date: Jan 1, 2029 → Apache 2.0)* | [`LICENSE`](LICENSE), [`licenses/BUSL-1.1.txt`](licenses/BUSL-1.1.txt) | Free for academic research, education, independent verification, benchmarking, and controlled non-production PoCs (including within commercial orgs) |
| **Independent Verification & Governance Audit Tools** (`tests/`, `openmodel/governance/verification.py`, `openmodel/governance/jacobian.py`, `scripts/verify_openmodel.py`, `scripts/verify_scaling_invariance.py`, `scripts/compute_prohibited_jacobians.py`, `scripts/run_differential_analysis.py`, `scripts/run_transition_independence.py`) | **Apache License 2.0** | [`licenses/Apache-2.0.txt`](licenses/Apache-2.0.txt), [`tests/LICENSE`](tests/LICENSE) | OSI-permissive so independent auditors can reuse, embed, and verify governance claims freely |
| **Standalone Benchmark, Ablation & Evaluation Tools** (`scripts/benchmark_*.py`, `scripts/run_1b_validation.py`, `scripts/compare_*.py`, `scripts/measure_canary_acquisition.py`, `scripts/analyze_canary_margins.py`, `scripts/profile_*.py`, `scripts/ablate_*.py`, `scripts/investigate_medical_degradation.py`, `scripts/run_compositional_knowledge.py`, `scripts/run_extended_learning.py`, `scripts/run_multi_seed.py`, `scripts/run_scaling_study.py`, `scripts/preserve_scaling_archive.py`, `scripts/export_manuscript_docx.py`) | **Apache License 2.0** | [`licenses/Apache-2.0.txt`](licenses/Apache-2.0.txt), [`scripts/LICENSE`](scripts/LICENSE) | Standalone evaluation and reproduction harnesses |
| **Research Papers, Mathematical Exposition, Diagrams & Website** (`manuscript/` incl. `OpenModel_Integrated_Mathematical_Framework_Preprint.docx` & `OpenModel_v1_Empirical_Study.{md,docx}`, `PAPER_SCALING_RESULTS.md`, `EXPERIMENTAL_METHODOLOGY.md`, `SCALING_REPORT.md`, `RUN_REPORT.md`, `docs/`, `archives/`) | **CC BY 4.0** | [`licenses/CC-BY-4.0.txt`](licenses/CC-BY-4.0.txt), [`manuscript/LICENSE`](manuscript/LICENSE) | Encourages publication, citation, translation, and criticism with attribution |
| **Trained Model Weights & Checkpoints** (`models/`, optional local `checkpoints/`) | **Separate Model-Specific License** | [`models/LICENSE`](models/LICENSE) | Weights are not distributed in this repository |
| **Third-Party Datasets & Dependencies** | **Original Upstream Licenses** | [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) | `PyTorch`, `datasets`, `tokenizers`, `safetensors`, HF datasets, etc. |

---

## 2. What You Are Permitted to Do

| Activity | Licensing Treatment |
| --- | --- |
| Read the research papers & mathematical specs | **Free** (`CC BY 4.0`) |
| Publish academic criticism, reproductions & citations | **Free** (`CC BY 4.0`, with attribution) |
| Reproduce experiments & run independent verification / benchmarks | **Free** (`Apache 2.0` tools + `BUSL-1.1` Additional Use Grant) |
| Download, study, and modify source code for research | **Free** (`BUSL-1.1`) |
| University research & educational teaching | **Free** (`BUSL-1.1` Additional Use Grant) |
| Commercial AI laboratory research (non-production) | **Free** (`BUSL-1.1` Additional Use Grant) |
| Controlled, non-production proofs of concept & pilots | **Free** (`BUSL-1.1` Additional Use Grant) |
| Redistribute BUSL-covered source code | **Permitted** subject to `BUSL-1.1` terms & notices |
| Commercial production deployment | **Separate commercial license** until `January 1, 2029` |
| Hosted commercial OpenModel service | **Separate commercial license** until `January 1, 2029` |
| Commercial integration into products/services | **Separate commercial license** until `January 1, 2029` |
| Redistribute trained weights | **Subject to separate model-specific weights license** |

*(Software licenses do not grant patent, trademark, or third-party dataset rights.)*

---

## 3. Commercial Licensing & Research Collaboration Contact

**CognitiveInsight LLC**  
Commercial Licensing Contact: [founder@cognitiveinsight.ai](mailto:founder@cognitiveinsight.ai)  
Project Website: https://cognitiveinsight.ai/OpenModel  
Repository: https://github.com/DenzilGreenwood/OpenModel
