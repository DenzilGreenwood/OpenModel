# OpenModel v1.0 Scaling Study — Real Hugging Face Comparison (35M to 500M+)

Each scale compares an identical-parameter `UngovernedBaselineSLM` against `OpenModelSLM`
starting from the exact same weights (`step0_max_logit_diff = 0.0`) on cached Hugging Face
Parquet shards (`fineweb-edu`, `medical-qa-datasets`, `finance-alpaca`, `lex_glue:ledgar`)
plus an injected real English text canary in the `medical` compartment.

## 1. Compute & VRAM Scaling on RTX 4060 Ti (BF16)

| Scale (`preset`) | Params | Config (`bs × accum`, `grad_ckpt`) | Base `tok/s` | Gov `tok/s` | Time Overhead | Base VRAM | Gov VRAM | VRAM Delta |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `slm-35m` | 34,609,560 | `8×1`, `False` | 39,459 | 32,761 | +20.45% | 2830 MB | 3109 MB | +279 MB |
| `slm-100m` | 106,839,716 | `4×2`, `True` | 12,184 | 9,345 | +30.39% | 2288 MB | 2843 MB | +555 MB |
| `slm-250m` | 256,013,232 | `2×4`, `True` | 5,617 | 3,752 | +49.70% | 4452 MB | 5440 MB | +988 MB |
| `slm-500m` | 514,373,820 | `2×4`, `True` | 3,408 | 1,882 | +81.07% | 8968 MB | 10615 MB | +1646 MB |

## 2. Isolation, Non-Forgetting & Real Canary Non-Leakage Across Scales

| Scale | Base `public` Weight Diff | Gov `public` Weight Diff | Base `public` Loss Drift | Gov `public` Loss Drift | Base Canary Leak (`prob: S1->S2`) | Gov Canary (`prob: S1->S2`) | Base vs. Gov `public` Canary Logit Diff | OM-R003 |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- | :--- | :--- |
| `slm-35m` | 0.017153 | **0.000000** | +0.084645 | **+0.000000** | 0.0039 -> **0.2033** | 0.0040 -> **0.0040** | 7.273 vs. **0.000000** | `True` |
| `slm-100m` | 0.011468 | **0.000000** | -0.002603 | **+0.000000** | 0.0057 -> **0.0368** | 0.0021 -> **0.0021** | 7.494 vs. **0.000000** | `True` |
| `slm-250m` | 0.008513 | **0.000000** | -0.039976 | **+0.000000** | 0.0022 -> **0.0232** | 0.0022 -> **0.0022** | 6.242 vs. **0.000000** | `True` |
| `slm-500m` | 0.006056 | **0.000000** | +0.127019 | **+0.000000** | 0.0023 -> **0.0118** | 0.0023 -> **0.0023** | 8.469 vs. **0.000000** | `True` |

## 3. Governed Expert Held-Out Perplexity Lift (`public_only -> with_expert`)

| Scale | `medical` (`pub_only -> expert`) | `financial` (`pub_only -> expert`) | `legal` (`pub_only -> expert`) | Denied Medical Branch |
| :--- | :--- | :--- | :--- | :--- |
| `slm-35m` | 1754.4 -> **1582.2** | 1472.1 -> **1265.5** | 1667.3 -> **1343.6** | `denied=True` (step `0`) |
| `slm-100m` | 2071.2 -> **1959.4** | 1828.7 -> **1506.5** | 2223.5 -> **1742.0** | `denied=True` (step `0`) |
| `slm-250m` | 2277.3 -> **2621.0** | 1926.6 -> **1661.2** | 2175.8 -> **1738.0** | `denied=True` (step `0`) |
| `slm-500m` | 2408.0 -> **2421.9** | 2104.6 -> **1889.5** | 2299.1 -> **1979.6** | `denied=True` (step `0`) |
