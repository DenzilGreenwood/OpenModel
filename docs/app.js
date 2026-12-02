(() => {
  const RESULT_VIEWS = {
    scaling: `
      <h3>Every-Step Tiered Verification vs. Bare <code>Conventional_Frozen</code> (<code>audit_every=1</code>)</h3>
      <p class="panel-note">Throughput retention of <code>OpenModel_Tier1_AsyncDoubleBuf16MB</code> increases from 85.66% at 35M to <strong>96.56%</strong> at 1.04B as fixed governance/audit dispatch amortizes over larger Transformer GEMMs. <strong>Bounded-coverage caveat:</strong> rolling audits sweep <code>M</code> shards across <code>M</code> steps (weights-only <code>M=73</code> / full weights+moments <code>M=217</code> at 500M; <code>M=149 / 444</code> at 1.04B) rather than continuous per-step cryptographic verification, while Tier 3 enforces 100% Merkle roots at boundaries.</p>
      <div class="bar-chart">
        <div class="bar-row"><span><code>slm-35m</code></span><div class="bar-track"><div class="bar-fill" style="width:85.66%"></div></div><strong>85.66%</strong></div>
        <div class="bar-row"><span><code>slm-100m</code></span><div class="bar-track"><div class="bar-fill" style="width:85.54%"></div></div><strong>85.54%</strong></div>
        <div class="bar-row"><span><code>slm-250m</code></span><div class="bar-track"><div class="bar-fill" style="width:86.39%"></div></div><strong>86.39%</strong></div>
        <div class="bar-row"><span><code>slm-500m</code></span><div class="bar-track"><div class="bar-fill" style="width:89.91%"></div></div><strong>89.91%</strong></div>
        <div class="bar-row"><span><code>slm-1b</code> (1.04B)</span><div class="bar-track"><div class="bar-fill" style="width:96.56%"></div></div><strong>96.56%</strong></div>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Preset (Weight Shards M)</th>
              <th>Conv. Frozen (tok/s)</th>
              <th>OpenModel NoAudit (% Frozen)</th>
              <th>Sync 16MB Audit (% Frozen)</th>
              <th>Async DoubleBuf 16MB (% Frozen)</th>
              <th>Async Audit Δ vs NoAudit</th>
              <th>Coverage Window (@1 / @100)</th>
            </tr>
          </thead>
          <tbody>
            <tr><td><code>slm-35m</code> (M=6)</td><td>49,932</td><td>92.72%</td><td>79.01% (+15.24 ms)</td><td><strong>85.66%</strong> (42,770 tok/s)</td><td>+7.19 ms (+8.12%)</td><td>6 / 600 steps</td></tr>
            <tr><td><code>slm-100m</code> (M=16)</td><td>14,548</td><td>87.62%</td><td>78.23% (+18.70 ms)</td><td><strong>85.54%</strong> (12,444 tok/s)</td><td>+3.33 ms (+2.06%)</td><td>16 / 1,600 steps</td></tr>
            <tr><td><code>slm-250m</code> (M=36)</td><td>6,721</td><td>88.24%</td><td>77.11% (+25.00 ms)</td><td><strong>86.39%</strong> (5,806 tok/s)</td><td>+3.62 ms (+2.09%)</td><td>36 / 3,600 steps</td></tr>
            <tr><td><code>slm-500m</code> (M=73 w / 217 w+opt)</td><td>3,901</td><td>93.02%</td><td>82.43% (+36.46 ms)</td><td><strong>89.91%</strong> (3,508 tok/s)</td><td>+9.86 ms (+3.49% / +3.06% @217)</td><td>73 / 217 steps @1</td></tr>
            <tr><td><code>slm-1b</code> (M=149 w / 444 w+opt)</td><td>2,210</td><td>98.66%</td><td>92.95% (+28.88 ms)</td><td><strong>96.56%</strong> (2,134 tok/s)</td><td><strong>+10.21 ms (+2.17%)</strong></td><td>149 / 444 steps @1</td></tr>
          </tbody>
        </table>
      </div>
    `,
    hashing: `
      <h3>Full-Compartment SHA-256 Boundary Sealing (<code>PinnedParallelHasher</code>)</h3>
      <p class="panel-note">Reused pinned staging buffers + 4-thread SHA-256 over sealed <code>public</code> weights + AdamW moments (<code>exp_avg</code>, <code>exp_avg_sq</code>) achieves <strong>3.44×–4.76×</strong> speedup with identical SHA-256 guarantees. At <code>1.04B</code>, frozen optimizer CPU offload frees <code>4,800.6 MiB</code> VRAM.</p>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Scale</th>
              <th>Sealed Bytes (Weights + Moments)</th>
              <th>Legacy Pageable 1T</th>
              <th>Pinned 1T</th>
              <th>Pinned 4T Parallel</th>
              <th>Speedup vs Legacy</th>
              <th>Non-Crypto GPU Fingerprint</th>
            </tr>
          </thead>
          <tbody>
            <tr><td><code>slm-35m</code></td><td>236.1 MB (M=15)</td><td>187.5 ms (1.23 GB/s)</td><td>121.5 ms</td><td><strong>49.4 ms</strong> (4.67 GB/s)</td><td><strong>3.79×</strong></td><td>15.25 ms</td></tr>
            <tr><td><code>slm-100m</code></td><td>719.4 MB (M=45)</td><td>550.9 ms (1.28 GB/s)</td><td>373.4 ms</td><td><strong>145.0 ms</strong> (4.85 GB/s)</td><td><strong>3.80×</strong></td><td>12.43 ms</td></tr>
            <tr><td><code>slm-250m</code></td><td>1,705.3 MB (M=107)</td><td>1,277.1 ms (1.30 GB/s)</td><td>896.8 ms</td><td><strong>371.5 ms</strong> (4.48 GB/s)</td><td><strong>3.44×</strong></td><td>36.01 ms</td></tr>
            <tr><td><code>slm-500m</code></td><td>3,461.5 MB (M=217)</td><td>2,582.7 ms (1.31 GB/s)</td><td>2,002.3 ms</td><td><strong>700.1 ms</strong> (4.83 GB/s)</td><td><strong>3.69×</strong></td><td>39.94 ms</td></tr>
            <tr><td><code>slm-1b</code> (offloaded)</td><td>7,098.9 MiB (M=444)</td><td>6,002.9 ms (1.15 GB/s)</td><td>4,756.7 ms</td><td><strong>1,261.9 ms</strong> (5.49 GB/s)</td><td><strong>4.76×</strong></td><td>107.16 ms</td></tr>
            <tr><td><code>slm-1b</code> (weights only)</td><td>2,370.3 MiB (M=149)</td><td>—</td><td>—</td><td><strong>464.8 ms</strong> (4.98 GB/s)</td><td>—</td><td>107.16 ms</td></tr>
          </tbody>
        </table>
      </div>
    `,
    isolation: `
      <h3>Matched Baseline Parity, Rademacher Structural Disconnection &amp; Compositional Knowledge</h3>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Experiment</th>
              <th>Baseline / Control</th>
              <th>OpenModel v1.0</th>
              <th>Artifact Source</th>
            </tr>
          </thead>
          <tbody>
            <tr><td><strong>4-Arm + Referee Controls (35M)</strong></td><td>Arm B: <strong>1/8</strong>, Tiwari-IFC: <strong>2/8</strong>, Arm E2 App Wrapper: <strong>4/8</strong> checks (1456.83 med PPL)</td><td>OpenModel: <strong>8/8</strong> checks, <strong>1456.76</strong> med PPL, 0.0 pub drift</td><td><code>referee_baselines_comparison.json</code></td></tr>
            <tr><td><strong>25.0M Token Real Text</strong></td><td>Base: 223.09 → 1,278.15 pub PPL, 541.59 med PPL</td><td><strong>223.09</strong> pub PPL preserved, <strong>144.06</strong> med PPL, 0.0 diff</td><td><code>extended_learning_25m.json</code></td></tr>
            <tr><td><strong>Transition Noninterference</strong></td><td>Counterfactual A vs B worlds on medical</td><td><code>T_P(Z, D_M^A) = T_P(Z, D_M^B)</code> exact (0.0 diff all state)</td><td><code>transition_independence.json</code></td></tr>
            <tr><td><strong>1.04B Rademacher Audit</strong></td><td>Positive ctrl (med vs med): <code>est_frob = 1,631.73</code></td><td>Pub vs 141.6M med: <strong>0/96</strong> connected, <code>est_frob = 0.0</code></td><td><code>scale_1b_validation.json</code></td></tr>
            <tr><td><strong>0-Joint-Train Composition</strong></td><td>4a naive dense sum: <strong>0.5625</strong> 4-way joint acc</td><td>4b scoped KV: <strong>1.000</strong> 4-way acc, <code>denied=True</code>, exact downgrade</td><td><code>compositional_knowledge.json</code></td></tr>
          </tbody>
        </table>
      </div>
    `,
    tamper: `
      <h3>Empirical Tamper Detection Matrix (<code>slm-100m</code>, <code>M=45</code> Shards w/ Optimizer State)</h3>
      <p class="panel-note">Tier 1 (<code>_version</code>) and Tier 2 (rolling SHA-256) complement each other's blind spots, while Tier 3 seals 100% of leaves under a domain-separated Merkle root at boundaries.</p>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Attack / Mutation Scenario</th>
              <th>Tier 1 (<code>_version</code>)</th>
              <th>Tier 2 (Rolling 16MB Sweep)</th>
              <th>Tier 3 (Boundary Merkle Seal)</th>
            </tr>
          </thead>
          <tbody>
            <tr><td><code>in_place_no_grad</code> (<code>p.add_(1e-4)</code>)</td><td><strong>Caught at step 1</strong></td><td>Caught in sweep (≤ 45 audits)</td><td>Caught at boundary</td></tr>
            <tr><td><code>raw_dot_data</code> (<code>p.data.add_(1e-3)</code>)</td><td>Missed (<code>_version</code> bypassed)</td><td><strong>Caught at audit 15</strong> (≤ 45)</td><td><strong>Caught at boundary</strong></td></tr>
            <tr><td><code>mutate_then_restore</code> (<code>add_</code> then <code>copy_</code>)</td><td><strong>Caught at step 1</strong></td><td>Missed (bytes unchanged)</td><td>Missed (bytes unchanged)</td></tr>
            <tr><td>Benign in-place no-op (<code>p.add_(0.0)</code>)</td><td>Fires false alarm (documented)</td><td>Passes (bytes identical)</td><td>Passes</td></tr>
            <tr><td>Monte Carlo spot-check (<code>1/45</code> × 45 draws)</td><td>—</td><td><strong>0.656</strong> empirical vs <code>0.6362</code> exact</td><td>1.000</td></tr>
          </tbody>
        </table>
      </div>
    `,
  };

  const CMD_VIEWS = {
    cpu: {
      title: "CPU Setup + 39 Pytest Tests + OM-R001..OM-R005 Compliance (~60s, no GPU needed)",
      code: `git clone https://github.com/DenzilGreenwood/OpenModel.git
cd OpenModel
pip install -e ".[dev]"

# Run all 39 unit, canary, Jacobian, lifecycle & tiered auditor tests
pytest -v

# Run standalone OM-R001..OM-R005 + BOS + canary compliance suite on CPU
python scripts/verify_openmodel.py --device cpu`,
    },
    gpu: {
      title: "GPU Benchmarks: Tiered Hashing (35M–500M) + Single-GPU 1.04B Validation (slm-1b)",
      code: `# 1. Full 4-scale pinned/parallel hashing + double-buffered async overhead vs. Frozen
python scripts/benchmark_tiered_hashing.py

# 2. Single-GPU 1.04B (slm-1b) validation with frozen-optimizer CPU offload (~14 GiB VRAM for Stage 1)
python scripts/run_1b_validation.py

# 3. 35M matched 4-arm disentanglement (Arm A..D)
python scripts/compare_four_arms.py`,
    },
    paper: {
      title: "Full Empirical v2 Verification Suite (Artifacts written to artifacts/v2_validation/)",
      code: `python scripts/run_differential_analysis.py
python scripts/run_transition_independence.py
python scripts/analyze_canary_margins.py
python scripts/ablate_medical_multiseed.py
python scripts/run_compositional_knowledge.py`,
    },
  };

  const tabPanel = document.getElementById("tab-panel");
  const tabBtns = document.querySelectorAll(".tab-btn");

  function renderResultTab(key) {
    if (!tabPanel) return;
    tabPanel.innerHTML = RESULT_VIEWS[key] || RESULT_VIEWS.scaling;
    tabBtns.forEach((btn) => {
      const active = btn.dataset.tab === key;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });
  }

  tabBtns.forEach((btn) => {
    btn.addEventListener("click", () => renderResultTab(btn.dataset.tab));
  });
  renderResultTab("scaling");

  const cmdTitle = document.getElementById("cmd-title");
  const cmdBlock = document.getElementById("cmd-block");
  const cmdBtns = document.querySelectorAll(".cmd-tab");
  const copyBtn = document.getElementById("copy-cmd-btn");

  function renderCmdTab(key) {
    const item = CMD_VIEWS[key] || CMD_VIEWS.cpu;
    if (cmdTitle) cmdTitle.textContent = item.title;
    if (cmdBlock) cmdBlock.textContent = item.code;
    cmdBtns.forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.cmd === key);
    });
  }

  cmdBtns.forEach((btn) => {
    btn.addEventListener("click", () => renderCmdTab(btn.dataset.cmd));
  });
  renderCmdTab("cpu");

  if (copyBtn && cmdBlock) {
    copyBtn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(cmdBlock.textContent || "");
        const prev = copyBtn.textContent;
        copyBtn.textContent = "Copied!";
        setTimeout(() => {
          copyBtn.textContent = prev;
        }, 1600);
      } catch (_) {
        copyBtn.textContent = "Select & Copy";
      }
    });
  }
})();
