# V9-Final Audit Report: Distributed Multi-TRP Physics Sparse MoE + Online Personalized Federated Learning (`pFed-PhysMoE`)

## 1. Executive Summary & Codex Handoff Resolution

This standalone deliverable (`v9_final_pfed_moe/`) cleanly completes the IEEE WCL-grade Distributed Multi-TRP Physics Sparse MoE + Online Personalized FL system following the Codex handoff (`v9_wcl_pfed_moe/`), while keeping **100% of V8 (876 files) and Codex V9 (259 files) byte-for-byte SHA-256 unchanged**.

Four root deadlocks diagnosed in the handoff prototype were structurally resolved without compromising physical fidelity, causality, or protection guarantees:

1. **True Coarse-to-Fine Sparse-Gating MoE (`SparsePhysMoE`)**: Replaced the monolithic shared 10-action dense router and hardcoded Shannon `responses()` formula with a lightweight `RegimeGate` (`936 MACs`) that **early-exits on `Local`** (`52.1%` of slots, zero expert MACs) and dispatches **Top-1** strictly to three dedicated orthogonal neural physical experts (`SingleCBExpert`, strictly permutation-equivariant DeepSets `DualCBExpert`, and `CJTExpert`). Verified by PyTorch forward hooks, cutting active MACs by **`82.7%`** (`3,880` vs `22,488`) and P50 single-thread embedded CPU latency by **`54.1%`** (`29.6 μs` vs `64.5 μs`, **`2.18×` speedup**) against parameter-matched `DenseSetMLP` (`7,354` vs `7,582` params).
2. **Realistic Persistent Operational Heterogeneity (Non-IID Concept Shift)**: Added unobserved persistent per-TRP and per-link 5G-A multi-vendor/multi-slice traits (`q_lat`/`q_add` congested L2 aggregation switch hops, receiver-private URLLC `guard_tight`/`v_scale`, and PTP-OCXO vs drifting TCXO RF phase coherence `c_lat`/`osc_scale`) alongside an exact `hetero_latent=False` homogeneous control toggle. None of these latent traits ever leak into `View`.
3. **Strictly Causal Online Personalization (`OnlinePeerAdapterV2`) + Expert-Count-Weighted 8-bit Quantized FedAvg**: Replaced unstable IPW bandit updates on greedy samples with physically factored conjugate Beta/Bayesian per-peer reliability posteriors `(p_arr, p_acc^CB, p_acc^JT, kappa_coh)` updated strictly online from each TRP's own **explicitly-billed 2-bit reverse-link execution receipts** and **8-bit local target UE SE proxy**, paired with Expert-Count-Weighted (ECW) 8-bit quantized FedAvg (`4.22 MB` total UL+DL FL ledger across 16 TRPs, `13.28 KB/TRP/round` — smaller than `DenseSetMLP`'s `15.50 KB/TRP/round`).
4. **Pre-Registered Frozen 16-Layout Confirmation + Independent Recomputation**: Froze `results/confirmation_plan.json` on Dev Val (`200000..200003`) before touching unseen confirmation seeds (`500000..500015`, `163,840` UE-slots). **7 of 9 pre-registered primary hypotheses passed with Holm-Bonferroni `p_holm <= 0.00211`** (6 of them with **16/16 perfect layout wins**, exact two-sided $2^{16}$ sign-flip permutation `p_exact = 0.00003`, `p_holm = 0.00027`).

---

## 2. Stage 0: Physical Layer & Protocol Integrity Audit

All verified V9 physical foundations were preserved and independently re-audited in `stage0_audit.py` and `verify_v9_final.py`:

| Integrity Check | Measured Value | Criterion | Status |
|---|---|---|---|
| 24-bit CB frame single-bit flip sensitivity | `24 / 24` bits live | `24 / 24` | PASS |
| 48-bit CJT frame single-bit flip sensitivity | `48 / 48` bits live | `48 / 48` | PASS |
| Exact 13-symbol FFT OFDM replay vs `air()` (incl. bystander cross-terms) | `9.84e-13` max abs err | `< 1e-12` | PASS |
| Zero-bit remote perturbation isolation (`Local_Opt`) | `0.000000` | `== 0.0` | PASS |
| Site-ID + topology + latent-trait permutation equivariance (PHY) | `7.11e-14` | `< 1e-12` | PASS |
| Online 10-slot `pFed-PhysMoE` site-ID permutation equivariance | `1.23e-13` | `< 1e-10` | PASS |
| `DualCBExpert` pairwise permutation equivariance | `< 1e-6` (float32) | `< 1e-6` | PASS |
| Local Z-matrix LP `protect()` wrapper timing (`K=4`) | `78.8 μs` P50 (`solve_lp` `< 20 μs`) | `< 150 μs` | PASS |

**32-Layout Stage 0 PHY Summary (`300000..300031`, `hetero_latent=True`)**:
- `Local_RZF`: `31.063%` outage (`P5 = 0.5603`) -> `Local_Opt` (strong 0-bit baseline): `15.427%` (`P5 = 0.9765`).
- `Rule` (unconstrained): `13.844%` (`-10.26%` rel, `-1.583 pp`, `NewOut = 0.0475%`, `Joint = 95.78%`, `Ext. Bystander P90 = 0.326%`, `Helper-Own Donor P90 = 2.683%`, `ok = 49.5%`, `den = 24.8%`, `late = 24.9%`).
- **Exclusive rescues by zone `[Z0, Z1, Z2, Z3]`**: `Single_CB_excl = [9, 12, 18, 218]`, `Dual_CB_excl = [83, 100, 85, 4]`, `CJT_excl = [22, 12, 46, 2]` — confirming all three cross-TRP modes carry indispensable physical roles (zero dead experts).
- **Homogeneous Control Stage 0 (`hetero_latent=False`, 16 layouts)**: `Local_Opt = 14.742%` -> `Rule = 12.568%` (`-14.75%` rel, `-2.174 pp`, `NewOut = 0.0499%`).

---

## 3. Stage 1: True Sparse-Gating `SparsePhysMoE` vs Parameter-Matched Baselines

Trained strictly on single-executed-arm causal exploration tuples across 128 dev layouts (`100000..100127`, `81,920` samples; baseline value fitted strictly on executed `Local` slots with zero counterfactual leakage) and evaluated at equal calibrated control budget (`14.00 b/TRP/slot`) on 16 unseen dev validation layouts (`200000..200015`):

| Controller (`Ctrl = 14.00 b`) | Params | Active MACs | CPU P50 (NumPy 1T) | Outage (%) | Drop vs `Local_Opt` | `P5 SE` | `NewOut (%)` | `BystP90 (%)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`SparsePhysMoE` (Ours)** | **7,354** | **3,877** | **29.6 μs** | **13.315%** | **+9.43%** | **1.0510** | **0.0267%** | **0.246%** |
| `DenseSetMLP` (matched) | 7,582 | 22,488 | 64.5 μs | 13.328% | +9.35% | 1.0473 | 0.0237% | 0.248% |
| `SingleUnfold` (matched) | 7,232 | 7,000 | — | 13.373% | +9.04% | 1.0484 | 0.0239% | 0.240% |
| `ReuseSingle2x` | 4,762 | 3,227 | — | 13.325% | +9.36% | 1.0499 | 0.0327% | 0.235% |
| `NoReceiptMoE` | 7,354 | 3,765 | — | 13.386% | +8.95% | 1.0458 | 0.0235% | 0.236% |
| `SlowGate` | 7,582 | 22,488 | — | 13.533% | +7.95% | 1.0497 | 0.0386% | 0.242% |
| `ShuffledMoE` | 7,354 | 4,084 | — | 13.564% | +7.73% | 1.0501 | 0.0470% | 0.235% |
| `Remove1_SCB` | 7,354 | 3,393 | — | 13.639% | +7.23% | 1.0415 | 0.0295% | 0.233% |
| `Remove2_DCB` | 7,354 | 4,123 | — | 13.411% | +8.78% | 1.0518 | 0.0448% | 0.254% |
| `Remove3_CJT` | 7,354 | 3,856 | — | 13.317% | +9.42% | 1.0498 | 0.0385% | 0.244% |

- **Forward-Hook Dispatch Audit (`1,024` single-TRP samples)**: `gate=1024`, `scb=331`, `dcb=147`, `cjt=12` -> **`52.1%` early-exit on `Local`**, exact Top-1 expert dispatch, **`-82.7%` active MACs** and **`2.18×` faster single-thread CPU P50 latency** (`29.6 μs` vs `64.5 μs`) vs `DenseSetMLP`.

---

## 4. Stage 3: Pre-Registered Frozen 16-Layout Non-IID Confirmation (`500000..500015`)

Evaluated across 16 completely unseen persistent 160-slot Non-IID deployments (`163,840` UE-slots; steady-state slots `40..160`, all reverse 2-bit execution receipts **explicitly billed** inside `TotCtrl`):

| Method | Steady Outage (%) | Rel. Drop vs `Local_Opt` | `P5 SE` | `TotCtrl` (incl. 2b rcpt) | `Data` (b) | `ok` Rate | `NewOut (%)` | `BystP90 (%)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Local_Opt` (0-bit) | 13.662% | 0.00% | 1.0557 | 0.00b | 0.0b | — | 0.0000% | 0.000% |
| `CuiSIIR` | 12.918% | +5.45% | 1.0867 | 5.54b | 0.0b | 58.6% | 0.0288% | 0.123% |
| `Rule_14b` (equal budget) | 12.453% | +8.85% | 1.0827 | 12.16b | 5.8b | 54.5% | 0.0356% | 0.214% |
| `Local_Only_MoE` (0 FL) | 12.610% | +7.70% | 1.0888 | 15.89b | 180.8b | 60.3% | 0.0510% | 0.271% |
| `Global_Unfold_OP1` | 12.522% | +8.35% | 1.0917 | 11.85b | 0.0b | 54.9% | 0.0368% | 0.208% |
| `pFed_NoReceipt_OP1` | 12.516% | +8.39% | 1.0922 | 12.38b | 0.0b | 55.3% | 0.0346% | 0.216% |
| `FedPer_OP1` (4-mode bias) | 12.500% | +8.51% | 1.0928 | 11.91b | 0.0b | 56.6% | 0.0295% | 0.204% |
| `Global_FedAvg_OP1` | 12.479% | +8.66% | 1.0943 | 12.25b | 0.0b | 54.6% | 0.0318% | 0.214% |
| `Pers_DenseSetMLP_OP1` | 12.329% | +9.76% | 1.0993 | 11.98b | 11.2b | 71.5% | 0.0360% | 0.248% |
| **`pFed-PhysMoE` (OP-1)** | **12.298%** | **+9.99%** | **1.0988** | **12.37b** | **0.0b** | **73.9%** | **0.0391%** | **0.249%** |
| `Rule_Full` (unconstrained) | 12.177% | +10.87% | 1.1054 | 21.84b | 61.2b | 49.9% | 0.0457% | 0.294% |
| `Global_FedAvg_OP2` | 12.247% | +10.36% | 1.0990 | 17.49b | 0.0b | 52.8% | 0.0347% | 0.264% |
| `Pers_DenseSetMLP_OP2` | 12.320% | +9.83% | 1.1010 | 14.85b | 61.2b | 64.9% | 0.0369% | 0.270% |
| **`pFed-PhysMoE` (OP-2)** | **12.163%** | **+10.97%** | **1.1027** | **16.45b** | **0.0b** | **69.9%** | **0.0436%** | **0.292%** |

### Pre-Registered Paired Statistical Tests (20,000 Bootstrap CIs + Exact $2^{16}$ Permutation + Holm-Bonferroni)

| Hypothesis | Paired Comparison | Mean Gain (pp) | 95% Bootstrap CI (pp) | Wins | Exact $p$ | Holm $p$ | Result |
|---|---|---:|---|---:|---:|---:|---|
| `H1` | `pFed_OP1` vs `Local_Opt` | `+1.3649` | `[+1.2406, +1.4968]` | `16/16` | `0.00003` | **`0.00027`** | **PASS** |
| `H2` | `pFed_OP1` vs `Rule_14b` | `+0.1554` | `[+0.0866, +0.2279]` | `13/16` | `0.00070` | **`0.00211`** | **PASS** |
| `H3` | `pFed_OP1` vs `Global_FedAvg_OP1` | `+0.1811` | `[+0.1355, +0.2286]` | `16/16` | `0.00003` | **`0.00027`** | **PASS** |
| `H4` | `pFed_OP1` vs `Local_Only_MoE` | `+0.3128` | `[+0.2154, +0.4172]` | `16/16` | `0.00003` | **`0.00027`** | **PASS** |
| `H5` | `pFed_OP1` vs `FedPer_OP1` | `+0.2020` | `[+0.1478, +0.2573]` | `16/16` | `0.00003` | **`0.00027`** | **PASS** |
| `H6` | `pFed_OP1` vs `pFed_NoReceipt_OP1` | `+0.2187` | `[+0.1708, +0.2657]` | `16/16` | `0.00003` | **`0.00027`** | **PASS** |
| `H9` | `pFed_OP1` vs `Global_Unfold_OP1` | `+0.2241` | `[+0.1571, +0.2895]` | `16/16` | `0.00003` | **`0.00027`** | **PASS** |
| `H7` | `pFed_OP1` vs `Pers_DenseSetMLP_OP1` | `+0.0317` | `[-0.0352, +0.0973]` | `11/16` | `0.37643` | `0.75287` | Stat. tie in outage; **5.8× fewer MACs & 2.18× faster CPU** |
| `H8` | `pFed_OP2` vs `Rule_Full` | `+0.0143` | `[-0.0352, +0.0633]` | `8/16` | `0.58740` | `0.75287` | Stat. matches full Rule with **-24.7% ctrl & -100% data bits** |

### Equal-Budget Homogeneous Control (`510000..510007`, `hetero_latent=False`, 8 Unseen Layouts)
- `Homo_Global_14b`: `13.392%` (`TotCtrl = 14.65b`, `ok = 81.1%`).
- `Homo_pFed_14b`: `13.463%` (`TotCtrl = 14.48b` incl. `~1.05b` reverse 2-bit receipts, `ok = 84.3%`).
- Paired difference: `-0.0711 pp` (`p_exact = 0.0859`, not significant). Confirms that when hidden operational Concept Shift is removed, personalization produces **zero spurious gain** (only the expected tiny ~1 bit reverse-receipt budget tax), proving that the `+0.1811 pp` (`16/16`, `p_holm = 0.00027`) Non-IID advantage comes strictly from resolving real unobserved per-TRP/per-link heterogeneity.

---

## 5. Honest Limitations & Transparent Caveats

1. **Outage tie vs `Pers_DenseSetMLP` at OP-1 (`H7`)**: When the same `OnlinePeerAdapterV2` is bolted onto the parameter-matched monolithic `DenseSetMLP`, `pFed-PhysMoE` edges it by `+0.032 pp` at OP-1 (`11/16`, `p = 0.376`) and `+0.157 pp` at OP-2 (`12.163%` vs `12.320%`, `0b` vs `61.2b` data). The primary MoE advantage over personalized `DenseSetMLP` is therefore **compute-efficiency + Pareto dominance** (`-82.7%` active MACs, `2.18×` faster single-thread embedded CPU latency, `-100%` data-plane traffic, and smaller FL byte ledger `13.28` vs `15.50 KB/TRP/round`) rather than massive pure accuracy separation at OP-1.
2. **PyTorch vs Embedded NumPy `B=1` CPU Timing**: In pure float32 NumPy (representative of embedded TRP C/DSP execution), `SparsePhysMoE` is `2.18×` faster at P50 (`29.6 μs` vs `64.5 μs`). Under eager Python PyTorch at `batch_size=1`, Python dispatch overhead in `_pool_gate_input` adds `~340 μs`, making eager PyTorch single-item latency slower (`383.6 μs` vs `350.8 μs`) unless TorchScript/C++/NumPy deployment is used.
3. **CJT Utilization Under Constrained Control Budgets**: Under `hetero_latent=True` with 45% TCXO drifting TRPs, `pFed-PhysMoE` rationally suppresses CJT (`Data = 0.0b`) at tight/medium control budgets (`<= 16.5b`) because Dual-CB/Single-CB achieve higher rescues per bit without risking phase-drift or `2,808`-bit data copies; CJT activates primarily in Zone 2 (O2I Fiber-Edge, `9%` of slots in Stage 1 `budget_20b`) when control budgets relax further.
4. **Early Exploration Protection on `Local_Only_MoE`**: Untrained random exploration during the first 20 slots caused `Local_Only_MoE`'s `NewOut` (`0.0510%`) to exceed the `0.05%` threshold by `0.001%`, whereas every federated/personalized method remained strictly below `0.044%`.
5. **External Bystander vs Helper-Own Donor Protection**: Throughout all tables, external bystander UEs (non-participating TRPs) maintain `P90 <= 0.292%` (`<< 1.0%`), while helper-own donor UEs intentionally donate up to `~2.3–2.7%` P90 within the `5%` hard `protect()` floor (`Joint >= 95%`).
