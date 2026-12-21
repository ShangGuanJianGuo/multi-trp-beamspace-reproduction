# V12-WCL Final Audit Report: Budget-Aware Federated Mixture-of-Experts for Distributed Multi-TRP Interference Coordination

- **Workspace**: `v12_wcl_final/` (Paper-Ready Final Freeze; zero retraining of frozen 4-fold expert weights)
- **Frozen Confirmation Pools**: `32` unseen primary layouts (`900000..900031`, 160 slots, steady `[40, 160)`, **239,760** active UE-slots, `34,466` Local_Opt failures) + `16` unseen two-shock dynamic layouts (`920000..920015`, 200 slots, Shock 1 @ `t=90`, Shock 2 @ `t=140`).
- **Statistical Protocol**: All neural evaluations average across `4` independently trained disjoint 32-layout folds (`100000..100127`, `mean +/- fold_sd`) with layout-level paired nonparametric inference (50,000-iteration random sign-flip permutation for `n=32`, exact exhaustive $2^{16}$ sign-flip for `n=16`, 10,000-draw paired bootstrap 95% CI, Wilcoxon signed-rank, and Holm-Bonferroni correction). All statistical checks are independently recomputed in pure NumPy/SciPy (`stats_v12.py`) from `results/confirm_raw_v12.npz`.
- **Immutable Archive Guarantee**: All 6 prior archives — V8 (`876`), Codex V9 (`259`), V9-Final (`47`), V10 (`48`), V10.1 (`56`), and V11 (`90`) — remain 100% byte-for-byte untouched and verified by `verify_v12.py --check`.

---

## 1. Resolution of All 5 P0 Hard Audit Items & 2 Added Discriminator Controls

| ID | V11 Audit Finding | V12 Exact Fix & Verification |
|---|---|---|
| **P0-1** | `step3_distill_and_ablations.py:216` read legacy 3-class `gate.fc1/fc2/head` keys (`KeyError`). | Deleted legacy NumPy inference; unified single canonical `numpy_cascade_infer_one()` in `models_v11.py` shared by Step 3 & Step 3B; fixed per-fold PyTorch gate seed; verified **`396/396` (100%) exact NumPy == PyTorch action & tier parity** (`unit_tests_v12.py` + `step1_v12_dev_prep.json`). |
| **P0-2** | `step4_confirm_unseen_v11.py:469` used `np.interp` without bounds checking (7 out-of-range rule layouts substituted endpoints). | Replaced with `_per_layout_interp_strict()` returning `NaN` outside `[min(xs), max(xs)]`. `paired_stats()` filters strictly finite pairs and reports exact valid layout count `n` (`n=27` for `Rule_Adapt` at `5.5b`; `n=30` for `Rule_Single` at `10.5b`; zero out-of-range extrapolation). |
| **P0-3** | `models_v11.py:584` recomputed the 1st neighbor in Dual-CB (`+1,688 MACs`) and counted `e_proj` once instead of twice (`+240 MACs`). | Cached and reused the 1st-neighbor `SingleCBExpert` output in both PyTorch and NumPy paths; added `2x e_proj` (`+240 MACs`) and executed exact B1 candidates in `force_full=True`. Verified **`0.0`-MAC discrepancy** against live PyTorch `nn.Linear` forward hooks across `MoE_Sparse`, `MoE_Full`, `MoE_HeadFT`, `Dense_Param`, `Dense_Compute`, and `Logistic` (`unit_tests_v12.py` Test 4). |
| **P0-4** | Receipt ablations passed a `25-bit` Bellman table to `0-bit (24b)` & `2-bit (26b)` runs; Dual receipt correlation depended on arrival order. | Fitted dedicated `unit=24`, `unit=25`, and `unit=26` finite-horizon value tables (`discount=0.96` applied consistently in both recursion and `marginal_costs`); made `OnlinePeerAdapterV4` Dual-CB correlation strictly invariant to packet arrival order (verified in `unit_tests_v12.py` Test 3). |
| **P0-5** | V11 compared Sparse main model against Full-Compute Dual/FL ablations (gate confounding). | Separated ablations into three strictly controlled families: (A) **All Full-Compute (`sparse_gate=False`)** for architecture, Dual structure, and FL; (B) **Isolated Sparse vs. Full** gate comparison; (C) **Matched-Unit Receipt** ablations (`sparse_gate=True`). |
| **Exp 1** | Bellman DP lacked a dev-tuned non-zero Fixed-Price and Credit-Only pricing comparator. | Added **same-weight, Full-Compute** `Greedy (0)` vs. `Dev-Optimal FixedPrice (1-param & 2-param)` vs. `Credit-Only DP` vs. `Full Bellman (Credit+Load)` across 6 policer cells. At primary `B14_C104`, Bellman beats 1P FixedPrice (`-0.0462 pp, p_holm=0.0001`), 2P FixedPrice (`-0.0333 pp, p_holm=0.0001`), and Credit-Only (`-0.0309 pp, p_holm=0.0001`). |
| **Exp 2** | Same-MoE Single-Only vs. Dual-Allowed net benefit was not isolated. | Evaluated identical frozen MoE weights restricted to `{Local, Single}` (with its own fitted Single-Only Bellman table) vs. Dual-Allowed across 6 policer cells, cleanly mapping the budget crossover from tight/shallow buckets (`B8, C52`: automatic throttling, `n.s.`) to deeper/larger budgets (`B14_C208`: `-0.0232 pp, p_holm=0.0055`; `B26_C104`: `-0.0393 pp, p_holm=0.0001`). |

---

## 2. System Scope, Information Boundaries & Final Model Calibration

1. **Frozen B1 Decision Scope**: Target UE selection (`power_v11.py`), candidate peer ranking (`rules_v11.py`), and continuous interference-reduction strength (`frontend_v11.py`) are deterministic physical rules. The neural MoE learns calibrated crossing probabilities `(q0, qS, qD)` using physics-inspired probability approximations (rate-margin/aging-width sigmoid cues anchored on online peer execution log-odds) and decides **whether to coordinate (`Local` vs. `Single-CB` vs. `Dual-CB`)** under finite-horizon empirical opportunity costs.
2. **Explicit Offline vs. Online Information Boundaries**:
   - *Offline development phase*: Simulated layouts (`100000..100127`) are used for centralized group-level suppression calibration (`group_cal`, using receiver-side continuous suppression estimates), layout-level cross-fitted OOF teacher generation for sparse gate labels and finite-horizon empirical opportunity-cost tables (`H=6`, `discount=0.96`, up to 4,000 draws per load bin), and 16-round 8-bit quantized federated expert training (`3.29 MB` total UL+DL across 16 TRPs per fold).
   - *Online deployment phase*: Strictly distributed per-TRP inference using only local CSI, 1-bit asynchronous execution receipts (`ack1`, 25/50 billed bits), local token-bucket credit $c_t$, and local empirical load bin $h_t$.
3. **Final `group_cal` 4-Fold Held-Out Calibration Over Full Actionable Interval `[0, 1.78)`** (`step1_v12_dev_prep.json`, Brier = `0.1597` / exact held-out `n = 42,705` per fold):

| Predicted-SE Bin | Mean Held-Out `n` | Overall Bias (`pred - y`) | Local Bias | Single Bias | Dual Bias |
|---|---:|---:|---:|---:|---:|
| `deep (< 1.15)` | 9,673 | `-0.0067` | `-0.0014` | `-0.0123` | `-0.0105` |
| `below [1.15, 1.35)` | 7,459 | `-0.0114` | `-0.0207` | `+0.0030` | `-0.0207` |
| `weak [1.35, 1.50)` | 7,018 | `-0.0044` | `-0.0109` | `-0.0026` | `-0.0018` |
| `at_risk [1.50, 1.78)` | 18,556 | `-0.0056` | `-0.0037` | `-0.0014` | `-0.0139` |
| `marginal [1.35, 1.78)` | 25,574 | `-0.0053` | `-0.0054` | `-0.0017` | `-0.0105` |
| **`whole_actionable [0, 1.78)`** | **42,705** | **`-0.0067`** | **`-0.0064`** | **`-0.0026`** | **`-0.0124`** |

*(Historical Step-0 note on V10.1 `800000..800015`: V10.1's Sparse MoE exhibited `2,938` trigger disagreements vs. the 1-bit rule in `at_risk [1.50, 1.78)`; swapping only the trigger module accounted for `+0.1622 pp` / `-194` net rescues on those 16 layouts, with cross-module interactions present across the 4 swaps.)*

---

## 3. Unseen Confirmation Results (`900000..900031`, 32 Layouts, 239,760 Active UE-Slots)

Baseline `Local_Opt` (0 bit): Outage = **`14.3597%`** (`34,466` outages).

### 3.1 Regime II: Per-TRP Token-Bucket Policer & Exact Hook-Verified MACs (7 Cells + Fading-Surge Stress)

| Policer Cell | Pre-Committed Rule (Outage / Billed Bits) | `MoE_Sparse_Bell` (Outage ± sd / Billed / Wire / Hook MACs) | `MoE - Rule` (pp) | 95% CI | `p_holm` | Wins/32 |
|---|---|---|---:|---|---:|---:|
| **`B8, C=104`** | `Rule_Single_378` (13.7486% / 5.34b) | **13.6941% ± 0.0079** / 5.72b / 5.70b / **2,994** | **`-0.0545`** | `[-0.0772, -0.0319]` | **`0.00060`** | **24/32** |
| **`B14, C=52` (Joint Win)** | `Rule_Single_010` (13.5167% / 8.30b) | **13.4758% ± 0.0100** / **8.08b** / **8.05b** / **3,657** | **`-0.0409`** | `[-0.0596, -0.0225]` | **`0.00120`** | **26/32** |
| **`B14, C=104` (Primary)** | `Rule_Single_378` (13.4413% / 7.61b) | **13.3895% ± 0.0074** / 9.31b / 9.28b / **3,668** | **`-0.0518`** | `[-0.0736, -0.0316]` | **`0.00014`** | **25/32** |
| **`B14, C=208`** | `Rule_Single_378` (13.4142% / 7.88b) | **13.3549% ± 0.0053** / 9.86b / 9.83b / **3,279** | **`-0.0593`** | `[-0.0815, -0.0378]` | **`0.00014`** | **26/32** |
| `B20, C=52` | `Rule_Single_010` (13.2522% / 10.42b) | 13.2405% ± 0.0074 / 10.75b / 10.72b / 3,813 | `-0.0117` | `[-0.0266, +0.0029]` | `0.35573` | 19/32 |
| `B20, C=104` | `Rule_Single_010` (13.1971% / 10.87b) | 13.1948% ± 0.0040 / 11.99b / 11.95b / 4,310 | `-0.0023` | `[-0.0170, +0.0117]` | `0.77740` | 15/32 |
| `B26, C=104` | `Rule_Adapt_010` (13.0777% / 13.40b) | 13.0714% ± 0.0085 / 15.25b / 15.17b / 4,824 | `-0.0063` | `[-0.0175, +0.0044]` | `0.53735` | 16/32 |
| **Fading Surge `B14`** | `Rule_Single_010` (13.5032% / 9.67b) | **13.4512% ± 0.0076** / 9.98b | **`-0.0520`** | `[-0.0725, -0.0315]` | `p=0.00006` | **26/32** |
| **Fading Surge `B20`** | `Rule_Res2_010` (13.3088% / 12.61b) | **13.2814% ± 0.0081** / 12.92b | **`-0.0274`** | `[-0.0430, -0.0118]` | `p=0.00260` | **21/32** |

- **Joint Reliability + Overhead Improvement (`B14, C=52`)**: Alongside the primary `B14, C=104` point (`-0.0518 pp`, `p_holm=0.00014`, `+22.3%` billed bits under the same per-TRP bucket), the shallow bucket `B14, C=52` simultaneously lowers outage by **`-0.0409 pp`** (`26/32` wins, `p_holm=0.00120`) AND reduces billed control overhead by **`2.63%`** (`8.08b` vs. `8.30b`; wire bits `8.05b` vs. `8.27b`).

### 3.2 Discriminator Exp 1: Pricing Ablation (Same Frozen MoE Weights, Full-Compute)

Evaluates the exact same frozen 4-fold `BudgetPhysMoE` weights (`sparse_gate=False`) under four pricing mechanisms: `Greedy (0)`, `Dev-Optimal FixedPrice` (1-param $\lambda^*$ per cell, plus 2-param $(\lambda_1^*, \lambda_2^*)$ at `B14_C104` tuned strictly on dev `220000..220015`), `Credit-Only DP` (`n_hbins=1`), and `Bellman DP` (credit + load, `H=6, discount=0.96`):

| Policer Cell | `Bellman Full` | vs. `Greedy (0)` | vs. `FixedPrice (1P)` | vs. `FixedPrice (2P)` | vs. `Credit-Only DP` |
|---|---:|---|---|---|---|
| **`B8, C=104`** | 13.6973% | **`-0.1598 pp`** (`ph=0.0001`) | **`-0.0457 pp`** (`ph=0.0002`) | — | `-0.0073 pp` (`ph=0.3288`, n.s.) |
| **`B14, C=52`** | 13.4770% | **`-0.0949 pp`** (`ph=0.0001`) | **`-0.0411 pp`** (`ph=0.0001`) | — | `-0.0093 pp` (`ph=0.1925`, n.s.) |
| **`B14, C=104`** | **13.3965%** | **`-0.1352 pp`** (`ph=0.0001`, `31/32`) | **`-0.0462 pp`** (`ph=0.0001`, `30/32`) | **`-0.0333 pp`** (`ph=0.0001`, `26/32`) | **`-0.0309 pp`** (`ph=0.0001`, `26/32`) |
| **`B14, C=208`** | 13.3667% | **`-0.1489 pp`** (`ph=0.0001`) | **`-0.0338 pp`** (`ph=0.0001`) | — | **`-0.0311 pp`** (`ph=0.0001`) |
| **`B20, C=104`** | 13.1897% | **`-0.0675 pp`** (`ph=0.0001`) | **`-0.0298 pp`** (`ph=0.0001`) | — | `-0.0068 pp` (`ph=0.1793`, n.s.) |
| `B26, C=104` | 13.0545% | `-0.0101 pp` (`ph=0.1438`, n.s.) | `-0.0110 pp` (`ph=0.1438`, n.s.) | — | `-0.0023 pp` (`ph=0.5272`, n.s.) |

*(Under Sparse-Gate mode at `B14_C104`, `MoE_Sparse_Bell (13.3895%)` likewise beats `Greedy0_Sparse (-0.0481 pp, p=0.00002, 30/32)`, `FixedPrice_Sparse (-0.0352 pp, p=0.00004, 25/32)`, and `CreditOnly_Sparse (-0.0157 pp, p=0.00116, 21/32)`.)*

### 3.3 Discriminator Exp 2: Same-MoE Single-Only vs. Dual-Allowed (Full-Compute)

| Policer Cell | `Dual-Allowed` (`n_dual/32`) | `Single-Only` (Own Single DP) | `Dual - SingleOwn` | 95% CI | `p_perm` / `p_holm` | Wins/32 |
|---|---:|---:|---:|---|---:|---:|
| `B8, C=104` | 13.6973% (904) | 13.6977% | `-0.0004 pp` | `[-0.0108, +0.0104]` | `0.9384` / `1.0000` | 15/32 |
| `B14, C=52` | 13.4770% (487) | 13.4753% | `+0.0017 pp` | `[-0.0063, +0.0102]` | `0.6943` / `1.0000` | 16/32 |
| `B14, C=104` | 13.3965% (1,959) | 13.4084% | `-0.0119 pp` | `[-0.0208, -0.0024]` | `0.0197` / `0.0790` | 20/32 |
| **`B14, C=208`** | **13.3667%** (3,076) | 13.3899% | **`-0.0232 pp`** | `[-0.0362, -0.0107]` | `0.0011` / **`0.0055`** | **23/32** |
| `B20, C=104` | 13.1897% (3,540) | 13.1913% | `-0.0016 pp` | `[-0.0186, +0.0150]` | `0.8542` / `1.0000` | 15/32 |
| **`B26, C=104`** | **13.0545%** (6,265) | 13.0938% | **`-0.0393 pp`** | `[-0.0528, -0.0254]` | `0.00002` / **`0.00012`** | **27/32** |

**Physical Interpretation**: Under severe scarcity (`B8` or shallow `C=52`), Bellman automatically throttles Dual-CB so it matches Single-Only without starvation loss; as burst headroom (`C=208`) or refill (`B=26`) rises, Dual-CB unlocks statistically significant additional outage reduction (`-0.023 to -0.039 pp, p_holm <= 0.0055`).

### 3.4 Strictly Controlled Ablation Families at Primary `B14, C=104` (P0-4 & P0-5)

#### Family A — Full-Compute Architecture, Dual Structure & FL (ALL `sparse_gate=False`, Zero Gate Confounding)
Reference: `MoE_Full_Bell` = `13.3965%`, `9.64b`, `ok=74.33%`, exact hook-verified **`4,858` feas MACs**.

| Variant (`sparse_gate=False`) | Outage (%) | Billed Bits | Hook MACs | `MoEFull - Variant` | 95% CI | `p_perm` | **`p_holm`** |
|---|---:|---:|---:|---:|---|---:|---:|
| **`Dense_Param`** (`6,380p`) | 13.4130% | 9.86 | 6,296 | **`-0.0165 pp`** | `[-0.0268, -0.0061]` | `0.00412` | **`0.01236`** |
| **`Dense_Compute`** (`4,072p`) | 13.4204% | 9.94 | 4,016 | **`-0.0239 pp`** | `[-0.0338, -0.0139]` | `0.00010` | **`0.00050`** |
| **`Logistic`** (`749p`) | 13.4352% | 10.16 | 742 | **`-0.0386 pp`** | `[-0.0527, -0.0247]` | `0.00006` | **`0.00036`** |
| **`FL_LocalPriv`** (No FL) | 13.4635% | 9.41 | 4,974 | **`-0.0670 pp`** | `[-0.0793, -0.0548]` | `0.00002` | **`0.00016`** |
| **`FL_HeadFT`** (FedAvg + Local Head FT) | 13.4661% | 9.07 | 5,058 | **`-0.0695 pp`** | `[-0.0815, -0.0574]` | `0.00002` | **`0.00016`** |
| `FL_StdFedAvg` (Unweighted FedAvg) | 13.3981% | 9.64 | 4,829 | `-0.0016 pp` | `[-0.0059, +0.0025]` | `0.40999` | `0.40999` (n.s.) |
| **`Dual_IndepProd`** ($\psi=0$) | 13.4037% | 9.71 | 4,805 | **`-0.0072 pp`** | `[-0.0120, -0.0024]` | `0.00482` | **`0.01236`** |
| **`Dual_Direct`** (No 4-state LoTP) | 13.4066% | 9.72 | 4,786 | **`-0.0101 pp`** | `[-0.0155, -0.0046]` | `0.00080` | **`0.00320`** |

- **Pure-FedAvg Control**: Even replacing expert-count weighting with standard unweighted `FL_StdFedAvg`, the physical MoE still beats `Dense_Param (-0.0149 pp, p=0.018)`, `Dense_Compute (-0.0223 pp, p=0.00042)`, `Logistic (-0.0371 pp, p=0.00010)`, and `FL_LocalPriv (-0.0654 pp, p=0.00002, 30/32)`. Expert-count weighting vs. standard FedAvg is statistically equivalent (`-0.0016 pp, p=0.410`) and is NOT claimed as an independent performance contribution.

#### Family B — Isolated Sparse Cascade Gate (`MoE_Sparse_Bell` vs. `MoE_Full_Bell`)
- At `B14_C104`: `MoE_Sparse_Bell = 13.3895%` (`3,668` feas MACs / `1,994` all-slot MACs; tier split `[T0=30.5%, T1=46.6%, T2=22.9%]`) vs. `MoE_Full_Bell = 13.3965%` (`4,858` feas MACs): **`-0.0070 pp` (`CI [-0.0159, +0.0015], p=0.1206`, zero accuracy loss!)**, cutting **`24.5%`** of Full MoE MACs, **`41.7%`** vs. `Dense_Param (6,296)`, and **`8.7%`** below `Dense_Compute (4,016)` with exact `0.0`-MAC hook parity. *(At unconstrained `B26_C104`, sparse gating incurs a small `+0.0169 pp` miss vs. Full because `tau_dual` was calibrated for tight/medium budgets.)*

#### Family C — Matched-Unit Receipt Ablation (ALL `sparse_gate=True`, Exact `unit=24/25/26` Value Tables)
Reference: `Rcpt_Ack1_u25` (`MoE_Sparse_Bell`, `13.3895%`, `9.31b`, `ok=75.45%`).

| Receipt Protocol (Matched Table Unit) | Outage (%) | Billed Bits | Exec OK (%) | `Ack1 - Variant` | 95% CI | **`p_holm`** |
|---|---:|---:|---:|---:|---|---:|
| **`Rcpt_None0_u24`** (`0-bit, u=24`) | 13.5200% | 9.38 | 53.90% | **`-0.1305 pp`** | `[-0.1604, -0.0996]` | **`0.00008`** |
| `Rcpt_Ack1_Fix3_u25` (`1-bit, fixed t+3`) | 13.3912% | 9.31 | 75.39% | `-0.0017 pp` | `[-0.0049, +0.0014]` | `0.29451` (n.s.) |
| **`Rcpt_Status2_u26`** (`2-bit status, u=26`) | 13.4195% | 9.32 | 75.24% | **`-0.0300 pp`** | `[-0.0445, -0.0155]` | **`0.00036`** |
| **`Rcpt_Quality2_u26`** (`2-bit grade, u=26`) | 13.4138% | 9.30 | 75.50% | **`-0.0243 pp`** | `[-0.0379, -0.0108]` | **`0.00252`** |

### 3.5 Regime I: Strict-Range Matched Billed Bits (P0-2 Zero Out-of-Range Extrapolation)

| Comparator | @ `5.5 bit/TRP/slot` | @ `8.0 bit/TRP/slot` | @ `10.5 bit/TRP/slot` |
|---|---|---|---|
| `Rule_Adapt_1b` | **`-0.0782 pp`** (`n=27`, `p_holm=0.0006`) | **`-0.0497 pp`** (`n=32`, `p_holm=0.0118`) | `-0.0308 pp` (`n=32`, `p_holm=0.0546`) |
| `Rule_Single_1b` | **`-0.0405 pp`** (`n=32`, `p_holm=0.0051`) | **`-0.0341 pp`** (`n=32`, `p_holm=0.0080`) | **`-0.0452 pp`** (`n=30`, `p_holm=0.0006`) |
| `Rule_TunedDual_1b` | `-0.0329 pp` (`n=32`, `p_holm=0.0506`) | `-0.0150 pp` (`n=32`, `p_holm=0.3744`) | `-0.0157 pp` (`n=32`, `p_holm=0.0950`) |
| `Dense_Compute` | **`-0.0271 pp`** (`n=32`, `p_holm=0.0013`) | **`-0.0252 pp`** (`n=32`, `p_holm=0.0010`) | **`-0.0268 pp`** (`n=32`, `p_holm=0.0008`) |
| `Dense_Param` | **`-0.0204 pp`** (`n=32`, `p_holm=0.0167`) | `-0.0116 pp` (`n=32`, `p_holm=0.1703`) | **`-0.0145 pp`** (`n=32`, `p_holm=0.0498`) |
| `Logistic` | **`-0.0626 pp`** (`n=32`, `p_holm=0.0003`) | **`-0.0507 pp`** (`n=32`, `p_holm=0.0004`) | **`-0.0417 pp`** (`n=32`, `p_holm=0.0006`) |

*Honest Regime I boundary*: Advantages concentrate in tight and moderate budgets (`5.5–10.5b`); at high unconstrained budgets (`~13b+`), average curves converge with `Rule_Adapt_1b`.

### 3.6 Ordinary-UE Protection (3-Way Bystander Decomposition), 4-Fold Unified Strata, Dynamic Shocks & Latency

1. **Ordinary-UE Protection at `B14_C104` (32 Unseen)**:
   - `NewOut% = 0.0116%` (worst single layout: `0.0472% < 0.05%`), `JointProt = 98.89%`, `DonorP90 = 2.42%`, `PooledBystP90 = 0.0789%`.
   - **3-Way Worst-Slot Bystander P90**: Overall = `0.8472%` (`max = 1.282%`), **Constrained (`visible & beta >= 0.04`) = `0.5806%`**, **Visible-Unconstrained = `0.0000%`**, **Invisible = `0.6645%`**.
   - **Honest Per-Layout Exceedance**: **`3/32 (9.4%)`** layouts exceed `1.0%` (`900021, 900023, 900029`; matching `Rule_Single`'s `3/32`), driven by physically unobservable invisible bystanders and CSI aging.
2. **4-Fold Unified-Denominator Stratification (`I_tot` denominator identical to dev cutoffs)**:
   - `MoE_Sparse_Bell` beats `Rule_Single` across all 10 strata (`-0.05 to -0.35 pp`), strongest in high mobility (`rho_low`, `-0.35 pp`), top-2 concentrated interference (`conc_hi`, `-0.29 pp`), and moderate/high interference share (`-0.24 / -0.20 pp`).
3. **Unseen 16-Layout Two-Shock Dynamic Confirmation (`920000..920015`, 6-Test Holm)**:
   - `MoE_PerSlot` (`gamma_slot=0.93`): Shock 1 = `13.3853%` (`15/16` OK-rate recovered, med `3.0` slots), Shock 2 = `14.5409%` (`14/16` recovered, med `11.5` slots).
   - Beats `Rule_PerSlot` on Shock 1 (`-0.1283 pp, p_holm_6=0.0099, 13/16`) and Shock 2 (`-0.0760 pp, p_perm=0.0297, p_holm_6=0.1188, 11/16`), and beats `MoE_Stationary` on Shock 2 (`-0.0778 pp, p_holm_6=0.0250, 13/16`). vs. `MoE_PerReceipt`, differences are non-significant (`+0.0117 pp` Shock 1, `-0.0275 pp` Shock 2).
4. **Processing-Time Assumption vs. Python Prototype Timing (`step1_v12_dev_prep.json`)**:
   - Main simulations assume a fixed baseband processing budget of `PROC = 0.05 ms` (standard algorithm-level assumption).
   - Single-thread Python prototype timings (`396` samples, `200` transmitted, `396/396` exact NumPy==PyTorch parity): Feature `P50 = 276.9 us`, **NumPy Cascade MoE `P50/P95 = 103.1 / 209.3 us`**, Sender Total `P50/P95 = 425.7 / 599.8 us`, uncompiled Python Helper-TRP Spatial LP (transmitted subset) `P50/P95 = 2,956 / 4,706 us`, Joint E2E incl. backhaul `P50/P95 = 3.64 / 5.44 ms` (`0% < 0.5 ms`). Real-time `0.5 ms` deployment requires compiled C/DSP helper-TRP precoder acceleration; our neural compute claim is strictly the hook-verified `-41.7%` MAC reduction vs. `Dense_Param` and `-8.7%` vs. `Dense_Compute`.

---

## 4. Core Figures Index

1. [fig1_budget_and_pricing_controls.png](results/figures/fig1_budget_and_pricing_controls.png) ([PDF](results/figures/fig1_budget_and_pricing_controls.pdf)) — Regime II policer & pricing controls (Bellman vs. FixedPrice vs. Credit-Only vs. Greedy vs. Rules) + Same-MoE Single vs. Dual net gain across 6 cells.
2. [fig2_reg1_and_dynamic_shocks.png](results/figures/fig2_reg1_and_dynamic_shocks.png) ([PDF](results/figures/fig2_reg1_and_dynamic_shocks.pdf)) — Regime I billed control overhead vs. outage + 16-layout two-shock adaptation.
3. [fig3_controlled_ablations_and_compute.png](results/figures/fig3_controlled_ablations_and_compute.png) ([PDF](results/figures/fig3_controlled_ablations_and_compute.pdf)) — Three strictly unconfounded ablation families (95% CIs) + exact hook-verified compute-accuracy frontier at `B=14, C=104`.
