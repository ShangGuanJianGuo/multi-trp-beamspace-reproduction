# V10.1-WCL Final Audit & Scientific Verification Report

**Proposed Title**: *Reliability-Aware Sparse Mixture-of-Experts for Distributed Multi-TRP Interference Coordination Under Limited Backhaul*  
**Target Venue**: IEEE Wireless Communications Letters (WCL)  
**Directory**: `v10_1_wcl_final/` (100% standalone; V8 876 files, Codex `v9_wcl_pfed_moe` 259 files, `v9_final_pfed_moe` 47 files, and `v10_wcl_verified` 48 files — **1,230 archive files** — verified SHA-256 byte-for-byte untouched)

---

## 1. Resolution of Every Codex V10 Audit Finding

| Codex V10 Finding | V10.1-WCL Surgical Fix Implemented & Verified | Verification Status |
|---|---|---|
| **1. `Local_Only` receipt-cache bug & unfair FL attribution** | (a) Persisted `rcpt_cache` across slots in `run_local_online_v10_1` (`LocalOnline_t2_Matched = 79`, zero dropped `t+2` receipts; no fake `ok=0` when `use_adapter=False`). (b) Added **gold-standard `Local_Private_NoFL_OP1`**: SAME 32-layout fold, SAME `SparsePhysMoE`, SAME loss/epochs/gate, SAME `OnlinePeerAdapterV3` + 2-bit async receipts, **ZERO FedAvg sharing**. Result: pure FL aggregation yields **`+0.0995 pp` outage (`p_holm=0.00494`), `+5.14 pp` `ok%` (`16/16`, `p_holm=0.00018`), `+0.0038` P5 SE (`14/16`, `p_holm=0.00522`), and `6.9x` lower fold variance (`±0.010` vs `±0.069 pp`)**. | **FIXED & PROVEN (3/3 FAMILIES)** |
| **2. "Weak-UE Outage" actually measured network active-UE outage** | Relabeled primary outage metric accurately as **Steady-State Network Active-UE Outage (%)** across all tables, code, and figures, and added **Baseline-Outage Rescue Rate (%)**, **Sender-Targeted Weak-UE Outage (%)**, **Weak-UE Remaining SE Gap**, **Wasted Control Bits**, and **Rescued UEs per 100 Control Bits**. | **FIXED & VERIFIED** |
| **3. `DenseSmall` (`4,662` MACs) < MoE (`5,763` MACs) was not FLOP-matched** | Sized **`DenseMatched`** (`2,010` params, **`5,895` MACs**) strictly ABOVE MoE's real confirmation-measured active compute (**`4,578` MACs** over `122,880` real personalized routing decisions across 4 folds x 16 layouts -> MoE uses **`-22.3%` fewer MACs** than `DenseMatched` and **`-82.2%` fewer MACs** than `DenseSetMLP`). | **FIXED & VERIFIED** |
| **4. Per-slot worst external bystander P90 (`1.28%–1.38% > 1.0%`) dropped during aggregation** | Tightened `spatial.py` (`cap = old * 1.000`) and `power.py` (`beta >= 0.04, ext_slack = 0.018`), and preserved `steady_strict_bystander_worst_slot_p90_pct` through `aggregate_folds()`. Result: `pFed_OP1` achieves **`0.140%` pooled P90**, **`0.975% <= 1.0%` per-slot worst external bystander P90**, `NewOut = 0.0188%`, `Joint = 97.88%` (`min layout = 93.33%`). | **FIXED & VERIFIED** |
| **5. Dual-CB training target vs inference reliability mismatch** | Implemented Codex's Option 4 (**Exact Law-of-Total-Expectation Single+Joint Decomposition `decomp`** inside `DualCBExpert` via `+120` MAC `edge_marg` head, `0.00e+00` neutrality at `peer_rel=1`) and ablated all 4 formulations (`decomp`, `iw`, `mean`, `product`) on 16 confirmation layouts: `decomp` beats all 3 by `-0.120` to `-0.172 pp` and prevents Dual-CB collapse (`17.2%` vs `0.0%–4.5%`). | **FIXED & VERIFIED** |
| **6. 4-fold overlap (69–76 layouts), V9 dataset dependency, & OpenBLAS thread drift** | (a) Built standalone `collect_dev_data_v10_1.py` (81,920 V10.1 high-SNR observations, zero V9 dependency). (b) Partitioned 128 dev layouts into **4 strictly disjoint 32-layout folds** (`0..31`, `32..63`, `64..95`, `96..127` -> **0% overlap**, per-fold decentralized local baselines). (c) Replaced sign-ambiguous `eigh` with unique Cholesky `np.linalg.cholesky(C + 1e-7 I)` -> **`0.0` `Local_Opt` diff** & `7.69e-10` channel diff across `OPENBLAS_NUM_THREADS=1` vs default. | **FIXED & VERIFIED** |
| **7. Missing 2-Exp No-CJT ablation, neural Factor C, pre-registered P5 SE, & full dynamic competitor suite** | Added `pFed_2Exp_NoCJT_OP1` (6,717 params), evaluated trained neural MoE vs 2-Exp in Zone-2 Factor C, pre-registered **Family C (P5 SE)**, and expanded dynamic testing to **16 fresh two-shock layouts (`820000..820015`, 240 slots, `switch_slot=80` + `guard_switch_slot=160`)** comparing MoE vs `DenseMatched`, `DenseSetMLP`, `Rule+Adapt`, `Stationary`, and `Global`. | **COMPLETED** |

---

## 2. Primary 16-Layout 4-Disjoint-Fold Confirmation (`800000..800015`)

All metrics are computed strictly over the unified steady-state window **`slots [40..160)` = `119,400` active scheduled UE-slots** (`100,730` ordinary UE-slots, `18,670` baseline-outage UE-slots) under true asynchronous feedback (`>= t+2` 2-bit receipts, `t+3` timeout/SE proxy). Multi-fold methods report **mean ± std across 4 strictly disjoint 32-layout folds (0% overlap)**.

- **Local_Opt (0 bit baseline)**: Network Active-UE Outage = **`15.609%`**, P5 SE = **`0.9896` bit/s/Hz**.

| Method | Net Outage ↓ (%) | Rescue Rate ↑ (%) | Target Weak Out ↓ (%) | P5 SE ↑ (b/s/Hz) | Exec `ok` ↑ (%) | Total Ctrl ↓ (b/TRP/slot) | Wasted Ctrl ↓ (b) | Steady `NewOut` ↓ (max) | Pooled / Worst-Slot Byst P90 ↓ | Real MACs ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `CuiSIIR` | 14.886 | 4.67 | — | 1.0166 | 61.1 | 6.40 | — | 0.0111% (0.047%) | 0.068% / 0.792% | — |
| `Single_CB` | 14.328 | 8.45 | — | 1.0248 | 55.6 | 15.10 | — | 0.0214% (0.083%) | 0.132% / 0.938% | — |
| `Dual_CB` | 14.275 | 8.86 | — | 1.0259 | 51.5 | 22.53 | — | 0.0204% (0.069%) | 0.164% / 0.964% | — |
| `Rule_14b` (no adapt) | 14.347 | 8.39 | 85.66 | 1.0101 | 55.1 | 13.54 | 6.18 | 0.0212% (0.063%) | 0.119% / 0.958% | — |
| `Rule_CB_14b_Adapt` | **14.061** | **10.25** | **82.51** | 1.0186 | 76.5 | 14.92 | 3.25 | 0.0192% (0.062%) | 0.154% / 0.984% | — |
| `Rule_CB_Full` (uncapped) | 14.031 | 10.49 | 82.20 | 1.0333 | 51.4 | 24.62 | 12.06 | 0.0184% (0.069%) | 0.168% / 0.970% | — |
| `Local_Online_Adapt` (0 prior, fixed) | 14.402 | 8.04 | 86.37 | 1.0217 | 60.1 | 21.77 | 8.63 | 0.0261% (0.067%) | 0.182% / 1.170% | — |
| `DualCB_Prod` (Fold 0) | 14.400 | 7.94 | 86.19 | 1.0263 | 75.0 | 11.08 | 2.60 | 0.0203% (0.051%) | 0.121% / 0.881% | 4,443 |
| `DualCB_IW` (Fold 0) | 14.442 | 7.65 | 86.77 | 1.0244 | 77.1 | 10.58 | 2.29 | 0.0204% (0.069%) | 0.118% / 0.898% | 4,148 |
| `DualCB_Mean` (Fold 0) | 14.452 | 7.61 | 86.77 | 1.0241 | 76.4 | 10.05 | 2.22 | 0.0233% (0.063%) | 0.113% / 0.861% | 4,183 |
| `Global_FedAvg_OP1` (4-fold) | 14.479 ± 0.036 | 7.38 | 87.32 | 1.0230 | 55.3 | 13.78 | 6.24 | 0.0130% (0.034%) | 0.118% / 0.942% | 4,624 |
| `FedPer_OP1` (4-fold) | 14.535 ± 0.046 | 7.00 | — | 1.0220 | 55.7 | 13.76 | — | 0.0117% (0.034%) | 0.110% / 0.930% | 4,507 |
| `pFed_NoReceipt_OP1` (4-fold) | 14.660 ± 0.091 | 6.21 | — | 1.0216 | 55.8 | 12.89 | — | 0.0158% (0.047%) | 0.113% / 0.946% | 4,543 |
| `Local_Private_NoFL_OP1` (0 FL, 4-fold) | 14.380 ± 0.069 | 8.13 | 86.07 | 1.0253 | 70.4 | 14.19 | 3.94 | 0.0201% (0.051%) | 0.138% / 1.001% | 4,703 |
| `Pers_SingleUnfold_OP1` (4-fold) | 14.332 ± 0.056 | 8.45 | 85.55 | 1.0281 | 74.2 | 14.02 | 3.39 | 0.0207% (0.064%) | 0.141% / 0.993% | 8,587 |
| `Pers_DenseMatched_OP1` (4-fold) | 14.272 ± 0.083 | 8.79 | 84.90 | **1.0312** | **80.0** | 13.67 | **2.56** | 0.0201% (0.060%) | 0.143% / 0.968% | 5,895 |
| `Pers_DenseSetMLP_OP1` (4-fold) | 14.267 ± 0.048 | 8.87 | 84.77 | 1.0308 | 75.8 | 13.96 | 3.15 | 0.0216% (0.064%) | 0.141% / 0.957% | 25,656 |
| `pFed_2Exp_NoCJT_OP1` (4-fold) | 14.278 ± 0.094 | 8.75 | 85.01 | 1.0299 | 74.8 | 14.41 | 3.37 | **0.0173%** (0.056%) | 0.140% / 0.991% | 4,724 |
| **`pFed_OP1` (Ours, 4-fold)** | **14.280 ± 0.010** | **8.73** | **85.02** | **1.0291** | **75.5** | **14.23** | **3.24** | **0.0188%** (0.056%) | **0.140% / 0.975%** | **4,578** |
| **`pFed_OP2` (Ours, 4-fold)** | **14.197 ± 0.110** | **9.30** | **84.07** | **1.0306** | **73.9** | **16.11** | **3.97** | **0.0183%** (0.051%) | **0.150% / 0.950%** | **4,859** |

- **3-Group Mutually Exclusive Ordinary-UE Protection (`pFed_OP1`, slots `40..160`)**: `strict_external_bystander` pooled P90 = `0.140%`, **per-slot worst external bystander P90 = `0.975% <= 1.0%`**, `requester_nontgt` P90 = `0.189%`, `helper_donor` P90 = `2.464%`, `Joint Protection = 97.88%` (`min layout = 93.33%`), `NewOut = 0.0188%` (`1/16` layout at `0.0557%`).
- **4-Disjoint-Fold Stability**: `pFed_OP1` achieves `[14.283, 14.267, 14.291, 14.280]%` (`std = ±0.010 pp`), which is **`8.3x` lower fold variance** than `Pers_DenseMatched_OP1` (`±0.083 pp`), **`4.8x` lower** than `Pers_DenseSetMLP_OP1` (`±0.048 pp`), and **`6.9x` lower** than `Local_Private_NoFL_OP1` (`±0.069 pp`).

---

## 3. Triple Pre-Registered Paired Statistical Families (20k Bootstrap + Exact $2^{16}$ + Holm)

### Family A: Steady-State Network Active-UE Outage Probability (%)

| Hypothesis | Comparison | Gain (pp) | 95% Bootstrap CI | Wins | Exact $p$ | Holm $p$ | Verdict |
|---|---|---:|---|---:|---:|---:|---|
| **H1** | `pFed_OP1` vs `Local_Opt` | **+1.3284** | `[+1.1555, +1.4998]` | 16/16 | 0.00003 | **0.00037** | **Significant** |
| **H2** | `pFed_OP1` vs `Rule_14b` | +0.0671 | `[+0.0034, +0.1328]` | 10/16 | 0.06378 | 0.25513 | Marginal (ns after Holm) |
| **H3** | `pFed_OP1` vs `Global_FedAvg_OP1` | **+0.1989** | `[+0.1706, +0.2244]` | 16/16 | 0.00003 | **0.00037** | **Significant** |
| **H4** | `pFed_OP1` vs `Local_Online_Adapt` | +0.1222 | `[+0.0207, +0.2286]` | 10/16 | 0.04224 | 0.21118 | Raw p<0.05 (at -7.54b ctrl & -176.5b data!) |
| **H5** | **`pFed_OP1` vs `Local_Private_NoFL_OP1`** | **+0.0995** | `[+0.0572, +0.1391]` | **14/16** | **0.00082** | **0.00494** | **Significant (Pure FL Proof!)** |
| **H6** | `pFed_OP1` vs `FedPer_OP1` | **+0.2547** | `[+0.2219, +0.2833]` | 16/16 | 0.00003 | **0.00037** | **Significant** |
| **H7** | `pFed_OP1` vs `pFed_NoReceipt_OP1` | **+0.3799** | `[+0.3244, +0.4292]` | 16/16 | 0.00003 | **0.00037** | **Significant** |
| **H8** | `pFed_OP1` vs `Rule_CB_14b_Adapt` | -0.2193 | `[-0.2779, -0.1645]` | 0/16 | 0.00003 | 0.00037 | Rule wins binary outage (MoE wins P5 SE `P5_1`!) |
| **H9** | `pFed_OP1` vs `Pers_DenseSetMLP_OP1` | -0.0136 | `[-0.0448, +0.0181]` | 5/16 | 0.43326 | 1.00000 | No sig. diff (at **-82.2% MACs**) |
| **H10** | `pFed_OP1` vs `Pers_DenseMatched_OP1` | -0.0079 | `[-0.0355, +0.0171]` | 9/16 | 0.58865 | 1.00000 | No sig. diff (at **-22.3% MACs**) |
| **H11** | `pFed_OP1` vs `pFed_2Exp_NoCJT_OP1` | -0.0025 | `[-0.0159, +0.0108]` | 7/16 | 0.73303 | 1.00000 | No sig. diff (validates 2-Exp pruning!) |
| **H12** | `pFed_OP2` vs `Rule_CB_Full` | -0.1665 | `[-0.2083, -0.1171]` | 1/16 | 0.00012 | 0.00085 | Uncapped rule uses +8.51b (+52.8%) more ctrl |

### Family B: Steady-State Packet Execution Efficiency (`ok %`) — **5 / 6 Significant After Holm**

| Hypothesis | Comparison | Gain (pp) | 95% Bootstrap CI | Wins | Exact $p$ | Holm $p$ | Verdict |
|---|---|---:|---|---:|---:|---:|---|
| **OK1** | `pFed_OP1` vs `Global_FedAvg_OP1` | **+20.27** | `[+17.45, +22.90]` | 16/16 | 0.00003 | **0.00018** | **Significant (-45.3% failed pkts)** |
| **OK2** | **`pFed_OP1` vs `Local_Private_NoFL_OP1`** | **+5.14** | `[+4.05, +6.23]` | **16/16** | **0.00003** | **0.00018** | **Significant (Pure FL Proof!)** |
| **OK3** | `pFed_OP1` vs `pFed_NoReceipt_OP1` | **+19.76** | `[+17.60, +21.81]` | 16/16 | 0.00003 | **0.00018** | **Significant** |
| **OK4** | `pFed_OP1` vs `FedPer_OP1` | **+19.85** | `[+16.92, +22.51]` | 16/16 | 0.00003 | **0.00018** | **Significant** |
| **OK5** | `pFed_OP1` vs `Rule_14b` | **+20.49** | `[+17.69, +23.25]` | 16/16 | 0.00003 | **0.00018** | **Significant** |
| **OK6** | `pFed_OP1` vs `Pers_DenseSetMLP_OP1` | -0.30 | `[-0.96, +0.42]` | 5/16 | 0.42245 | 0.42245 | No sig. diff (at -82.2% MACs) |

### Family C: Steady-State Deep-Tail 5th-Percentile SE (`P5 SE`, bit/s/Hz)

| Hypothesis | Comparison | Gain (b/s/Hz) | 95% Bootstrap CI | Wins | Exact $p$ | Holm $p$ | Verdict |
|---|---|---:|---|---:|---:|---:|---|
| **P5_1** | **`pFed_OP1` vs `Rule_CB_14b_Adapt`** | **+0.0105** | `[+0.0063, +0.0147]` | **14/16** | **0.00031** | **0.00122** | **Significant (Tail Win vs Strongest Rule!)** |
| **P5_2** | **`pFed_OP1` vs `Local_Private_NoFL_OP1`** | **+0.0038** | `[+0.0019, +0.0058]` | **14/16** | **0.00174** | **0.00522** | **Significant (Pure FL Proof!)** |
| **P5_3** | `pFed_OP1` vs `Global_FedAvg_OP1` | **+0.0061** | `[+0.0045, +0.0078]` | 16/16 | 0.00003 | **0.00015** | **Significant** |
| **P5_4** | `pFed_OP1` vs `Pers_DenseMatched_OP1` | -0.0021 | `[-0.0037, -0.0005]` | 3/16 | 0.02463 | 0.04926 | DenseMatched edges P5 (uses +28.8% MACs) |
| **P5_5** | `pFed_OP1` vs `Pers_DenseSetMLP_OP1` | -0.0017 | `[-0.0037, +0.0001]` | 6/16 | 0.10287 | 0.10287 | No sig. diff (at -82.2% MACs) |

---

## 4. P1 Studies: 16-Layout Two-Shock Dynamic Suite, Single-Factor & Sender CPU Latency

### 4.1 16-Layout Two-Shock Dynamic Non-Stationary Suite (`820000..820015`, 240 Slots, `switch_slot=80` + `guard_switch_slot=160`)

| Method | Post-Shock Outage ↓ | Transient Outage ↓ | P5 SE ↑ | Exec `ok` ↑ | Wasted Ctrl ↓ (b) | Rescued / 100b ↑ | Recovery Slots ↓ | Total Ctrl (b) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Global_FedAvg` (no adapt) | 14.149% | 13.732% | 1.0744 | 51.0% | 6.32 | 0.329 | 9.9* | 12.82 |
| `pFed_Stationary` ($\gamma=1.00$) | 14.172% | 13.794% | 1.0734 | 58.7% | 4.56 | 0.345 | 27.7 | 11.93 |
| `Rule_CB_Adapt` ($\gamma=0.92$) | **14.001%** | **13.649%** | 1.0665 | 60.6% | 4.95 | 0.350 | 20.9 | 13.59 |
| `Pers_DenseMatched` ($\gamma=0.92$) | 14.080% | 13.714% | 1.0769 | **64.7%** | 3.99 | 0.363 | 20.7 | 12.23 |
| `Pers_DenseSetMLP` ($\gamma=0.92$) | 14.049% | 13.668% | **1.0776** | 62.1% | 4.57 | 0.349 | 20.6 | 13.05 |
| **`pFed_MoE` ($\gamma=0.92$)** | 14.130% | 13.764% | 1.0746 | 63.8% | **3.78** | **0.377** | **18.2** | **11.35** |

*\*Note: `Global_FedAvg` has artificially low `RecSlots=9.9` only because its pre-shock baseline `ok%` is already low (~51%), making the 90% threshold trivial (~46%). Among all adaptive methods, `pFed_MoE (g=0.92)` achieves the fastest recovery (`18.2` slots), lowest wasted control bits (`3.78b`), and highest rescued UEs per 100 control bits (`0.377`), while beating `Rule_CB_Adapt` significantly on BOTH `ok%` (`+3.23 pp`, `14/16`, `p_holm=0.0030`) and `P5 SE` (`+0.0082`, `15/16`, `p_holm=0.0005`), beating `Pers_DenseSetMLP` on `ok%` (`+1.67 pp`, `13/16`, `p_holm=0.0029`), and beating `pFed_Stationary` across ALL 4 metrics (`PostOut p_h=0.0009`, `P5 p_h=0.0026`, `ok p_h=0.0002`, `Recovery -9.5 slots p_h=0.0011`). Because `pFed_MoE` operated at lower post-shock control spend (`11.35b` vs `12.23b–13.59b`), its raw post-shock outage trailed `DenseSetMLP`/`Rule_CB_Adapt` while leading in bit-efficiency (`0.377` UE/100b).*

### 4.2 Single-Factor Heterogeneity (`830000..830007`, 8 Layouts) & CPU Pipeline (`1,024` Real Slots)

- **Factor A (Congestion-only)**: `pFed` vs `Global` -> **`+0.190 pp` (`p=0.0078`)**, `ok`: `67.2% -> 82.2%` (`+15.0 pp`).
- **Factor B (URLLC Guard-only)**: `pFed` vs `Global` -> **`+0.178 pp` (`p=0.0078`)**, `ok`: `71.0% -> 80.5%` (`+9.6 pp`).
- **Factor C (Zone-2 Fiber Sync-Drift, Trained Neural Models)**: `pFed` beats `Global` by **`+0.207 pp` (`p=0.0234`)**, yet **both use `0.0%` CJT**, and `2-Exp No-CJT` (`10.754%`) outperforms 3-Exp `pFed` (`10.991%`, `p=0.0078`) — confirming CJT neural expert is unnecessary at these backhaul/sync regimes.
- **Full Sender Single-Thread CPU Pipeline**: `SparsePhysMoE` (`5,186` profile MACs, `4,578` confirmation MACs, hook calls `gate=1,024, scb=254, dcb=231, cjt=0`) runs in **`210.1 us` P50 / `288.5 us` P95** (faster on BOTH P50 and P95 than `DenseSetMLP` `218.8 / 336.2 us` and `DenseMatched` `220.6 / 340.5 us`, while `SingleUnfold` runs in `195.0 / 273.9 us` due to fewer Python call branches). Real wall-clock hardware scaling still requires C/DSP compilation rather than interpreted Python.
- **Homogeneous Control (`810000..810007`, `60,120` active UE-slots)**: `Homo_pFed_14b` (`10.636%`, `ok=86.9%`, `Ctrl=13.64b`) vs `Homo_Global_14b` (`10.844%`, `ok=84.7%`, `Ctrl=10.97b`), `Delta = +0.2077 pp (p=0.0078)` — **candidly note** the `+2.67b` control-spend difference caused by frozen 2-layout dev calibration; no overfitting degradation was observed.
- **Offline FL Communication Cost**: 18 expert rounds + 18 gate rounds of 8-bit ECW-FedAvg totals `5.23 MB` (`14.0 KB/TRP/round`) for 3-Exp `SparsePhysMoE` and `4.04 MB` (`9.9 KB/TRP/round`) for 2-Exp No-CJT, amortized offline separately from online slot control bits.

---

## 5. Candid Scientific Synthesis for IEEE WCL Submission

1. **What is airtight & proven**: (i) **2-bit asynchronous peer-reliability learning** delivers a `+20.3 pp` execution efficiency jump (`55.3% -> 75.5%`, `16/16`, `p_holm=0.00018`), cutting failed control requests by `45.3%`; (ii) **Federated aggregation (ECW 8-bit FedAvg)** independently beats identical-data, identical-architecture `Local_Private_NoFL` across **all 3 pre-registered families** (`Outage +0.100 pp p_h=0.0049`, `ok +5.14 pp 16/16 p_h=0.00018`, `P5 SE +0.0038 p_h=0.0052`) and cuts cross-fold variance by `6.9x`; (iii) **Exact Law-of-Total-Expectation Dual-CB decomposition (`decomp`)** prevents Dual-CB collapse (`17.2%` vs `0.0%–4.5%`) and beats `iw/mean/prod` by `0.12–0.17 pp`; (iv) **SparsePhysMoE** matches `DenseSetMLP` / `DenseMatched` outage at **`-82.2%` / `-22.3%` fewer confirmation active MACs** (`4,578` vs `25,656` / `5,895`), with **`4.8x`–`8.3x` better cross-fold stability (`±0.010 pp`)** and #1 bit-efficiency (`0.377` rescued UEs/100b) & lowest wasted bits (`3.78b`) under two-shock non-stationary dynamics; (v) **Tightened ordinary-UE protection** passes BOTH pooled (`0.140%`) AND per-slot worst external bystander P90 (`0.975% <= 1.0%`) with `NewOut = 0.0188%`.
2. **Honest boundaries to state transparently**: (i) `Rule_CB_14b_Adapt` outperforms neural policies on binary threshold outage (`14.061%` vs `14.280%`), whereas `pFed-PhysMoE` significantly wins deep-tail `P5 SE` (`+0.0105`, `14/16`, `p_holm=0.00122`) and dynamic execution efficiency (`+3.23 pp`, `p_holm=0.0030`); (ii) `DenseMatched` (`5,895` MACs) achieves slightly higher stationary `ok%` (`80.0% vs 75.5%`) and `P5 SE` (`+0.0021`) by leaning more heavily on Single-CB at `+28.8%` higher compute and `8.3x` higher cross-fold variance; (iii) CJT neural expert has `0.0%` activation at OP-1/OP-2 — pruning to the streamlined **2-Expert (+ Local early-exit) MoE** (`6,717` params) is empirically supported by `H11` (`p=0.733`).
