# V16-WCL Final Audit Report (V16.1 Sealed): Multi-Dimensional Physics-Routed Dual-Ended Sparse MoE with Same-Slot Marginal Ranking & Cross-Slot Bellman Pricing

- **Workspace**: `v16_wcl_physics_moe/` (100% Self-Contained Release; zero external runtime dependencies on V8–V15)
- **Training & Calibration Pools (Dev Only, Strictly Disjoint from Blind Confirmation)**:
  - Helper-local certified LP training pool: `100000..100031` (`32` layouts, `N = 13,190` single-request events, zero air-interface counterfactuals).
  - Sender dev pool: `100032..100079` (`48` layouts):
    - Offline local-zone digital-twin same-slot counterfactual marginal/ranking dataset (`new` 16+9b): `N_cf = 430,334` physically feasible candidate actions across `63,107` `(layout, slot, TRP)` groups (online inference strictly uses causal local observations + 9-bit receipts).
    - Independent online-exact legacy protocol dev datasets on the same 48 dev layouts: `dev_sender_cf_old_v16.npz` (`24+1b`, `N_cf = 430,329`) and `dev_sender_cf_none_v16.npz` (`24+0b`, `N_cf = 430,311`), extracted directly through the online feature pipeline (`0.0` train/eval feature mismatch, non-collapsed 3-expert shares `45.1/43.9/11.1%` and `45.5/43.9/10.6%`).
    - Matched pure-local causal bandit dataset on the exact same 48 layouts (`N_bandit = 45,609`) retained as an honest supervision ablation control.
  - Stage 1 dev screening & hyperparameter freeze pool: `220000..220015` (`16` layouts; `router_cfg`, `w_rank=0.05`, `w_marg=0.15`, `FixedPrice 1P=0.035, 2P=[0.035, 0.055]`, `dual_prune_slack=0.035` frozen in `results/frozen_manifest_v16.json` prior to blind confirmation).
- **Locked Blind Confirmation Pools (100% Brand-New, Strictly Disjoint from All V8–V15 Pools)**:
  1. **32 Static Blind Layouts**: `985000..985031` (`160` slots, steady `[40, 160)`, **`240,240`** active UE-slots, `Local_Opt` outage = **`14.3831%`**).
  2. **16 Two-Shock Dynamic Blind Layouts**: `995000..995015` (`200` slots, Shock 1 backhaul congestion @ `t=90`, Shock 2 helper `guard_tight` flip @ `t=140`).
- **Statistical, Compute & Integrity Protocol**:
  - All learned methods average across **4 independent random seeds (`1011, 2022, 3033, 4044`)** trained via 8-bit quantized FL (`583.9 KB` Helper + `353.2 KB` Sender = **`937.1 KB`** total FL communication per seed across 16 TRPs).
  - **Strict Unified Compute Denominator (`0.0`-MAC PyTorch Forward-Hook Verified)**: Every method reports **Total Active Neural MACs per TRP per steady-state slot** = `Sender MACs/TRP-slot + Helper Exec MACs/TRP-slot + Helper 4-UE Capability Forecast MACs/TRP-slot` (both in Regime II cells AND interpolated synchronously at every Regime I equal-wire point!).
  - All 8 prior frozen archives (`V8..V15`) verified byte-for-byte intact; all 6 blind statistical families + zero-routing Dense8 pure-protocol tests independently recomputed to `< 1e-10` in pure NumPy/SciPy (`verify_v16.py --check`).

---

## 1. Key V16 Algorithmic & V16.1 Audit Upgrades

1. **Multi-Dimensional Deterministic Physics Hard Routing (`0` Extra Gating MACs, `3 × (36→8→2)` = `304 MACs/cand`)**:
   - Upgrades V15's capability-only routing to user-level multi-dimensional physical state routing combining interference spatial distribution (`I1/(I1+I2)`), service/coordination margins `(M1, M2, D_k)`, and dynamic reliability (`sqrt(1-rho^2)`, receipt availability/age):
     - **Expert 0 (`Single-Rescue Specialist`)**: reliable state with dominant single-interferer sufficiency (`dev share 28.5%`, rescue rate `8.30%`).
     - **Expert 1 (`Joint / Multi-Source Coordination Specialist`)**: reliable state with multi-source interference coupling where dual marginal value matters (`dev share 30.6%`, rescue rate `5.29%`).
     - **Expert 2 (`Robust / Uncertainty-Aware Specialist`)**: high Doppler aging, unprobed/stale receipts, borderline threshold margin `|R_hat - R| <= U_k`, or low-margin conservative regime (`dev share 40.9%`, rescue rate `2.39%`).
   - All 3 specialists score **both** Single and Dual candidates, avoiding Dual sample starvation while maintaining exact `3×` active compute sparsity vs. parameter-matched `Dense24`.
2. **Calibrated Same-Slot Marginal-Gain & Pairwise Action Ranking Supervision (`w_rank=0.05, w_marg=0.15`)**:
   - Combines calibrated binary BCE (`y_resc, y_harm`) with same-slot pairwise action ranking (`net_y(i) > net_y(j)`) and explicit Single-vs-Dual marginal gain $\Delta_2$ supervision on offline local-zone simulation groups (online inference strictly uses causal local observations).
3. **Cross-Slot Bellman Budget Management**:
   - Out-of-fold cross-validated Bellman opportunity-cost pricing over credit balance and empirical demand load (`B8–B26`), decisively outperforming Greedy and dev-tuned FixedPrice 1P/2P controls.
4. **V16.1 Independent Audit Repairs (Core Frozen Weights Untouched)**:
   - **P0-1 (Protocol Ablation Parity & Zero Expert Collapse)**: Removed post-hoc feature masking (`mask_protocol_data_v16`); re-collected genuine online-exact `old (24+1b)` and `none (24+0b)` CF dev datasets; omitted receipt-existence routing clauses when `has_cap_rcpt=False` so all 3 experts remain balanced (`~45/44/11%`); added zero-routing pure-protocol `Dense8_Old24_1b` and `Dense8_NoRcpt_0b` controls.
   - **P0-2 (Regime I Full Layout Coverage & Synchronized MACs)**: Widened rule `opp_thresh` sweeps to `2.50–2.80` (lifting `Rule_MultiUE_16+9b` coverage from `2/5/12/19` to **`32/32/31/30` out of 32 layouts** with zero extrapolation!) and logged synchronized per-point `total_macs_slot` for every Suite 2 method.
   - **P1 (Strict Physics-Independent `Route_Random` & Equal-Wire Routing Check)**: Replaced the leaky `phy_role` hash with a strictly physics-independent balanced hash (`compute_random_role`, `0/N` dependence on `phy_role`, `33.5/33.5/33.0%` shares) and added both `Route_Random` and `Misrouted_PhyMoE` to Suite 2 matched-wire evaluation.

---

## 2. Locked Blind Confirmation Results (`985000..985031`, 32 Layouts, `240,240` Active UE-Slots, 4 Seeds)

### 2.1 Suite 2 — Regime I: Strict Equal-Realized-Wire-Bit Frontier (ZERO Extrapolation, `n = 30–32/32` Full Coverage + Synchronized MACs!)

*(Fair wide-cap `B=26, C=156` sweep; strictly paired on layouts where BOTH compared methods cover the target wire bit rate, with synchronized active neural MACs/TRP-slot!)*

| Target Wire Bits | `V16_PhyMoE` Outage (MACs) | vs `Rule_V12_24+1b` (`p_holm`, `n`) | vs **`Rule_MultiUE_16+9b`** (`p_holm`, `n`) | vs **`Dense8_Pruned`** (Equal MACs!) | vs `Dense24_Pruned` (`3×` MACs!) | vs **`Route_Random`** (True Random!) | vs `Misrouted_PhyMoE` (Matched Wire!) | vs `V15_Original` (`p_holm`) |
|---|---:|---|---|---|---|---|---|---|
| **`5.5 bit`** | **13.4295%** (`1,207`) | **`-0.1593 pp`** (`0.00018`, 31/32) | **`-0.0919 pp`** (**`0.00018`**, 30/32) | **`-0.0315 pp`** (**`0.00048`**, 24/32, `1,209 MACs`) | `-0.0072 pp` (`0.276`, `3,620 MACs`, **−66.7% MACs**) | **`-0.0271 pp`** (**`0.00378`**, 23/32) | **`-0.2849 pp`** (`0.00018`, 32/32) | **`-0.0602 pp`** (`0.00018`) |
| **`7.0 bit`** | **13.3006%** (`1,266`) | **`-0.1605 pp`** (`0.00018`, 32/32) | **`-0.0860 pp`** (**`0.00018`**, 26/32) | **`-0.0314 pp`** (**`0.00056`**, 23/32, `1,264 MACs`) | `-0.0067 pp` (`0.367`, `3,782 MACs`, **−66.5% MACs**) | **`-0.0262 pp`** (**`0.00336`**, 24/32) | **`-0.3178 pp`** (`0.00018`, 32/32) | **`-0.0674 pp`** (`0.00018`) |
| **`8.5 bit`** | **13.2021%** (`1,315`) | **`-0.1718 pp`** (`0.00018`, 31/31) | **`-0.0862 pp`** (**`0.00018`**, 25/31) | **`-0.0281 pp`** (**`0.00056`**, 23/32, `1,313 MACs`) | `-0.0052 pp` (`0.466`, `3,938 MACs`, **−66.6% MACs**) | **`-0.0291 pp`** (**`0.00066`**, 25/32) | **`-0.3319 pp`** (`0.00018`, 28/28) | **`-0.0703 pp`** (`0.00018`) |
| **`10.0 bit`** | **13.1291%** (`1,360`) | **`-0.1647 pp`** (`0.00018`, 31/31) | **`-0.0817 pp`** (**`0.00024`**, 25/30) | **`-0.0163 pp`** (**`0.04932`**, 21/32, `1,360 MACs`) | `+0.0028 pp` (`0.682`, `4,073 MACs`, **−66.6% MACs**) | **`-0.0252 pp`** (**`0.00552`**, 23/32) | **`-0.3562 pp`** (`0.00018`, 24/24) | **`-0.0675 pp`** (`0.00018`) |

- **Headline Result #1 (MoE vs. Equal-Compute Dense)**: On **4/4 equal-wire-bit operating points (`32/32` layouts)**, `V16_PhyMoE_Sparse` **statistically significantly beats `Dense8_Pruned` at IDENTICAL active neural MACs (`1,207 vs 1,209`, `1,266 vs 1,264`, `1,315 vs 1,313`, `1,360 vs 1,360`, `p_holm <= 0.049`, 3/4 at `p_holm <= 0.00056`)** while matching `Dense24_Pruned` at **`-66.6%` fewer active neural MACs**!
- **Headline Result #2 (Physics Routing Necessity Verified Both Against True Random & Equal-Wire Misrouting)**: On **4/4 equal-wire points (`32/32` layouts)**, `V16_PhyMoE_Sparse` statistically significantly beats physics-independent **`Route_Random` (`-0.025` to `-0.029 pp`, `p_holm <= 0.0055`)** and equal-wire **`Misrouted_PhyMoE` (`-0.285` to `-0.356 pp`, `100%` layout win rate, `p_holm = 0.00018`)**, and outperforms `EpistMoE_Upgraded_Sparse` on all 4 points (reaching significance at `8.5 bit`: `-0.0127 pp, p_holm = 0.04840`).
- **Headline Result #3 (Full-Coverage Equal-Wire Superiority Over Strongest Analytical Rules)**: Beats **`Rule_MultiUE_16+9b` on 4/4 points (`-0.082` to `-0.092 pp`, `p_holm <= 0.00024`, `n = 30–32/32`)**, **`Rule_V12_24+1b` on 4/4 points (`-0.159` to `-0.172 pp`, `p_holm = 0.00018`, `125/126` paired wins)**, and **`V15_Original_Bandit` by `-0.060` to `-0.070 pp` (`p_holm = 0.00018`)**.

### 2.2 Suite 1 — Regime II: 6-Cell Per-TRP Token-Bucket Frontier (`Local_Opt = 14.3831%`)

| Policer Cell | `Rule_V12` (24+1b) | `Rule_MultiUE` (16+9b) | `V15_Original` | `Dense8_Pruned` | `Dense24_Pruned` | **`V16_PhyMoE_Sparse`** | `V16 - Rule_V12` (`p_holm`, Wins) | `V16 - Rule_MultiUE` (`p_holm`, Wins) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| **`B8, C=104`** | 13.8096% (1,378) | 13.7587% (1,500) | 13.7096% | 13.6941% | 13.6885% | **13.7007% (1,640)** | **`-0.1090 pp`** (`0.00012`, 29/32) | **`-0.0580 pp`** (`0.00012`, 26/32) |
| **`B14, C=52`** | 13.6086% (1,861) | 13.5183% (2,078) | 13.4865% | 13.4534% | 13.4499% | **13.4482% (2,246)** | **`-0.1605 pp`** (`0.00012`, **32/32**) | **`-0.0702 pp`** (`0.00012`, 25/32) |
| **`B14, C=104`** | 13.5442% (2,016) | 13.4394% (2,268) | 13.3886% | 13.3805% | 13.3813% | **13.3738% (2,425)** | **`-0.1704 pp`** (`0.00012`, **32/32**) | **`-0.0656 pp`** (`0.00012`, 27/32) |
| **`B14, C=208`** | 13.5174% (2,080) | 13.4285% (2,294) | 13.3622% | 13.3668% | 13.3612% | **13.3605% (2,457)** | **`-0.1570 pp`** (`0.00012`, **32/32**) | **`-0.0680 pp`** (`0.00012`, 28/32) |
| **`B20, C=104`** | 13.3603% (2,458) | 13.2657% (2,686) | 13.1743% | 13.1542% | 13.1468% | **13.1581% (2,944)** | **`-0.2021 pp`** (`0.00012`, **32/32**) | **`-0.1076 pp`** (`0.00012`, 29/32) |
| **`B26, C=104`** | 13.2289% (2,774) | 13.1242% (3,026) | 13.0319% | 13.0020% | 12.9991% | **13.0157% (3,286)** | **`-0.2131 pp`** (`0.00012`, **32/32**) | **`-0.1085 pp`** (`0.00012`, 30/32) |

- **Primary Cell Unified Per-TRP-Slot Compute Audit (`B14, C=104`, `0.0`-MAC Hook Parity)**:
  - **`V16_PhyMoE_Sparse`**: Outage = **`13.3738%`** (`2,425.0` net rescues, **`+20.3%`** vs. `Rule_V12` [realized wire `9.83b` vs. `8.08b`], **`+6.9%`** vs. `Rule_MultiUE_16+9b` [`9.83b` vs. `8.31b`]), Exec OK = `78.9%`, **Unified Total Neural MACs = `1,086.9 / TRP-slot`** (`728` Sender + `78` Helper Exec + `282` Helper 4-UE Forecast).
  - vs. `Dense24_Pruned` (`13.3813%`, **`3,241.7 MACs/TRP-slot`** = `2,162 + 232 + 848`): **cuts unified total neural MACs by `-66.5%` (`2.98×`)** with numerically lower outage!
  - vs. `Dense24_Full` (`13.3812%`, **`3,538.7 MACs/TRP-slot`** = `2,460 + 231 + 847`): **cuts unified total neural MACs by `-69.3%` (`3.26×`)**!
  - vs. `FlatDense13` (`13.4758%`, `2,111.3 MACs/TRP-slot`): **beats outage by `-0.1021 pp` (`p_holm = 0.00012`, 30/32) while cutting unified MACs by `-48.5%`**!
  - vs. `Dense8_Pruned` in Regime II: numerically edges `Dense8_Pruned` across all three `B14` cells (`-0.0053 / -0.0067 / -0.0063 pp`, n.s.) and trails slightly at `B8/B20/B26` (`+0.0066 / +0.0039 / +0.0137 pp`, n.s.); MoE's clearest equal-compute statistical superiority over `Dense8_Pruned` appears under matched realized wire bits (Regime I, 4/4 significant).
  - vs. `V16_PhyMoE_SingleOnly`: Dual coordination adds significant value at high budget `B26, C=104` (**`-0.0342 pp`, `p_holm = 0.00012`, 26/32**).
- **Ordinary-UE Protection Audit (`B14, C=104`)**: `V16_PhyMoE_Sparse` achieves `98.71%` joint slot protection, `2.446%` donor P90, `0.113%` pooled external bystander P90, and `0.944%` mean per-layout slot-worst bystander P90 (`11/32` layouts exceed `1.0%`, reported transparently as a soft protection metric rather than a strict per-layout hard bound).

### 2.3 Suite 3 — Helper-Side Controlled Same-Packet Study (`985000..985031`, 4 Seeds)

| Helper Method (Identical Requests) | Outage (%) | Net Resc / Lay | Physical LP Solves / Lay | Helper MACs / Event | Unified Helper+Forecast MACs / TRP-Slot | `MoE - x` (`p_holm`) |
|---|---:|---:|---:|---:|---:|---|
| `Legacy_5Step` | 13.4732% | 68.31 | 2,024.3 | 0.0 | 0.0 | **`-0.0284 pp`** (`0.00048`, `+2.12` resc/lay) |
| `Dev4Grid_Rule` | 13.4820% | 67.66 | 1,806.3 | 0.0 | 0.0 | **`-0.0371 pp`** (`0.00010`, `+2.78` resc/lay) |
| `Helper_MoE_Misrouted` | 13.4674% | 68.74 | 1,827.0 | 328.4 | 311.3 | **`-0.0225 pp`** (`0.00010`, `+1.70` resc/lay) |
| `Helper_Dense8` | 13.4454% | 70.40 | 1,721.0 | 328.4 | 311.3 | `-0.0005 pp` (`1.000`, n.s.) |
| `Helper_Dense24` | 13.4463% | 70.33 | 1,717.6 | **985.2** | **933.8** | `-0.0015 pp` (`1.000`, n.s.) |
| **`Proposed_Helper_MoE`** | **13.4449%** | **70.44** | **`1,713.7` (`-15.3%`)** | **`328.4` (`-66.7%`)** | **`311.3` (`-66.7%`)** | **Reference (Best Overall)** |

### 2.4 Suite 4 — Unconfounded Component Ablations (`B14, C=104`, Reference `V16_PhyMoE_Sparse = 13.3738%`, `9.83b`)

| Ablated Component (Online-Exact Features & Identical Pruning) | Outage (%) | Net Resc (32 Lay) | Wire (b) | Exec OK (%) | `V16 - Ablated` | `p_raw` / `p_holm` | Wins/32 |
|---|---:|---:|---:|---:|---:|---|---:|
| **Drop Exp 0 (Single-Rescue)** | 13.3899% | 2,385.5 | 9.90 | 78.4% | `-0.0162 pp` | `0.0181` / `0.0897` | 21/32 |
| **Drop Exp 1 (Joint/Multi-Src)** | 13.4276% | 2,295.2 | 9.97 | 78.9% | **`-0.0538 pp`** | `0.00002` / **`0.00032`** | **29/32** |
| **Drop Exp 2 (Robust/Unc.)** | 13.7425% | 1,538.8 | 6.61 | 64.4% | **`-0.3687 pp`** | `0.00002` / **`0.00032`** | **32/32** |
| **Misrouted PhyMoE** | 13.7463% | 1,529.2 | 6.71 | 64.6% | **`-0.3726 pp`** | `0.00002` / **`0.00032`** | **32/32** |
| **Random Routing (Physics-Independent)** | 13.3959% | 2,371.8 | 9.86 | 78.8% | **`-0.0221 pp`** | `0.00298` / **`0.02086`** | **23/32** |
| **Loss -> CF Pure-BCE Only** | 13.3860% | 2,395.8 | 9.76 | 78.9% | `-0.0122 pp` | `0.0179` / `0.0897` | 21/32 |
| **Supervision -> Pure-Local Bandit** | 13.3984% | 2,365.8 | 9.21 | 77.9% | **`-0.0247 pp`** | `0.00594` / **`0.03564`** | **22/32** |
| **Bellman -> Legacy Rand Bellman** | 13.3601% | 2,458.0 | 9.31 | 80.7% | `+0.0137 pp` | `0.00198` / `0.01584` | 10/32 |
| **Pricing -> Greedy (0)** | 13.4925% | 2,139.8 | 10.38 | 73.7% | **`-0.1187 pp`** | `0.00002` / **`0.00032`** | **30/32** |
| **Pricing -> FixedPrice 1P** | 13.4180% | 2,318.2 | 8.03 | 82.5% | **`-0.0443 pp`** | `0.00022` / **`0.00198`** | **25/32** |
| **Pricing -> FixedPrice 2P** | 13.4187% | 2,317.0 | 7.87 | 82.8% | **`-0.0449 pp`** | `0.00018` / **`0.00180`** | **24/32** |
| **Pricing -> Pooled CreditOnly** | 13.3860% | 2,395.5 | 9.83 | 79.9% | `-0.0122 pp` | `0.0307` / `0.0920` | 17/32 |
| **Protocol -> Old 24+1b (Exact, 3-Exp)** | 13.3882% | 2,391.0 | 9.98 | 77.9% | `-0.0144 pp` | `0.0610` / `0.1221` | 21/32 |
| **Protocol -> 0-bit Receipt (Exact, u=24)** | 13.5274% | 2,055.2 | 10.03 | 52.6% | **`-0.1536 pp`** | `0.00002` / **`0.00032`** | **30/32** |
| **Zero-Routing Control: `Dense8_Old24_1b`** | 13.3859% | 2,396.0 | 10.05 | 77.7% | vs `Dense8 (16+9b)`: `-0.0054 pp` | `0.5362` / `0.5362` | 17/32 |
| **Zero-Routing Control: `Dense8_NoRcpt_0b`** | 13.5332% | 2,041.8 | 10.06 | 52.7% | vs `Dense8 (16+9b)`: **`-0.1527 pp`** | `0.00002` / **`0.00004`** | **29/32** |

- **Clean Protocol Takeaway (Zero Feature Mismatch, Zero Expert Collapse)**:
  - Receipt feedback vs. no receipt (`24+0b`) delivers a large, unconfounded **`-0.1536 pp` (`+18.0%` net rescues, `p_holm = 0.00032`)** gain on `PhyMoE` and an almost identical **`-0.1527 pp` (`+17.9%` net rescues, `p_holm = 0.00004`)** gain on zero-routing `Dense8`.
  - Under static steady-state conditions (`B14_C104`), repacking `24+1b` into `16+9b` carries rich 8-bit 4-UE capability telemetry at **zero extra wire cost** (actually saving `0.15b` wire: `9.83b` vs. `9.98b`) with slight static outage improvement (`-0.0144 pp`, n.s., `21/32` wins), and proves most valuable during non-stationary helper guard shifts (Suite 6 Shock 2: `ok%` rises `59.6% → 66.0%`, `-0.47b` wire, `-0.0390 pp` outage).

### 2.5 Suite 5 — 8-Bit FL Scarcity Curve (`937.1 KB/seed`, Sender-Side Data Scarcity) & 4-Physical-Zone Heterogeneity (`B14, C=104`)

*(Note: The `10%–50%` data-fraction curve restricts sender local training layouts per TRP while keeping the helper model and Bellman table fixed, isolating cross-TRP sender FL sharing.)*

| Sender Data Fraction | `LocalPriv_PhyMoE` | **`8-bit FedPhyMoE`** | `FedDense24` (`3×` MACs) | `FedPhyMoE - LocalPriv` (`p_holm`, Wins) | Rescue Lift |
|---|---:|---:|---:|---|---:|
| **`10%`** | 13.6555% (1,748) | **13.4696% (2,194)** | 13.3958% (2,372) | **`-0.1859 pp`** (`0.00010`, **32/32**) | **`+25.5%`** |
| **`25%`** | 13.4828% (2,163) | **13.3938% (2,377)** | 13.3884% (2,390) | **`-0.0889 pp`** (`0.00010`, **29/32**) | **`+9.9%`** |
| **`50%`** | 13.4398% (2,266) | **13.3900% (2,386)** | 13.3823% (2,405) | **`-0.0497 pp`** (`0.00012`, **26/32**) | **`+5.3%`** |
| **`100%`** | 13.4212% (2,311) | **13.3738% (2,425)** | 13.3813% (2,407) | **`-0.0474 pp`** (`0.00012`, **25/32**) | **`+4.9%`** |

*(At 100% data, `Expert-Weighted FL` vs. `StdFedAvg` is `-0.0031 pp`, `p_holm = 0.183` [n.s.]; cross-TRP parameter sharing itself is the primary FL driver rather than the weighting variant. At `10%` sender data, `FedDense24` reaches `13.3958%` because all samples train a single shared network, at `3×` active compute.)*

**4-Physical-Zone Specialization & Heterogeneity Audit (`B14, C=104`, 32 Blind Layouts)**:

| Physical Zone | Exp0 / Exp1 / Exp2 Share (%) | `Local_Opt` | `Rule_MultiUE` | `Dense8_Pruned` | **`V16_PhyMoE`** | `Priv10% → Fed10%` FL Gain |
|---|---:|---:|---:|---:|---:|---:|
| **Zone 0: Highway-HighMob** | `19.7 / 20.4 / 59.9` | 15.023% | 14.126% | 14.040% | **14.031%** | `14.236% → 14.112%` (`-0.124 pp`) |
| **Zone 1: Dense-Coupled** | `21.7 / 18.6 / 59.7` | 10.629% | 9.741% | 9.687% | **9.677%** | `9.827% → 9.770%` (`-0.057 pp`) |
| **Zone 2: O2I-FiberEdge** | `17.6 / 22.5 / 59.9` | 17.541% | 16.432% | 16.390% | **16.389%** | `16.712% → 16.498%` (`-0.214 pp`) |
| **Zone 3: Tight-Backhaul** | `22.2 / 18.9 / 59.0` | 14.345% | 13.469% | 13.415% | **13.406%** | `13.849% → 13.510%` (**`-0.339 pp`**) |

### 2.6 Suite 6 — Two-Shock Dynamic Blind Confirmation (`995000..995015`, 16 Layouts, 4 Seeds)

- **Shock 1 (Backhaul Congestion `[90, 140)`)**: **`V16_16+9b_PerSlot` (`13.0899%`, `9.76b`, `69.1%` OK, #1 overall)** beats `V16_Stationary` (`13.1937%`, **`-0.1038 pp, p_holm=0.00073, 15/16`**), `Old24+1b_Stationary` (`13.2230%`, **`-0.1330 pp, p_holm=0.00031, 16/16`**), and numerically outperforms `Old24+1b_PerSlot` (`13.1155%`, `10.22b`, `66.5%` OK, `-0.0255 pp`, n.s.), `Rule_MultiUE_16+9b` (`13.1459%`, `-0.0559 pp`), and `V15_Orig_PerSlot` (`13.1132%`, `-0.0232 pp`).
- **Shock 2 (Helper `guard_tight` Flip `[140, 200)`)**: **`V16_16+9b_PerSlot` (`14.1776%`, `9.66b`, `66.0%` OK, #1 overall)** beats `V16_Stationary` (`14.2479%`, **`-0.0702 pp, p_holm=0.0432, 11/16`**), **`Old24+1b_Stationary` (`14.3507%`, `-0.1731 pp, p_holm=0.00031, 16/16`)**, and **`Rule_MultiUE_16+9b_PerSlot` (`14.2905%`, `-0.1129 pp, p_holm=0.0248, 13/16`)**, while outperforming repaired `Old24+1b_PerSlot` (`14.2166%`, `10.13b`, `59.6%` OK) by `-0.0390 pp` (`p_wilcoxon=0.0479`, `p_holm=0.523`, `12/16` wins) with `+6.4 pp` higher acceptance and `-0.47b` lower wire bits!

---

## 3. Honest Scientific Boundaries & Limitations

1. **Offline Digital-Twin Supervision vs. Pure Online Bandit**: V16's primary model uses offline local-zone same-slot counterfactual marginal/ranking supervision during training (with strictly causal local observations during online inference). Suite 4 & Suite 2 transparently quantify this supervision gap vs. `Sup_PureLocalBandit` (`-0.0247 pp` at `B14_C104`, `p_holm=0.0356`, and `-0.046` to `-0.051 pp` at matched wire bits).
2. **Bellman Value-Table Approximation (`SameSlotMax` vs. `LegacyRand`)**: Cross-slot Bellman opportunity-cost pricing clearly dominates Greedy (`-0.1187 pp`) and dev-tuned FixedPrice 1P/2P (`-0.0443 / -0.0449 pp`). At `B14_C104`, `V16_PhyMoE + LegacyRand` achieves `13.3601%` (`9.31b`, `80.7%` OK) vs. `SameSlotMax` `13.3738%` (`9.83b`, `78.9%` OK) because `LegacyRand`'s higher empirical first-packet price (`c1`) conserves budget slightly more aggressively at `B=14`. Accordingly, the paper positions cross-slot Bellman budget pricing as the core mechanism rather than claiming `SameSlotMax` alone beats `LegacyRand`.
3. **Regime I vs. Regime II Comparison Against `Dense8_Pruned` / `Dense24_Pruned`**: `V16_PhyMoE_Sparse` statistically beats equal-compute `Dense8_Pruned` on **4/4 matched-wire points (`p_holm <= 0.049`, `32/32` layouts)** and matches `Dense24_Pruned` at **`-66.5%` to `-66.7%` fewer unified active neural MACs**. In Regime II token-bucket cells, `V16_PhyMoE_Sparse` edges `Dense8_Pruned` across all `B14` cells (`n.s.`) and trails slightly at `B8/B20/B26` (`+0.004` to `+0.014 pp`, `n.s.`).
4. **Protocol Telemetry & Ordinary-UE Protection**: Under static steady-state conditions, `16+9b` carries 4-UE capability telemetry at lower wire cost (`9.83b` vs. `9.98b`) with slight non-significant static outage gain over `24+1b` (`-0.0144 pp`), while receipt feedback overall delivers a large `-0.1536 pp` (`+18.0%`) gain over `24+0b`. External bystander P90 exceeds `1.0%` on `11/32` layouts (mean `0.944%`, pooled `0.113%`, joint slot protection `98.71%`).
5. **Simulation-Level Timing**: All MACs reflect exact PyTorch forward-hook linear-layer counts (`0.0`-MAC discrepancy) and do not constitute hardware-measured 0.5 ms latency.
