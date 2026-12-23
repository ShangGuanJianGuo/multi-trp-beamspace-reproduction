# V15-WCL Final Audit Report: Dual-Ended Distributed Physical MoE with Equal-Budget 16+9-Bit Capability Feedback and Pure-Local Bandit Federated Learning

- **Workspace**: `v15_wcl_final/` (100% Self-Contained Release; zero external runtime dependencies on V8–V14)
- **Training & Tuning Pools (Dev Only, Strictly Disjoint from Blind Confirmation)**:
  - Helper-local certified LP training pool: `100000..100031` (`32` layouts, `N = 13,190` single-request events, zero air-interface counterfactuals).
  - Sender-local pure causal bandit training pool: `100032..100079` (`48` layouts, `N = 44,480` executed-action observations, `roles = [11,803, 23,400, 9,277]`, **zero unchosen counterfactual oracle**).
  - Dev hyperparameter tuning pool (`FixedPrice 1P/2P`, `tau_ee`, `dual_prune_slack`): `220000..220007` (`8` layouts), frozen in `results/frozen_manifest_v15.json` before blind evaluation.
- **True One-Shot Locked Blind Confirmation Pools (Never Previously Evaluated in V8–V14)**:
  1. **32 Static Blind Layouts**: `980000..980031` (`160` slots, steady `[40, 160)`, **`239,760`** active UE-slots, `Local_Opt` outage = **`13.5451%`**).
  2. **16 Two-Shock Dynamic Blind Layouts**: `990000..990015` (`200` slots, Shock 1 backhaul congestion @ `t=90`, Shock 2 helper `guard_tight` flip @ `t=140`).
- **Statistical & Integrity Protocol**: All learned methods average across **4 independent random training seeds (`1011, 2022, 3033, 4044`)** trained with 8-bit quantized FL (`433 KB` Sender + `598 KB` Helper = **`1.03 MB`** per seed across 16 TRPs). Layout-level paired nonparametric inference (50,000-draw sign-flip permutation for `n=32`, exact $2^{16}$ sign-flip for `n=16`, 10,000-draw bootstrap 95% CI, Holm-Bonferroni correction) is independently recomputed in pure NumPy/SciPy (`verify_v15.py --check`, `< 1e-10` tolerance). All 7 prior frozen archives (`V8..V12`) remain 100% byte-for-byte intact.

---

## 1. Key Architectural & Protocol Upgrades Over V12

1. **Equal-Reservation `16-bit Request + 9-bit 4-UE Capability Receipt = 25 bits` Wire Protocol (`protocol_v15.py`)**:
   - Eliminates redundant source-TRP bits in the 24-bit CB frame (`WIDTH = (1, 2, 4, 5, 4) = 16 bits`) and reallocates the saved 8 bits into a `9-bit` return receipt (`1-bit ACK + 4 × 2-bit` helper capability grades for all 4 UEs of the requesting TRP). Total budget reservation remains **strictly 25 bit (Single) / 50 bit (Dual)**; timed-out packets consume only **16 wire bits** (vs. 24 bits legacy).
2. **Sender-Side 13-Action Multi-UE × Multi-Peer Epistemic MoE (`SenderEpistemicMoE`, `934` params)**:
   - Jointly selects *whether* to coordinate, *which* weak UE (`u0` vs. `u1`), *which* neighbor TRP(s), and *Single vs. Dual* using 3 hard-routed epistemic specialists (`Role 0: Unprobed/Stale`, `Role 1: Helper-Constrained`, `Role 2: Helper-Capable`, `272` MACs/candidate), plus optional exact Bellman-upper-bound & blocked-peer Dual pruning (`Proposed_V15_DualMoE_Sparse`, **`1,244`** Sender MACs/feasible slot).
3. **Helper-Side 3-Expert Physical Protection MoE (`HelperRegimeMoE`, `1,038` params)**:
   - Uses strictly helper-local refreshed CSI and protection headroom (`has weak UE < 1.5`, `critical UE in [1.5, 2.45)`, `high headroom >= 2.45`) to predict a monotonic 9-level suppression feasibility curve, choose 4 ordered certified LP trials (`286.1` MACs/event, **`-66.7%`** vs. `Helper_Dense24`), and emit the 8-bit 4-UE capability forecast.
4. **100% Pure-Local Causal Bandit Federated Training (`train_eval_v15.py`)**:
   - Removes all offline global counterfactual teachers: each TRP trains solely from its own local LP outcomes (helper side) and executed-action UE SE outcomes (sender side), coordinated via 8-bit quantized FL.

---

## 2. Locked Blind Confirmation Results (`980000..980031`, 32 Layouts, 4 Seeds)

### 2.1 Suite 1 — Multi-Budget Per-TRP Token-Bucket Frontier (`Local_Opt = 13.5451%`)

| Policer Cell | `Rule_V12` (24+1b) | `Rule_MultiUE` (16+9b) | `FlatDense13` (16+9b) | `Dual_SetDense24` (16+9b) | `V15_DualMoE` (16+9b) | **`V15_DualMoE_Sparse`** | `DualMoE - Rule_V12` (`p_holm`, Wins) | `DualMoE - FlatDense` (`p_holm`) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| **`B8, C=104`** | 12.9992% (1,310) | 12.9558% (1,414) | 12.9926% | 12.9268% | 12.9417% (1,448) | **12.9375% (1,458)** | **`-0.0576 pp`** (`0.00012`, 27/32) | **`-0.0509 pp`** (`0.00012`) |
| **`B14, C=52`** | 12.7752% (1,848) | 12.7122% (2,000) | 12.7514% | 12.6661% | 12.6860% (2,062) | **12.6851% (2,064)** | **`-0.0892 pp`** (`0.00012`, 29/32) | **`-0.0655 pp`** (`0.00012`) |
| **`B14, C=104`** | 12.7087% (2,008) | 12.6379% (2,179) | 12.6845% | 12.6044% | 12.6102% (2,244) | **12.6064% (2,254)** | **`-0.0985 pp`** (`0.00012`, 29/32) | **`-0.0743 pp`** (`0.00012`) |
| **`B14, C=208`** | 12.6714% (2,098) | 12.5905% (2,293) | 12.6455% | 12.5878% | 12.5935% (2,284) | **12.5878% (2,298)** | **`-0.0779 pp`** (`0.00018`, 23/32) | **`-0.0520 pp`** (`0.00016`) |
| **`B20, C=104`** | 12.5530% (2,383) | 12.4370% (2,661) | 12.4931% | 12.3874% | 12.3981% (2,754) | **12.3948% (2,762)** | **`-0.1549 pp`** (`0.00012`, 31/32) | **`-0.0950 pp`** (`0.00012`) |
| **`B26, C=104`** | 12.3631% (2,838) | 12.2821% (3,033) | 12.3382% | 12.2456% | 12.2684% (3,065) | **12.2625% (3,079)** | **`-0.0946 pp`** (`0.00012`, 27/32) | **`-0.0698 pp`** (`0.00012`) |

- **Primary Cell Compute-Accuracy Pareto (`B14, C=104`, exact `0.0`-MAC PyTorch hook parity)**:
  - **`Proposed_V15_DualMoE_Sparse`**: Outage = **`12.6064%`** (`2,253.5` net rescues, **`+12.2%`** vs. V12 Rule), Wire = **`9.32b`**, Exec OK = **`79.6%`**, Combined Active Neural MACs = **`1,571`** (`1,244` Sender + `327` Helper).
  - vs. `Dual_SetDense8` (`12.6154%`, `2,232.0` rescues, `9.43b` wire, `77.1%` OK, `1,704` MACs): **strictly better on outage, rescues, wire bits, Exec OK, and MACs**.
  - vs. `Dual_SetDense24` (`12.6044%`, `2,259.0` rescues, `9.35b` wire, `78.8%` OK, **`5,275` MACs**): matches accuracy within `+0.0020 pp` (n.s.) while cutting **combined neural MACs by `-70.2%` (`3.36x` reduction)** with lower wire bits and higher Exec OK.
  - vs. `Dual_SetDense24_SelfEE` (`12.5995%`, `9.36b` wire, `79.0%` OK, **`4,378` MACs**): cuts **combined neural MACs by `-64.1%` (`2.79x` reduction)**.
  - vs. `V15_MoE_SingleOnly` (`12.6245%`, `2,209.8` rescues, `9.77b` wire): Dual improves outage (`-0.0142 pp`, `p = 0.0394`) while saving `0.45b` wire bits.
- **Ordinary-UE Protection Audit (`B14, C=104`)**: `Proposed_V15_DualMoE_Sparse` maintains `98.28%` joint slot protection, `2.466%` donor UE P90, `0.103%` requester-other UE P90, `0.111%` pooled external bystander P90, and `0.950%` mean per-layout slot-worst bystander P90 (`8/32` layouts exceed `1.0%`, reported transparently as a protection metric).

### 2.2 Suite 3 — Helper-Side Controlled Same-Packet Study (`980000..980031`, 4 Seeds)

| Helper Method (Identical Incoming Requests) | Outage (%) | Net Rescues / Layout | Physical LP Solves / Layout | Helper MACs / Event | `Helper_MoE - x` (`p_holm`) |
|---|---:|---:|---:|---:|---|
| `Legacy_5Step` | 12.8828% | 49.71 | 1,745.9 | 0.0 | `-0.0097 pp` (`+0.73` resc/lay, CI `[+0.13, +1.38]`) |
| `Dev4Grid_Rule` | 12.9053% | 48.02 | 1,404.2 | 0.0 | **`-0.0322 pp`** (`p_holm = 0.00010`, `+2.41` resc/lay) |
| `Helper_MoE_Misrouted` | 12.8882% | 49.30 | 1,333.1 | 286.1 | **`-0.0151 pp`** (`p_holm = 0.00040`, `+1.13` resc/lay) |
| `Helper_Dense8` | 12.8711% | 50.59 | 1,245.3 | 286.1 | `+0.0020 pp` (`p_holm = 0.309`, n.s.) |
| `Helper_Dense24` (`1,034p`) | 12.8711% | 50.59 | 1,244.6 | **858.4** | `+0.0020 pp` (`p_holm = 0.309`, n.s.) |
| **`Proposed Helper_MoE` (`1,038p`)** | **12.8731%** | **50.44** | **`1,240.4` (`-29.0%`)** | **`286.1` (`-66.7%`)** | **Reference** |

### 2.3 Suite 4 — Sender Expert Irreplaceability, Bellman Pricing & Protocol Ablations (`B14, C=104`)

| Ablated Component | Outage (%) | Net Rescues (32 Lay) | Exec OK (%) | `DualMoE - Ablated` | **`p_holm`** | Wins/32 |
|---|---:|---:|---:|---:|---:|---:|
| **Drop Role-0 Expert (Unprobed)** | 12.7845% | 1,825.5 | 63.4% | **`-0.1743 pp`** | **`0.00016`** | **32/32** |
| **Drop Role-1 Expert (Constrained)** | 12.7817% | 1,832.0 | 68.0% | **`-0.1714 pp`** | **`0.00016`** | **32/32** |
| **Drop Role-2 Expert (Capable)** | 12.8721% | 1,616.8 | 72.5% | **`-0.2618 pp`** | **`0.00016`** | **32/32** |
| **Bellman -> `Greedy (0)`** | 12.7078% | 2,010.2 | 74.5% | **`-0.0975 pp`** | **`0.00016`** | **29/32** |
| **Bellman -> `FixedPrice (1P)`** | 12.6756% | 2,087.0 | 80.2% | **`-0.0654 pp`** | **`0.00016`** | **27/32** |
| **Bellman -> `FixedPrice (2P)`** | 12.6641% | 2,115.2 | 81.4% | **`-0.0538 pp`** | **`0.00016`** | **24/32** |
| **Bellman -> `Pooled CreditOnly DP`** | 12.6319% | 2,192.2 | 79.4% | **`-0.0217 pp`** | **`0.00048`** | **23/32** |
| **Protocol -> `0-bit Receipt (u=24)`** | 13.1065% | 1,052.8 | 49.9% | **`-0.4962 pp`** | **`0.00016`** | **32/32** |

### 2.4 Suite 5 — Pure-Local Causal Bandit Federated Learning Scarcity Curve (`B14, C=104`)

| Local Bandit Data Fraction | `LocalPriv_MoE` (Outage / Net Resc) | **`8-bit FedMoE`** (Outage / Net Resc) | `FedSetDense24` (`3x` MACs) | `FedMoE - LocalPriv` (`p_holm`, Wins) | Rescue Lift |
|---|---:|---:|---:|---|---:|
| **`10%`** | 13.0690% / 1,143.2 | **12.6709% / 2,098.2** | 12.6134% / 2,237.0 | **`-0.3981 pp`** (`0.00010`, **32/32**) | **`+83.5%`** |
| **`25%`** | 12.9710% / 1,377.2 | **12.6341% / 2,186.8** | 12.6089% / 2,247.2 | **`-0.3369 pp`** (`0.00010`, **32/32**) | **`+58.8%`** |
| **`50%`** | 12.8065% / 1,772.2 | **12.6093% / 2,246.2** | 12.5962% / 2,278.2 | **`-0.1972 pp`** (`0.00010`, **32/32**) | **`+26.7%`** |
| **`100%`** | 12.7355% / 1,943.2 | **12.6102% / 2,244.2** | 12.6044% / 2,259.0 | **`-0.1252 pp`** (`0.00010`, **31/32**) | **`+15.5%`** |

*(At 100% data, `Expert-Weighted FL` vs. `StdFedAvg` shows `+0.0025 pp`, `p_holm = 0.375` [n.s.]; cross-TRP parameter sharing itself is the proven FL driver, not aggregation weighting.)*

### 2.5 Suite 6 — Two-Shock Dynamic Blind Confirmation (`990000..990015`, 16 Layouts, 4 Seeds)

- **Shock 1 (Backhaul Congestion `[90, 140)`)**: `V15_16+9b_PerSlot` (`14.1093%`) beats `V15_Stationary` (`14.2603%`, **`-0.1510 pp`, `p_holm = 0.00049`, `15/16`**) and `Old24+1b_Stationary` (`14.2358%`, **`-0.1265 pp`, `p_holm = 0.03998`, `12/16`**), matching `Old24+1b_PerSlot` (`14.1033%`).
- **Shock 2 (Helper `guard_tight` Flip `[140, 200)`)**: **`V15_16+9b_PerSlot` (`13.9756%`)** achieves the **lowest outage of all methods**, beating `V15_Stationary` (`14.0908%`, **`-0.1152 pp`, `p_holm = 0.00787`, `14/16`**), `Old24+1b_Stationary` (`14.0821%`, **`-0.1065 pp`, `p_holm = 0.00342`, `14/16`**), `Rule_MultiUE_24+1b_PerSlot` (`14.0376%`, `-0.0620 pp`, raw `p = 0.0244`, `12/16`), and `Old24+1b_PerSlot` (`14.0093%`, `-0.0337 pp`, raw `p = 0.0650`, `12/16`).

---

## 3. Honest Scope Boundaries & Limitations

1. **Strict Matched-Realized-Wire-Bit Regime I (Suite 2)**: When artificially matching realized wire bits (`6.0 / 8.0 / 10.0 bit/TRP/slot`) via bucket sweeps, the analytical `Rule_MultiUE_16+9b` is more bit-conservative than pure-local bandit Bellman (`+0.093` to `+0.116 pp` at matched realized wire bits). Under realistic per-TRP token-bucket policers (Regime II, where idle budget is converted into rescues), `V15_DualMoE_Sparse` beats `Rule_V12` on **6/6 cells** (`-0.058` to `-0.155 pp`) and outperforms `Rule_MultiUE_16+9b` in point estimate on **6/6 cells**.
2. **MoE vs. Parameter-Matched `SetDense24`**: On equal 32-D features, MoE's primary verified advantage over `Dual_SetDense24` is **compute efficiency (`-70.2%` combined active neural MACs at virtually identical accuracy, and `-64.1%` vs. `Dual_SetDense24_SelfEE`)**, NOT superior raw outage accuracy. At extreme `10%` data scarcity, shared `FedSetDense24` retains an accuracy edge (`12.6134%` vs. `12.6709%`) at `3.35x` higher MACs.
3. **Simulation-Level Timing**: Reported MACs cover neural linear layers only (verified `0.0`-MAC discrepancy via PyTorch forward hooks) and do not constitute hardware-measured 0.5 ms real-time latency.
