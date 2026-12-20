# Reliability-Aware Sparse Mixture-of-Experts for Distributed Multi-TRP Interference Coordination (`v10_1_wcl_final`)

Fully self-contained, BLAS-thread-deterministic, weight-free reproduction package for **V10.1-WCL** (*Reliability-Aware Sparse Mixture-of-Experts for Distributed Multi-TRP Interference Coordination Under Limited Backhaul*).

> **Weight-Free Release Policy**: Raw `.pt` checkpoints and the regenerated 81,920-sample offline dataset (`results/dev_causal_train_v10_1.npz`) are excluded from the lightweight GitHub/archive bundle. Unlike V10, **full end-to-end from-scratch retraining is 100% self-contained** via `python collect_dev_data_v10_1.py && python run_confirm_v10_1.py` with zero external directory dependencies!

---

## Verified Highlights (`800000..800015` 16 Fresh Layouts, 4 Strictly Disjoint 32-Layout Folds, `119,400` Steady Active UE-Slots)

- **BLAS-Thread-Deterministic Physics (`phy_world_v10_1.py`)**: Unique lower-triangular Cholesky `np.linalg.cholesky(C + 1e-7 I)` eliminates `eigh` sign drift -> `0.0` `Local_Opt` difference and `7.69e-10` channel relative diff between `OPENBLAS_NUM_THREADS=1` and multithreaded execution.
- **True Asynchronous Causal Feedback (`AsyncFeedbackBus`)**: Reverse 2-bit receipts arrive strictly at `>= t+2`, timeouts & 8-bit UE SE proxies at `t+3` (`AsyncLeak(t+1) = 0`, fixed cross-slot `LocalOnline` cache `t2_matched = 79`).
- **Pure Federated Learning Proof (`pFed_OP1` vs `Local_Private_NoFL_OP1`, SAME 32-layout fold, SAME `SparsePhysMoE`, SAME epochs/gate/async adapter, ZERO FedAvg)**:
  - **Family A (Active-UE Outage)**: **`+0.0995 pp`** (`14.380% -> 14.280%`, `14/16` wins, `p_holm = 0.00494`)
  - **Family B (Execution Efficiency `ok%`)**: **`+5.14 pp`** (`70.4% -> 75.5%`, `16/16` wins, `p_holm = 0.00018`)
  - **Family C (Deep-Tail P5 SE)**: **`+0.0038 bit/s/Hz`** (`1.0253 -> 1.0291`, `14/16` wins, `p_holm = 0.00522`)
  - **`6.9x` lower cross-fold std** (`±0.010 pp` vs `±0.069 pp`).
- **Exact Law-of-Total-Expectation Dual-CB Decomposition (`decomp`)**: Beats `iw`, `mean`, and `product` by `0.120–0.172 pp` on 16 confirmation layouts and prevents Dual-CB collapse (`17.2%` vs `0.0%–4.5%`), with **`0.00e+00`** exact neutrality at `peer_rel = 1`.
- **Confirmation-Measured Sparse Compute & Protection**:
  - `SparsePhysMoE` uses **`4,578` real active MACs** (`122,880` confirmation routing calls) — **`-22.3%` below `DenseMatched` (`5,895` MACs)** and **`-82.2%` below `DenseSetMLP` (`25,656` MACs)** — with **`±0.010 pp` 4-fold std** (`8.3x` more stable than `DenseMatched`).
  - Tightened protection satisfies **BOTH pooled (`0.140%`) AND per-slot worst external bystander P90 (`0.975% <= 1.0%`)**, `NewOut = 0.0188%`, `Joint = 97.88%` (`min layout = 93.33%`).
- **Pre-Registered P5 SE & 16-Layout Two-Shock Dynamic Suite (`820000..820015`, `switch_slot=80` + `guard_switch_slot=160`)**:
  - Stationary `pFed_OP1` beats strongest analytical `Rule_CB_14b_Adapt` on deep-tail **P5 SE by `+0.0105 bit/s/Hz` (`14/16`, `p_holm = 0.00122`)** (while `Rule_CB_14b_Adapt` wins binary threshold outage `14.061%` vs `14.280%`).
  - Under two-shock dynamics, `pFed_MoE (g=0.92)` achieves the **lowest wasted control bits (`3.78b`)**, **highest rescued UEs per 100 control bits (`0.377`)**, and **fastest adaptive recovery (`18.2` slots)** across all 6 competitors, while significantly beating `Rule_CB_Adapt` on both `ok%` (`+3.23 pp`, `p_holm=0.0030`) and `P5 SE` (`+0.0082`, `p_holm=0.0005`), and beating `Pers_DenseSetMLP` on `ok%` (`+1.67 pp`, `p_holm=0.0029`).
- See [FINAL_AUDIT_REPORT_V10_1.md](FINAL_AUDIT_REPORT_V10_1.md) for every exact table, hypothesis test, and candid limitation.

---

## Instant Read-Only Verification & End-to-End Reproduction

```bash
# 1. Strictly read-only audit (< 10 seconds): SHA-256 + P0 physics/BLAS/neutrality/async + <1e-10 stats recomputation
python verify_v10_1.py --check

# 2. Regenerate all 3 IEEE WCL PNG + PDF figures from locked JSON outputs
python figures_v10_1.py

# 3. Optional full from-scratch retraining & confirmation (100% standalone, zero external dependencies)
python collect_dev_data_v10_1.py
python run_confirm_v10_1.py
```
