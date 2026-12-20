# Reliability-Aware Sparse Mixture-of-Experts for Distributed Multi-TRP Interference Coordination (`v10_wcl_verified`)

Reproducible code, configuration, locked experimental results, vector/raster IEEE WCL figures, and strictly read-only independent verification scripts for **V10-WCL** (*Reliability-Aware Sparse Mixture-of-Experts for Distributed Multi-TRP Interference Coordination with Limited Backhaul*).

> **Weight-Free Release Policy**: Raw `.pt` model weight checkpoints and large regenerated training dumps (`dev_causal_train_v2.npz`) are intentionally excluded from the GitHub/archive release to keep the repository lightweight. All reported tables, 20,000-bootstrap 95% CIs, exact $2^{16}$ permutation tests, Holm-Bonferroni corrections, and publication figures are directly auditable from `results/confirm_raw_v10.npz`, `results/confirmation_results_v10.json`, and `results/p1_ablations_v10.json` to `< 1e-10` precision.

---

## Key Verified Results (16 Fresh Layouts `700000..700015`, 4 Independent Seeds, `120,240` Steady Active UE-Slots)

- **True Asynchronous Feedback (`AsyncFeedbackBus`)**: Reverse 2-bit execution receipts arrive strictly at `t + 1 + max(1, ceil(bh[b,a]/0.5)) >= t+2`, timeouts at `t+3`, and 8-bit UE SE proxies at `t+3` (`AsyncLeak(t+1) = 0`, permutation equivariance error `1.14e-13`).
- **100% Decentralized Local Baselines + 4 Independent Replicates** (`seeds = {1011, 2022, 3033, 4044}`, each subsampling 96/128 dev layouts):
  - **`pFed_OP1` (`SparsePhysMoE`, 5,763 active MACs)**: Outage = **`12.828% ± 0.011%`** (`-9.06%` vs `14.106%` `Local_Opt`), P5 SE = **`1.0731`** bit/s/Hz, Execution Efficiency **`ok = 78.5%`**, Total Control = **`12.12 b/TRP/slot`** (incl. 2-bit async receipts), Data = **`2.7 b/TRP/slot`**, Steady `NewOut = 0.0394% <= 0.05%`, Strict External Bystander P90 = **`0.245% << 1.0%`**.
  - **Execution Efficiency (`Family B`, 5/5 Significant after Holm)**: **`+24.15 pp`** vs `Global_FedAvg_OP1` (`54.4% -> 78.5%`, `p_holm = 0.00015`, `-52.9%` wasted control packets) and **`+1.03 pp`** vs fixed param-matched `Pers_DenseSetMLP_OP1` (`77.5% -> 78.5%`, `13/16` wins, `p_holm = 0.00803`) at **`-77.5%` fewer active MACs**.
  - **Independent FL Value (`H5`)**: Beats `Local_Only_Adapt` (0 FL + identical `OnlinePeerAdapterV3` + 2-bit async receipts) by **`+0.4400 pp`** (`16/16` wins, `p_holm = 0.00034`).
  - **Independent Sparse MoE Value (`H10`)**: Beats FLOP-matched `Pers_DenseSmall_OP1` (`4,662` MACs) by **`+0.0394 pp`** (`13/16` wins, `p_holm = 0.00366`) and matches/edges fixed param-matched `Pers_DenseSetMLP_OP1` (`25,656` MACs, `+0.0175 pp`, `p = 0.154`) with `2.5x` lower seed std (`±0.011` vs `±0.027`).
  - **Single-Factor Heterogeneity (`620000..620007`)**: Congestion-only `+0.184 pp` (`p=0.0078`, `ok +23.0 pp`), URLLC guard-only `+0.078 pp` (`p=0.0391`, `ok +14.6 pp`), Sync-drift-only Zone-2 CJT `+0.446 pp` (`p=0.0312`).
  - **Non-Stationary Congestion Rotation (`switch_slot=100`, `630000..630007`)**: Forgetting `pFed_Forgetting` ($\gamma=0.92$) achieves `14.582%` post-switch outage and `71.1%` `ok`, outperforming stationary `pFed` (`14.642%`, `66.3%`), `Global_FedAvg` (`14.643%`, `54.8%`), and `Rule_14b_Adapt` (`14.616%`, `67.0%`).
  - **Homogeneous Control (`710000..710007`)**: Zero overfitting (`Delta = +0.0058 pp`, `p = 0.8906`).
  - **Candid Boundary (`H8`)**: Strong CB-only analytical `Rule_CB_14b_Adapt` ties `pFed_OP1` in binary outage (`12.804%` vs `12.828%`, `p = 0.382`), while `pFed_OP1` achieves higher deep-tail P5 SE (`1.0731` vs `1.0601`), higher `ok%` (`78.5%` vs `77.1%`), and better non-stationary tracking. See [FINAL_AUDIT_REPORT_V10.md](FINAL_AUDIT_REPORT_V10.md) for full details and caveats.

---

## Repository Layout

| File | Role |
|---|---|
| `phy_world_v9.py` | 16-TRP / 64-UE 3GPP-calibrated OFDM Multi-TRP physical world with toggleable single-factor heterogeneity (`het_cong`, `het_guard`, `het_sync`) & `switch_slot` non-stationary rotation |
| `power.py`, `spatial.py`, `exchange.py` | Local RZF/MMSE + LP ordinary-UE protection, 24-bit CB & 48-bit CJT bit-exact packet codecs, receiver-side execution & 2-bit receipts |
| `frontend.py` | Permutation-invariant feature extraction, continuous action parameterization, and byte-level frame assembly |
| `models_v10.py` | Shared exact neutral-1.0 `apply_peer_modulation()`, `SparsePhysMoE` (`RegimeGate` + 3 physical experts), fixed `DenseSetMLP`, FLOP-matched `DenseSmall`, fixed `SingleUnfold` |
| `engine_v10.py` | `AsyncFeedbackBus`, `OnlinePeerAdapterV3` (with forgetting $\gamma$), decentralized per-TRP `fit_decentralized_local_baselines`, ECW 8-bit FedAvg, unified steady-state `[40..160)` evaluation & exact paired statistics |
| `p0_audit_v10.py` | P0 integrity, neutrality (`0.00e+00`), OFDM replay (`<1e-12`), and async causality unit tests |
| `p1_ablations_v10.py` | Full sender-side single-thread CPU latency benchmark, single-factor A/B/C ablations, and non-stationary congestion switching |
| `run_p1_p2_v10.py` | Complete 4-seed retraining + dev-val calibration + frozen 16-layout confirmation + 8-layout homogeneous control runner |
| `figures_v10.py` | Reproduces all 3 IEEE WCL figures (`PNG` + `PDF`) directly from locked `results/*.json` |
| `verify_v10.py` | Strict two-mode auditor (`--check` is 100% read-only; `--generate` freezes `SHA256.json`) |
| `results/` | Locked `p0_audit_v10.json`, `confirmation_plan_v10.json`, `p1_ablations_v10.json`, `confirmation_results_v10.json`, `confirm_raw_v10.npz`, and `figures/fig{1,2,3}_*.{png,pdf}` |

---

## Instant Read-Only Verification (`< 5 seconds`)

```bash
python verify_v10.py --check
```

This verifies byte-for-byte SHA-256 integrity against `SHA256.json`, re-runs all P0 physics/codec/neutrality/async-causality unit tests, verifies strict seed-partition disjointness, checks hard steady-state ordinary-UE protection bounds, and independently recomputes every table, 20,000-bootstrap CI, exact $2^{16}$ permutation p-value, and Holm-Bonferroni correction from `results/confirm_raw_v10.npz` to `< 1e-10`.

To regenerate the 3 publication figures from locked JSON outputs:

```bash
python figures_v10.py
```
