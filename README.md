# Distributed Multi-TRP Physics Sparse MoE + Online Personalized FL (`pFed-PhysMoE`)

Reproducible IEEE WCL experimental codebase, frozen pre-registered configuration, core experimental logs, and publication figures for **causal distributed Multi-TRP interference coordination** using a two-stage coarse-to-fine sparse physical Mixture-of-Experts (`SparsePhysMoE`) with online per-peer personalized federated learning (`pFed-PhysMoE`).

> **Note:** Trained `.pt` weight checkpoints and regenerable `dev_causal_train*.npz` caches are intentionally excluded from this repository (see `.gitignore`); all scripts reproduce every experiment, figure, and statistical verification from scratch.

---

## Architecture Overview (`SparsePhysMoE` + `pFed-PhysMoE`)

- **Causal Physical Layer (`phy_world_v9.py`, `power.py`, `spatial.py`, `exchange.py`)**:
  - 16 TRPs (`4×4` 640 m torus, `M=12`, `K=4` UEs/TRP from a 112-UE 3GPP UMi NLOS RSRP pool), exact multi-lag signed-$J_0$ Jakes trajectories, physical oscillator closure ($f_b - f_a, \psi_b - \psi_a$), exact 13-symbol FFT OFDM evaluation including bystander coherent cross-terms (`< 1e-12`), bit-exact 24-bit CB / 48-bit CJT frames (`24/24` and `48/48` single-bit flip sensitivity), and `< 20 μs` local coupled Z-matrix LP protection (`protect()`).
  - Toggleable realistic persistent multi-vendor/multi-slice operational heterogeneity (`hetero_latent=True` vs homogeneous control `hetero_latent=False`) strictly hidden from sender `View`.
- **Two-Stage Coarse-to-Fine Sparse MoE (`models_v9.py`)** (`7,354` total parameters):
  - **Stage A (`RegimeGate`, `936 MACs`)**: Routes each TRP-slot conditioned on strictly local causal features, explicit budget prices $(\lambda_{\text{ctrl}}, \lambda_{\text{data}})$, and local peer reliability summaries; **early-exits on `Local`** (`52.1%` of slots, zero expert evaluations).
  - **Stage B (Top-1 Sparse Expert Dispatch)**: Executes only one dedicated physical specialist — `SingleCBExpert` (24b CB), strictly permutation-equivariant DeepSets `DualCBExpert` (48b Dual-CB), or `CJTExpert` (48b + 2808b CJT) — cutting active MACs by **`82.7%`** (`3,880` vs `22,488`) and P50 single-thread embedded CPU latency by **`2.18×`** (`29.6 μs` vs `64.5 μs`) vs parameter-matched `DenseSetMLP` (`7,582` params).
- **Online Personalized FL (`federated_v9.py`, `confirm_v9_final.py`)**:
  - **Shared (Federated)**: Universal physical experts + `RegimeGate` trained via **Expert-Count-Weighted (ECW) 8-bit quantized FedAvg** (`4.22 MB` total UL+DL across 16 TRPs, `13.28 KB/TRP/round`).
  - **Local Private**: Per-TRP `OnlinePeerAdapterV2` maintains conjugate Beta/Bayesian posteriors `(p_arr, p_acc^CB, p_acc^JT, kappa_coh)` updated strictly online from explicitly-billed 2-bit reverse execution receipts and 8-bit local target UE SE proxies.

---

## Frozen 16-Layout Non-IID Confirmation Highlights (`500000..500015`, 163,840 UE-Slots)

All reverse 2-bit execution receipts are **explicitly billed** inside `TotCtrl`. Paired tests use 20,000 layout bootstrap resamples, exact $2^{16}=65,536$ two-sided sign-flip permutation tests, and Holm-Bonferroni correction (see [`FINAL_AUDIT_REPORT.md`](FINAL_AUDIT_REPORT.md) and [`results/confirmation_results.json`](results/confirmation_results.json)):

| Comparison (`pFed-PhysMoE OP-1`, `12.298%` Outage, `12.37b` incl. 2b receipts, `ok=73.9%`) | Paired Outage Gain | 95% Bootstrap CI | Layout Wins | Holm-Adj. $p$ |
|---|---:|---|---:|---:|
| vs `Local_Opt` (0-bit baseline, `13.662%`) | `+1.3649 pp` | `[+1.2406, +1.4968]` | `16/16` | `0.00027` |
| vs `Local_Only_MoE` (0 FL, `12.610%`, `15.89b + 180.8b data`) | `+0.3128 pp` | `[+0.2154, +0.4172]` | `16/16` | `0.00027` |
| vs `Global_Unfold_OP1` (`12.522%`, `11.85b`) | `+0.2241 pp` | `[+0.1571, +0.2895]` | `16/16` | `0.00027` |
| vs `pFed_NoReceipt_OP1` (`12.516%`, `12.38b`, `ok=55.3%`) | `+0.2187 pp` | `[+0.1708, +0.2657]` | `16/16` | `0.00027` |
| vs `FedPer_OP1` (4-mode bias, `12.500%`, `11.91b`, `ok=56.6%`) | `+0.2020 pp` | `[+0.1478, +0.2573]` | `16/16` | `0.00027` |
| vs `Global_FedAvg_OP1` (`12.479%`, `12.25b`, `ok=54.6%`) | `+0.1811 pp` | `[+0.1355, +0.2286]` | `16/16` | `0.00027` |
| vs Equal-Budget `Rule_14b` (`12.453%`, `12.16b + 5.8b data`) | `+0.1554 pp` | `[+0.0866, +0.2279]` | `13/16` | `0.00211` |
| vs `Pers_DenseSetMLP_OP1` (`12.329%`, `11.98b + 11.2b data`) | `+0.0317 pp` | `[-0.0352, +0.0973]` | `11/16` | `0.75287` (5.8× fewer MACs, 2.18× CPU speedup) |

- **Ordinary-UE Protection**: `NewOut = 0.0391% <= 0.05%`, `Joint >= 95%`, external bystander UE `P90 = 0.249% << 1.0%`.
- **Homogeneous Control (`hetero_latent=False`, 8 unseen layouts `510000..510007`, equal 14b budget)**: `pFed vs Global = -0.0711 pp` (`p_exact = 0.0859`, n.s.), confirming zero spurious over-personalization when hidden Concept Shift is disabled.

### Figures

![Budget-Outage Pareto and Protection](results/figures/fig1_phy_budget_protection.png)
![SparsePhysMoE Compute-Accuracy Pareto and Zone Routing](results/figures/fig2_moe_regime_pareto.png)
![Frozen 16-Layout Non-IID Gains and Cold-Start](results/figures/fig3_pfed_noniid_coldstart.png)

---

## Repository Structure

```text
.
├── phy_world_v9.py              # 16-TRP causal Jakes PHY world + oscillator closure + hidden operational traits
├── power.py                     # Local_Opt baseline & <20 us Z-matrix coupled SINR LP protect()
├── spatial.py                   # Exact projected active-set local leakage solver
├── exchange.py                  # Bit-exact 24b CB / 48b CJT codec, transport shaper, Rule/CuiSIIR
├── frontend.py                  # Causal arrival-only feature extractor, parameterizer, 2b receipt extractor
├── models_v9.py                 # SparsePhysMoE + matched DenseSetMLP / SingleUnfold / ReuseSingle2x / SlowGate
├── stage0_audit.py              # Stage 0 integrity tests & 32-layout PHY benchmark
├── train_moe_v9.py              # Stage 1 causal dataset builder, GPU trainer, CPU latency & hook audit
├── federated_v9.py              # Stage 2 8-bit quantized FedAvg + online pFed-PhysMoE & cold-start
├── confirm_v9_final.py          # Stage 3 pre-registered frozen 16-layout confirmation & exact stats
├── figures_v9_final.py          # Programmatic IEEE WCL figure generator (PNG + PDF)
├── verify_v9_final.py           # Standalone end-to-end physics, seed-disjointness & <1e-10 stat verifier
├── FINAL_AUDIT_REPORT.md        # Full quantitative audit report & transparent limitations
├── requirements.txt
└── results/
    ├── stage0_audit.json
    ├── stage1_moe_val.json
    ├── stage2_pfed_results.json
    ├── confirmation_plan.json        # Frozen pre-registered config, seeds, calibrated prices & hypotheses
    ├── confirmation_results.json     # Complete confirmation tables, bootstrap CIs & permutation p-values
    ├── confirm_raw_per_layout.npz    # Raw per-layout arrays for independent statistical recomputation
    └── figures/
        ├── fig1_phy_budget_protection.{png,pdf}
        ├── fig2_moe_regime_pareto.{png,pdf}
        └── fig3_pfed_noniid_coldstart.{png,pdf}
```

## Quick Start & Verification

```bash
pip install -r requirements.txt

# 1. Independently verify physics/protocol integrity & recompute all confirmation stats from raw .npz (< 15s)
python -u verify_v9_final.py

# 2. Regenerate all 3 IEEE WCL figures directly from locked JSON/NPZ outputs
python -u figures_v9_final.py

# 3. Full end-to-end reproduction from scratch (GPU recommended for training)
python -u stage0_audit.py
python -u train_moe_v9.py
python -u federated_v9.py
python -u confirm_v9_final.py
```
