# V15-WCL Final: Dual-Ended Distributed Physical MoE & Pure-Local Bandit FL for Multi-TRP Interference Coordination

Self-contained, reproducible IEEE WCL artifact implementing **Dual-Ended Distributed Physical MoE** with an **equal-reservation `16-bit request + 9-bit 4-UE capability receipt (= 25 bit)`** wire protocol, **finite-horizon Bellman budget pricing**, and **100% pure-local causal bandit 8-bit federated learning** (zero global counterfactual oracle).

## Quick Verification (Read-Only Integrity + Unit + Pure-NumPy Stats Recomputation)

```powershell
python verify_v15.py --check
```

## Full From-Scratch Reproduction

```powershell
python unit_tests_v15.py
python step1_train_freeze_v15.py
python step2_confirm_blind_v15.py
python plot_v15.py
python verify_v15.py --check
```

## Key Verified Blind Results (`980000..980031`, 32 Layouts, 239,760 Active UE-Slots, 4 Seeds)

- **Multi-Budget Token-Bucket Frontier (`B8`–`B26`)**: Beats V12 single-UE rules significantly on **6/6 cells (`p_holm <= 0.00018`, `+8.5%` to `+15.9%` more net rescues; `+12.2%` at primary `B14, C=104`)** and crushes unstructured `FlatDense13` on **6/6 cells (`p_holm <= 0.00016`)**.
- **Dual-Ended Compute & Solver Efficiency**: `Proposed_V15_DualMoE_Sparse` matches `Dual_SetDense24` accuracy (`12.6064%` vs. `12.6044%`) while cutting **combined neural MACs by `-70.2%` (`5,275 → 1,571`)** and **`-64.1%` vs. self-distilled `Dual_SetDense24_SelfEE`**, and cutting helper physical LP solves by **`-29.0%`** vs. legacy 5-step backoff (`1,745.9 → 1,240.4`).
- **Pure-Local Causal Bandit FL Necessity**: Beats `Local-Private MoE` across all data fractions (`+15.5%` rescues at `100%`, `+26.7%` at `50%`, **`+58.8%`** at `25%`, **`+83.5%`** at `10%`; `32/32` layouts won for `<=50%`, `p_holm = 0.00010`) using only `1.03 MB` total 8-bit FL communication per seed.
- **Expert & Bellman Irreplaceability**: Ablating any of the 3 sender epistemic experts degrades rescues by `412–627` (`32/32` layouts, `p_holm = 0.00016`); Bellman DP beats `Greedy0`, `Fixed1P`, `Fixed2P`, and pooled `CreditOnly DP` (`p_holm <= 0.00048`).
- **Dynamic Two-Shock Adaptation (`990000..990015`, 16 Blind Layouts)**: Achieves the lowest post-shock outage (`13.9756%`) after helper `guard_tight` flips, beating stationary baselines by `-0.1065` to `-0.1510 pp` (`p_holm <= 0.0079`).

See [FINAL_AUDIT_REPORT_V15.md](FINAL_AUDIT_REPORT_V15.md) and `results/figures/` for full tables, honest limitations, and publication PDF/PNG figures.
