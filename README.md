# V16-WCL (V16.1 Sealed): Multi-Dimensional Physics-Routed Dual-Ended Sparse MoE for Distributed Multi-TRP Interference Coordination

Self-contained, reproducible IEEE WCL artifact implementing **Multi-Dimensional Physics-Routed Dual-Ended Sparse MoE** (`Single-Rescue / Joint-Multi-Source / Robust-Uncertainty` sender specialists + 3-regime helper physical protection MoE), **equal-reservation `16+9 = 25 bit` capability feedback**, **same-slot marginal-gain & pairwise action ranking supervision** (strictly causal online inference, with matched pure-local bandit ablation), **cross-slot Bellman budget pricing**, and **8-bit quantized FL (`937.1 KB/seed`)**.

## Quick Read-Only Integrity, Seed-Disjointness, Unit & `< 1e-10` Stats Verification

```powershell
python verify_v16.py --check
```

## Full From-Scratch Reproduction

```powershell
python unit_tests_v16.py
python step0_collect_and_screen_v16.py
python step1_train_freeze_v16.py
python step2_confirm_blind_v16.py
python plot_v16.py
python verify_v16.py --check
```

## Verified Highlights on Locked Blind Pools (`985000..985031`, 32 Static Layouts, `240,240` Active UE-Slots + `995000..995015`, 16 Dynamic Layouts, 4 Seeds)

- **Regime I Matched Realized Wire Bits (Zero Extrapolation, `n = 30–32/32` Full Coverage + Synchronized MACs)**:
  - Statistically beats equal-compute **`Dense8_Pruned` on 4/4 targets (`5.5 / 7.0 / 8.5 / 10.0 bit`: `-0.0315 / -0.0314 / -0.0281 / -0.0163 pp`, `p_holm = 0.00048 / 0.00056 / 0.00056 / 0.04932`, `32/32` layouts)** at identical active neural MACs (`1,207–1,360 MACs/TRP-slot`), while matching `Dense24_Pruned` at **`-66.6%` fewer active MACs**.
  - Statistically beats **`Rule_MultiUE_16+9b` on 4/4 targets (`-0.0919 / -0.0860 / -0.0862 / -0.0817 pp`, `p_holm <= 0.00024`, `n = 30–32/32`)**, **`Rule_V12_24+1b` (`-0.159` to `-0.172 pp`, `p_holm = 0.00018`, `125/126` wins)**, physics-independent **`Route_Random` (`-0.025` to `-0.029 pp`, `p_holm <= 0.0055`, `32/32`)**, equal-wire **`Misrouted_PhyMoE` (`-0.285` to `-0.356 pp`, `100%` win rate)**, and **`V15_Original_Bandit` (`-0.060` to `-0.070 pp`, `p_holm = 0.00018`)**.
- **Regime II Multi-Budget Frontier (`B8`–`B26`) & Unified Per-TRP-Slot MAC Pareto**:
  - Beats `Rule_V12` on **6/6 cells (`p_holm = 0.00012`, `32/32` wins on 5/6 cells)** and beats upgraded `Rule_MultiUE_16+9b` on **6/6 cells (`p_holm = 0.00012`, `-0.058` to `-0.109 pp`)**.
  - At `B14, C=104`, achieves **`13.3738%`** outage (`2,425` net rescues, `9.83b` wire) at **`1,086.9` unified total neural MACs/TRP-slot** (`728` Sender + `78` Helper Exec + `282` Helper 4-UE Forecast, `0.0`-MAC hook verified) — **`-66.5%` (`2.98×`)** fewer unified MACs than `Dense24_Pruned` (`3,241.7`) and **`-69.3%` (`3.26×`)** fewer than `Dense24_Full` (`3,538.7`).
- **Clean Unconfounded Ablations (`B14, C=104`, Online-Exact Features, Zero Expert Collapse)**:
  - Physics routing beats physics-independent `Route_Random` (**`-0.0221 pp, p_holm = 0.0209`**); Bellman pricing beats Greedy (**`-0.1187 pp`**) and tuned FixedPrice 1P/2P (**`-0.0443 / -0.0449 pp`**); receipt feedback beats `24+0b` by **`-0.1536 pp` (`+18.0%` net rescues, `p_holm = 0.00032`)** on `PhyMoE` and **`-0.1527 pp` (`p_holm = 0.00004`)** on zero-routing `Dense8`.
- **8-Bit FL (`937.1 KB/seed`) & Two-Shock Dynamic Confirmation**:
  - Under `10%` sender training data, 8-bit FL beats `Local-Private PhyMoE` by **`-0.1859 pp` (`+25.5%` net rescues, `32/32` wins, `p_holm = 0.00010`)**.
  - #1 lowest outage on both dynamic shocks: Shock 1 (`13.0899%`, **`-0.1038 pp, p_holm = 0.00073`** vs. stationary) and Shock 2 (`14.1776%`, **`-0.1129 pp, p_holm = 0.0248`** vs. `Rule_MultiUE_16+9b`, `66.0%` vs. `59.6%` acceptance over `Old24+1b_PerSlot`).

See [FINAL_AUDIT_REPORT_V16.md](FINAL_AUDIT_REPORT_V16.md) for complete tables, unconfounded ablations, honest boundaries, and `results/figures/` for publication PDF/PNG figures.
