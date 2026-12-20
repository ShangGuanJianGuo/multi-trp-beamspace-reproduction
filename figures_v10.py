"""Generate 3 Publication-Grade IEEE WCL Figures (PNG 300 DPI + PDF Vector) for V10-WCL Strictly from Locked JSON/NPZ."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIG_DIR = RESULTS / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.4,
    "axes.titlesize": 9.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.6,
    "xtick.labelsize": 7.9,
    "ytick.labelsize": 7.9,
    "legend.fontsize": 7.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
})

C_PFED = "#0B5FA5"
C_GLOB = "#D95F02"
C_RULE = "#2B2D42"
C_RADP = "#1B9E77"
C_DENSE = "#7570B3"
C_SMALL = "#E6AB02"
C_LOCAL = "#C0392B"
C_GRAY = "#7F8C8D"


def make_fig1(conf: dict):
    """Fig 1: Budget-Outage Pareto (Async 2b Receipts Billed) + Execution Efficiency (ok%) & Unified Protection."""
    c16 = conf["confirmation_16layouts"]
    loc_out = conf["local_opt_steady_outage_pct"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.95), gridspec_kw={"width_ratios": [1.22, 1.0]})

    pfed_pts = sorted([
        (0.0, loc_out),
        (c16["pFed_7b"]["steady_total_ctrl_bits_incl_receipt"], c16["pFed_7b"]["steady_outage_pct"]),
        (c16["pFed_10b"]["steady_total_ctrl_bits_incl_receipt"], c16["pFed_10b"]["steady_outage_pct"]),
        (c16["pFed_OP1"]["steady_total_ctrl_bits_incl_receipt"], c16["pFed_OP1"]["steady_outage_pct"]),
        (c16["pFed_OP2"]["steady_total_ctrl_bits_incl_receipt"], c16["pFed_OP2"]["steady_outage_pct"]),
    ])
    glob_pts = sorted([
        (0.0, loc_out),
        (c16["Global_7b"]["steady_total_ctrl_bits_incl_receipt"], c16["Global_7b"]["steady_outage_pct"]),
        (c16["Global_10b"]["steady_total_ctrl_bits_incl_receipt"], c16["Global_10b"]["steady_outage_pct"]),
        (c16["Global_FedAvg_OP1"]["steady_total_ctrl_bits_incl_receipt"], c16["Global_FedAvg_OP1"]["steady_outage_pct"]),
        (c16["Global_FedAvg_OP2"]["steady_total_ctrl_bits_incl_receipt"], c16["Global_FedAvg_OP2"]["steady_outage_pct"]),
    ])
    rule_pts = sorted([
        (0.0, loc_out),
        (c16["Rule_8b"]["steady_total_ctrl_bits_incl_receipt"], c16["Rule_8b"]["steady_outage_pct"]),
        (c16["Rule_14b"]["steady_total_ctrl_bits_incl_receipt"], c16["Rule_14b"]["steady_outage_pct"]),
        (c16["Rule_CB_Full"]["steady_total_ctrl_bits_incl_receipt"], c16["Rule_CB_Full"]["steady_outage_pct"]),
    ])

    ax1.plot([p[0] for p in pfed_pts], [p[1] for p in pfed_pts], "-o", color=C_PFED, lw=2.2, ms=6.0, label="pFed-PhysMoE (4-seed, async 2b rcpt)", zorder=6)
    ax1.plot([p[0] for p in glob_pts], [p[1] for p in glob_pts], "--s", color=C_GLOB, lw=1.8, ms=5.2, label="Global FedAvg MoE", zorder=4)
    ax1.plot([p[0] for p in rule_pts], [p[1] for p in rule_pts], ":^", color=C_RULE, lw=1.7, ms=5.3, label="Rule (capped / CB-full)", zorder=3)

    markers = [
        ("Rule_CB_14b_Adapt", "Rule-CB + Async Adapter", "*", C_RADP, 95),
        ("Pers_DenseSetMLP_OP1", "Pers. DenseSetMLP (fixed)", "D", C_DENSE, 48),
        ("CuiSIIR", "CuiSIIR", "v", C_GRAY, 46),
        ("Single_CB", "Single-CB", "P", "#16A085", 46),
    ]
    for k, lbl, mk, col, sz in markers:
        ax1.scatter([c16[k]["steady_total_ctrl_bits_incl_receipt"]], [c16[k]["steady_outage_pct"]],
                    marker=mk, s=sz, color=col, edgecolor="black", linewidth=0.45, zorder=7, label=lbl)

    ax1.axhline(loc_out, color=C_LOCAL, ls="-.", lw=1.1, alpha=0.75, label=f"Local_Opt 0-bit ({loc_out:.2f}%)")
    ax1.set_xlabel("Total Inter-TRP Control Bits / TRP / slot (incl. 2b async receipts)")
    ax1.set_ylabel("Steady-State Weak-UE Outage (%)")
    ax1.set_title("(a) Budget–Outage Pareto (16 Fresh Layouts 700000–700015)")
    ax1.set_xlim(-0.8, 25.0)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=6.9)

    # Panel (b): Execution Efficiency (ok %) & Unified Steady-State Protection Guards
    comp_keys = ["Rule_CB_Full", "Rule_14b", "Global_FedAvg_OP1", "Rule_CB_14b_Adapt", "Pers_DenseSetMLP_OP1", "pFed_OP1"]
    comp_lbls = ["Rule-CB\n(Full)", "Rule\n(14b)", "Global\nFedAvg", "Rule-CB\n+Adapt", "Pers.\nDense", "pFed-MoE\n(OP-1)"]
    ok_vals = [c16[k]["steady_pkt_ok_pct"] for k in comp_keys]
    new_out_vals = [c16[k]["steady_new_ord_out_pct"] for k in comp_keys]
    max_byst = max(c16[k]["steady_strict_bystander_p90_pct"] for k in comp_keys)

    x_p = np.arange(len(comp_keys))
    cols = [C_RULE, C_GRAY, C_GLOB, C_RADP, C_DENSE, C_PFED]
    bars = ax2.bar(x_p, ok_vals, width=0.56, color=cols, alpha=0.88, edgecolor="black", linewidth=0.5)
    for b, v in zip(bars, ok_vals):
        ax2.text(b.get_x() + b.get_width() / 2.0, v + 1.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax2.set_ylabel("Steady-State Packet Execution Rate (ok %)")
    ax2.set_ylim(0, 98)
    ax2.set_xticks(x_p)
    ax2.set_xticklabels(comp_lbls, fontsize=7.3)
    ax2.set_title("(b) Execution Efficiency & Unified Protection")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(x_p, new_out_vals, "o-", color=C_LOCAL, lw=1.6, ms=5.0, label="Steady New Ord. Out (%)")
    ax2_r.axhline(0.05, color=C_LOCAL, ls="--", lw=1.1, alpha=0.8, label="0.05% Hard Redline")
    ax2_r.set_ylabel("Steady New Ordinary Outage (%)", color=C_LOCAL)
    ax2_r.tick_params(axis="y", colors=C_LOCAL)
    ax2_r.set_ylim(0.0, 0.078)
    ax2_r.grid(False)
    ax2_r.legend(loc="upper left", frameon=True, framealpha=0.90, fontsize=6.8)

    ax2.text(0.5, 0.03, f"Unified slots 40–160: Joint>=95%, Strict Ext. Bystander P90<={max_byst:.2f}% (<<1.0%)",
             transform=ax2.transAxes, ha="center", va="bottom", fontsize=6.6,
             bbox=dict(boxstyle="round,pad=0.24", facecolor="#F4F6F7", edgecolor="#BDC3C7", alpha=0.93))

    fig.tight_layout(pad=1.0)
    fig.savefig(FIG_DIR / "fig1_budget_pareto_efficiency.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig1_budget_pareto_efficiency.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig2(conf: dict, p1: dict):
    """Fig 2: Fair Compute-Accuracy Pareto (FIXED Dense + FLOP-matched DenseSmall + Full Sender CPU) & Non-Stationary/Single-Factor."""
    c16 = conf["confirmation_16layouts"]
    lat = p1["sender_cpu_latency"]
    ns = p1["nonstationary_switch_slot100"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.95), gridspec_kw={"width_ratios": [1.14, 1.05]})

    # Panel (a): Fair Outage Reduction vs Active MACs (4-seed mean on 16 fresh confirmation layouts!)
    items = [
        ("pFed_OP1", "SparsePhysMoE", "pFed-PhysMoE\n(Ours, 4-seed)", C_PFED, "*", 205, (10, 4)),
        ("Pers_DenseSmall_OP1", "DenseSmall", "Pers. DenseSmall\n(FLOP-matched)", C_SMALL, "D", 68, (-30, -34)),
        ("Pers_SingleUnfold_OP1", "SingleUnfold", "Pers. SingleUnfold\n(param-matched)", C_GLOB, "^", 76, (10, -6)),
        ("Pers_DenseSetMLP_OP1", "DenseSetMLP", "Pers. DenseSetMLP\n(fixed, param-matched)", C_DENSE, "s", 74, (-95, -24)),
    ]
    for c_k, m_k, lbl, col, mk, sz, ofs in items:
        macs = lat["macs"][m_k]["avg_active_macs"] / 1000.0
        gain = c16[c_k]["steady_rel_drop_pct"]
        sd = c16[c_k]["seed_outage_std"] / c16[c_k]["steady_local_opt_pct"] * 100.0
        ax1.errorbar([macs], [gain], yerr=[sd], fmt="none", ecolor="#333", elinewidth=1.0, capsize=3, zorder=4)
        ax1.scatter([macs], [gain], s=sz, marker=mk, color=col, edgecolor="black", linewidth=0.55, zorder=5)
        ax1.annotate(lbl, (macs, gain), xytext=ofs, textcoords="offset points", fontsize=7.1,
                     fontweight="bold" if c_k == "pFed_OP1" else "normal",
                     color=col if c_k == "pFed_OP1" else "#222")

    # Horizontal reference line for Rule_CB_14b_Adapt & Global_FedAvg
    ra_g = c16["Rule_CB_14b_Adapt"]["steady_rel_drop_pct"]
    gl_g = c16["Global_FedAvg_OP1"]["steady_rel_drop_pct"]
    ax1.axhline(ra_g, color=C_RADP, ls="--", lw=1.2, alpha=0.85, label=f"Rule-CB + Async Adapter ({ra_g:.2f}%)")
    ax1.axhline(gl_g, color=C_GRAY, ls=":", lw=1.2, alpha=0.85, label=f"Global FedAvg MoE ({gl_g:.2f}%)")

    # Callout box with BOTH Active MACs and FULL Sender Pipeline P50 CPU Latency!
    moe_m = lat["macs"]["SparsePhysMoE"]["avg_active_macs"] / 1000.0
    den_m = lat["macs"]["DenseSetMLP"]["avg_active_macs"] / 1000.0
    t_moe = lat["cpu_1t_sender_pipeline"]["SparsePhysMoE"]["full_sender_p50_us"]
    t_den = lat["cpu_1t_sender_pipeline"]["DenseSetMLP"]["full_sender_p50_us"]
    t_nn_m = lat["cpu_1t_sender_pipeline"]["SparsePhysMoE"]["nn_only_p50_us"]
    t_nn_d = lat["cpu_1t_sender_pipeline"]["DenseSetMLP"]["nn_only_p50_us"]
    ax1.text(
        0.52, 0.14,
        f"vs Param-Matched DenseSetMLP:\n"
        f"Active MACs: -{100.0*(1.0 - moe_m/den_m):.1f}% ({moe_m:.1f}k vs {den_m:.1f}k)\n"
        f"NN-only P50: {t_nn_m:.1f} vs {t_nn_d:.1f} us ({t_nn_d/t_nn_m:.2f}x)\n"
        f"Full Sender P50: {t_moe:.1f} vs {t_den:.1f} us ({t_den/t_moe:.2f}x)",
        transform=ax1.transAxes, ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=C_PFED,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#EBF5FB", edgecolor=C_PFED, alpha=0.94),
    )

    ax1.set_xlabel("Average Active Multiply-Accumulates (kMACs / TRP / slot)")
    ax1.set_ylabel("Steady-State Outage Reduction vs Local_Opt (%)")
    ax1.set_title("(a) Fair Compute–Accuracy Pareto (Fixed Baselines, OP-1)")
    ax1.set_xlim(0.2, 29.2)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.9)

    # Panel (b): Non-Stationary Congestion Switch at Slot 100 (8 Unseen Layouts, 200 Slots!)
    ns_wins = ["40_100", "100_125", "125_160", "160_200"]
    ns_x = [70, 112.5, 142.5, 180]
    ns_lbls = ["Pre-Switch\n[40–100)", "Transient\n[100–125)", "Recovery\n[125–160)", "Post-Switch\n[160–200)"]
    ns_specs = [
        ("pFed_Forgetting_g0.92", "pFed-PhysMoE (gamma=0.92)", C_PFED, "-o", 2.2),
        ("pFed_Stationary_g1.00", "pFed-PhysMoE (stationary g=1.0)", C_DENSE, "-.d", 1.7),
        ("Rule_14b_Adapt_g0.92", "Rule-14b + Adapt (gamma=0.92)", C_RADP, "--^", 1.7),
        ("Global_FedAvg", "Global FedAvg (no adapt)", C_GLOB, ":s", 1.8),
    ]
    for k, lbl, col, sty, lw in ns_specs:
        vals = [ns[k]["cold_start_rel_drop"][w] for w in ns_wins]
        ax2.plot(ns_x, vals, sty, color=col, lw=lw, ms=5.4, label=lbl)
    ax2.axvline(100.0, color=C_LOCAL, ls="--", lw=1.2, alpha=0.85)
    ax2.set_ylim(6.75, 9.25)
    ax2.text(98.0, 6.84, "Congested links\nrotate @ slot 100",
             color=C_LOCAL, fontsize=6.9, fontweight="bold", va="bottom", ha="right")

    ax2.set_xticks(ns_x)
    ax2.set_xticklabels(ns_lbls, fontsize=7.3)
    ax2.set_xlabel("Deployment Slot Window (Non-Stationary Topology, 0.5 ms/slot)")
    ax2.set_ylabel("Relative Outage Reduction vs Local_Opt (%)")
    ax2.set_title("(b) Dynamic Tracking Under Non-Stationary Congestion Switch")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=6.8)

    fig.tight_layout(pad=1.0)
    fig.savefig(FIG_DIR / "fig2_moe_compute_nonstationary.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig2_moe_compute_nonstationary.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig3(conf: dict, p1: dict):
    """Fig 3: Complete 4-Seed x 16-Layout Paired Factor Decomposition + Async Cold-Start Trajectory."""
    c16 = conf["confirmation_16layouts"]
    hyps = conf["paired_tests_outage"]
    h_stat = conf["homogeneous_paired_test"]
    sf = p1["single_factor_ablations"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.7, 4.15), gridspec_kw={"width_ratios": [1.18, 1.02]})

    bar_hyps = [
        ("H4_pFed_vs_LocalOnlyNoAdapt", "vs Local-Only\n(0 FL, no Adapt)"),
        ("H5_pFed_vs_LocalOnlyAdapt", "vs Local-Only\n(0 FL, +Adapt)"),
        ("H7_pFed_vs_NoReceipt", "vs pFed\nNo-Receipt"),
        ("H2_pFed_vs_Rule14b", "vs Rule-14b\n(no Adapt)"),
        ("H6_pFed_vs_FedPer", "vs FedPer\n(4-mode bias)"),
        ("H3_pFed_vs_GlobalFedAvg", "vs Global\nFedAvg MoE"),
        ("H10_pFed_vs_PersDenseSmall", "vs Pers. DenseSmall\n(FLOP-matched)"),
        ("H9_pFed_vs_PersDenseFIXED", "vs Pers. DenseMLP\n(fixed, param-match)"),
        ("H8_pFed_vs_Rule14bAdapt", "vs Rule-CB-14b\n+Async Adapt"),
    ]
    y_pos = np.arange(len(bar_hyps))
    means = [hyps[h]["mean_gain"] for h, _ in bar_hyps]
    lo_err = [hyps[h]["mean_gain"] - hyps[h]["ci95_lo"] for h, _ in bar_hyps]
    hi_err = [hyps[h]["ci95_hi"] - hyps[h]["mean_gain"] for h, _ in bar_hyps]
    p_holms = [hyps[h]["p_holm"] for h, _ in bar_hyps]
    wins = [hyps[h]["wins_a_better_than_b"] for h, _ in bar_hyps]

    cols = [C_PFED if (ph < 0.05 and m > 0) else "#7FB3D5" for m, ph in zip(means, p_holms)]
    ax1.barh(y_pos, means, xerr=[lo_err, hi_err], height=0.60, color=cols, alpha=0.88,
             edgecolor="black", linewidth=0.45, capsize=2.6, error_kw={"lw": 1.0, "ecolor": "#1B2631"})
    ax1.axvline(0.0, color="#222", lw=1.0)
    for y_i, m, hi, ph, w in zip(y_pos, means, hi_err, p_holms, wins):
        star = "***" if ph < 0.001 else ("**" if ph < 0.01 else ("*" if ph < 0.05 else "ns"))
        xpos = max(m + hi, 0.0) + 0.014
        ax1.text(xpos, y_i, f"{m:+.2f}pp ({w}/16, {star})", va="center", ha="left", fontsize=6.7, fontweight="bold")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([lbl for _, lbl in bar_hyps], fontsize=7.2)
    ax1.invert_yaxis()
    ax1.set_xlabel("Paired Outage Gain of pFed-PhysMoE OP-1 (pp, 95% CI, 4-Seed Mean)")
    ax1.set_title("(a) 2x2 FL x Adapter & Fair Architecture Attribution")
    xmin = min(-0.08, min(m - l for m, l in zip(means, lo_err)) - 0.03)
    xmax = max(m + h for m, h in zip(means, hi_err)) + 0.25
    ax1.set_xlim(xmin, xmax)

    # Single-factor + Homo control summary box
    fa = sf["FactorA_CongestionOnly"]["paired_outage"]["mean_gain"]
    fb = sf["FactorB_URLLCGuardOnly"]["paired_outage"]["mean_gain"]
    hg = h_stat["mean_gain"]; hp = h_stat["p_exact_2sided"]
    ax1.text(
        0.98, 0.03,
        f"Single-Factor (pFed vs Global):\n"
        f"  Congestion-only: {fa:+.2f}pp | URLLC-only: {fb:+.2f}pp\n"
        f"  Homo Control (8 lay): {hg:+.3f}pp (p={hp:.2f})",
        transform=ax1.transAxes, ha="right", va="bottom", fontsize=6.3,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#FEF9E7", edgecolor=C_SMALL, alpha=0.95),
    )

    # Panel (b): New-TRP Cold-Start Under True Asynchronous Feedback Queues!
    win_keys = ["0_20", "20_40", "40_80", "80_120", "120_160"]
    win_x = [10, 30, 60, 100, 140]
    win_lbls = ["0–20\n(10ms)", "20–40\n(20ms)", "40–80\n(40ms)", "80–120\n(60ms)", "120–160\n(80ms)"]
    traj_specs = [
        ("pFed_OP1", "pFed-PhysMoE (FL+Adapt)", C_PFED, "-o", 2.2),
        ("Rule_CB_14b_Adapt", "Rule-CB + Async Adapt", C_RADP, "--^", 1.7),
        ("Pers_DenseSetMLP_OP1", "Pers. DenseSetMLP (fixed)", C_DENSE, "-.d", 1.6),
        ("Global_FedAvg_OP1", "Global FedAvg (FL only)", C_GLOB, "--s", 1.7),
        ("Local_Only_Adapt", "Local-Only + Adapt (0 FL)", C_SMALL, ":v", 1.7),
        ("Local_Only_NoAdapt", "Local-Only No-Adapt (0 FL)", C_LOCAL, "-x", 1.7),
    ]
    for k, lbl, col, sty, lw in traj_specs:
        vals = [c16[k]["cold_start_rel_drop"][w] for w in win_keys]
        ax2.plot(win_x, vals, sty, color=col, lw=lw, ms=5.0, label=lbl)

    ax2.set_xticks(win_x)
    ax2.set_xticklabels(win_lbls, fontsize=7.4)
    ax2.set_xlabel("Unseen Deployment Slot Window (Async Feedback >= t+2/t+3)")
    ax2.set_ylabel("Relative Outage Reduction vs Local_Opt (%)")
    ax2.set_title("(b) New-TRP Cold-Start Trajectory (16 Fresh Layouts)")
    ax2.legend(loc="center right", bbox_to_anchor=(0.99, 0.37), frameon=True, framealpha=0.93, fontsize=6.6)

    fig.tight_layout(pad=1.0)
    fig.savefig(FIG_DIR / "fig3_multiseed_factorial_coldstart.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig3_multiseed_factorial_coldstart.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    with open(RESULTS / "confirmation_results_v10.json", "r", encoding="utf-8") as f:
        conf = json.load(f)
    with open(RESULTS / "p1_ablations_v10.json", "r", encoding="utf-8") as f:
        p1 = json.load(f)
    make_fig1(conf)
    make_fig2(conf, p1)
    make_fig3(conf, p1)
    print(f"Generated 3 V10 IEEE WCL PNG+PDF figure pairs in {FIG_DIR}")


if __name__ == "__main__":
    main()
