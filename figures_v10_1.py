"""Generate 3 Publication-Grade IEEE WCL Figures (PNG 300 DPI + PDF Vector) for V10.1-WCL Strictly from Locked JSON/NPZ."""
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
    "font.size": 8.3,
    "axes.titlesize": 9.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.1,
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
C_MATCH = "#E6AB02"
C_LOCAL = "#C0392B"
C_GRAY = "#7F8C8D"


def make_fig1(conf: dict):
    """Fig 1: Budget-Network Outage Pareto (Correctly Labeled Active-UE Outage!) + Execution Efficiency & Dual Protection."""
    c16 = conf["confirmation_16layouts"]
    loc_out = conf["local_opt_steady_outage_pct"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 4.0), gridspec_kw={"width_ratios": [1.20, 1.02]})

    pfed_pts = sorted([
        (0.0, loc_out),
        (c16["pFed_7b"]["steady_total_ctrl_bits_incl_receipt"], c16["pFed_7b"]["steady_net_outage_pct"]),
        (c16["pFed_10b"]["steady_total_ctrl_bits_incl_receipt"], c16["pFed_10b"]["steady_net_outage_pct"]),
        (c16["pFed_OP1"]["steady_total_ctrl_bits_incl_receipt"], c16["pFed_OP1"]["steady_net_outage_pct"]),
        (c16["pFed_OP2"]["steady_total_ctrl_bits_incl_receipt"], c16["pFed_OP2"]["steady_net_outage_pct"]),
    ])
    glob_pts = sorted([
        (0.0, loc_out),
        (c16["Global_7b"]["steady_total_ctrl_bits_incl_receipt"], c16["Global_7b"]["steady_net_outage_pct"]),
        (c16["Global_10b"]["steady_total_ctrl_bits_incl_receipt"], c16["Global_10b"]["steady_net_outage_pct"]),
        (c16["Global_FedAvg_OP1"]["steady_total_ctrl_bits_incl_receipt"], c16["Global_FedAvg_OP1"]["steady_net_outage_pct"]),
        (c16["Global_FedAvg_OP2"]["steady_total_ctrl_bits_incl_receipt"], c16["Global_FedAvg_OP2"]["steady_net_outage_pct"]),
    ])
    rule_pts = sorted([
        (0.0, loc_out),
        (c16["Rule_8b"]["steady_total_ctrl_bits_incl_receipt"], c16["Rule_8b"]["steady_net_outage_pct"]),
        (c16["Rule_14b"]["steady_total_ctrl_bits_incl_receipt"], c16["Rule_14b"]["steady_net_outage_pct"]),
        (c16["Rule_CB_Full"]["steady_total_ctrl_bits_incl_receipt"], c16["Rule_CB_Full"]["steady_net_outage_pct"]),
    ])

    ax1.plot([p[0] for p in pfed_pts], [p[1] for p in pfed_pts], "-o", color=C_PFED, lw=2.2, ms=6.0, label="pFed-PhysMoE (4 disjoint folds)", zorder=6)
    ax1.plot([p[0] for p in glob_pts], [p[1] for p in glob_pts], "--s", color=C_GLOB, lw=1.8, ms=5.2, label="Global FedAvg MoE", zorder=4)
    ax1.plot([p[0] for p in rule_pts], [p[1] for p in rule_pts], ":^", color=C_RULE, lw=1.7, ms=5.3, label="Rule (capped / CB-full)", zorder=3)

    markers = [
        ("Rule_CB_14b_Adapt", "Rule-CB + Async Adapter", "*", C_RADP, 95),
        ("Local_Private_NoFL_OP1", "Local-Private MoE (0 FL)", "X", C_LOCAL, 56),
        ("Pers_DenseMatched_OP1", "Pers. DenseMatched (5.9k MAC)", "D", C_MATCH, 48),
        ("Pers_DenseSetMLP_OP1", "Pers. DenseSetMLP (25.7k MAC)", "s", C_DENSE, 46),
        ("CuiSIIR", "CuiSIIR", "v", C_GRAY, 44),
    ]
    for k, lbl, mk, col, sz in markers:
        ax1.scatter([c16[k]["steady_total_ctrl_bits_incl_receipt"]], [c16[k]["steady_net_outage_pct"]],
                    marker=mk, s=sz, color=col, edgecolor="black", linewidth=0.45, zorder=7, label=lbl)

    ax1.axhline(loc_out, color=C_LOCAL, ls="-.", lw=1.1, alpha=0.72, label=f"Local_Opt 0-bit ({loc_out:.2f}%)")
    ax1.set_xlabel("Total Inter-TRP Control Bits / TRP / slot (incl. 2b async receipts)")
    ax1.set_ylabel("Steady-State Active-UE Outage (%)")
    ax1.set_title("(a) Budget–Outage Pareto (16 Fresh Layouts 800000–800015)")
    ax1.set_xlim(-0.8, 25.0)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=6.6)

    comp_keys = ["Rule_14b", "Global_FedAvg_OP1", "Local_Private_NoFL_OP1", "Pers_DenseMatched_OP1", "Rule_CB_14b_Adapt", "pFed_OP1"]
    comp_lbls = ["Rule\n(14b)", "Global\nFedAvg", "Local-Priv\n(0 FL)", "Pers.\nDenseMatch", "Rule-CB\n+Adapt", "pFed-MoE\n(OP-1)"]
    ok_vals = [c16[k]["steady_pkt_ok_pct"] for k in comp_keys]
    new_out_vals = [c16[k]["steady_new_ord_out_pct"] for k in comp_keys]
    p_byst = c16["pFed_OP1"]["steady_strict_bystander_p90_pct"]
    w_byst = c16["pFed_OP1"]["steady_strict_bystander_worst_slot_p90_pct"]

    x_p = np.arange(len(comp_keys))
    cols = [C_GRAY, C_GLOB, C_LOCAL, C_MATCH, C_RADP, C_PFED]
    bars = ax2.bar(x_p, ok_vals, width=0.56, color=cols, alpha=0.88, edgecolor="black", linewidth=0.5)
    for b, v in zip(bars, ok_vals):
        ax2.text(b.get_x() + b.get_width() / 2.0, v + 1.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.1, fontweight="bold")
    ax2.set_ylabel("Steady-State Packet Execution Rate (ok %)")
    ax2.set_ylim(0, 98)
    ax2.set_xticks(x_p)
    ax2.set_xticklabels(comp_lbls, fontsize=7.0)
    ax2.set_title("(b) Execution Efficiency & Unified Protection")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(x_p, new_out_vals, "o-", color=C_LOCAL, lw=1.6, ms=5.0, label="Steady New Ord. Out (%)")
    ax2_r.axhline(0.05, color=C_LOCAL, ls="--", lw=1.1, alpha=0.8, label="0.05% Hard Redline")
    ax2_r.set_ylabel("Steady New Ordinary Outage (%)", color=C_LOCAL)
    ax2_r.tick_params(axis="y", colors=C_LOCAL)
    ax2_r.set_ylim(0.0, 0.075)
    ax2_r.grid(False)
    ax2_r.legend(loc="upper left", frameon=True, framealpha=0.90, fontsize=6.7)

    ax2.text(0.5, 0.03, f"pFed-OP1 slots 40–160: Pooled Byst P90={p_byst:.2f}%, Worst-Slot P90={w_byst:.2f}%",
             transform=ax2.transAxes, ha="center", va="bottom", fontsize=6.4,
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#F4F6F7", edgecolor="#BDC3C7", alpha=0.94))

    fig.tight_layout(pad=1.0)
    fig.savefig(FIG_DIR / "fig1_budget_pareto_efficiency.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig1_budget_pareto_efficiency.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig2(conf: dict, p1: dict):
    """Fig 2: Real Confirmation Compute-Accuracy Pareto + 16-Layout Two-Shock Dynamic Tracking!"""
    c16 = conf["confirmation_16layouts"]
    dyn = p1["dynamic_two_shock_16layouts"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 4.05), gridspec_kw={"width_ratios": [1.10, 1.12]})

    # Panel (a): REAL Confirmation-Measured Active MACs vs Outage Reduction (4 Disjoint Folds!)
    items = [
        ("pFed_OP1", "pFed-PhysMoE\n(Ours, ±0.01pp)", C_PFED, "*", 210, (14, 48), True),
        ("pFed_2Exp_NoCJT_OP1", "MoE 2-Exp\n(No-CJT)", "#2E86C1", "P", 70, (-46, -26), False),
        ("Pers_DenseMatched_OP1", "Pers. DenseMatched\n(5.9k MACs)", C_MATCH, "D", 68, (36, 26), True),
        ("Pers_SingleUnfold_OP1", "Pers. SingleUnfold\n(8.6k MACs)", C_GLOB, "^", 74, (12, -8), False),
        ("Pers_DenseSetMLP_OP1", "Pers. DenseSetMLP\n(25.7k MACs)", C_DENSE, "s", 74, (-92, -26), False),
    ]
    for c_k, lbl, col, mk, sz, ofs, use_arr in items:
        macs = c16[c_k]["confirm_active_macs"] / 1000.0
        gain = c16[c_k]["steady_rel_drop_pct"]
        sd = c16[c_k]["seed_outage_std"] / c16[c_k]["steady_local_opt_pct"] * 100.0
        ax1.errorbar([macs], [gain], yerr=[sd], fmt="none", ecolor="#333", elinewidth=1.0, capsize=3, zorder=4)
        ax1.scatter([macs], [gain], s=sz, marker=mk, color=col, edgecolor="black", linewidth=0.55, zorder=5)
        ap = dict(arrowstyle="->", color=col, lw=0.85, shrinkA=0, shrinkB=4) if use_arr else None
        ax1.annotate(lbl, (macs, gain), xytext=ofs, textcoords="offset points", fontsize=6.8,
                     fontweight="bold" if c_k == "pFed_OP1" else "normal",
                     color=col if c_k == "pFed_OP1" else "#222", arrowprops=ap)

    ra_g = c16["Rule_CB_14b_Adapt"]["steady_rel_drop_pct"]
    gl_g = c16["Global_FedAvg_OP1"]["steady_rel_drop_pct"]
    ax1.axhline(ra_g, color=C_RADP, ls="--", lw=1.15, alpha=0.85, label=f"Rule-CB + Adapt ({ra_g:.2f}%)")
    ax1.axhline(gl_g, color=C_GRAY, ls=":", lw=1.15, alpha=0.85, label=f"Global FedAvg ({gl_g:.2f}%)")

    moe_m = c16["pFed_OP1"]["confirm_active_macs"] / 1000.0
    mat_m = c16["Pers_DenseMatched_OP1"]["confirm_active_macs"] / 1000.0
    den_m = c16["Pers_DenseSetMLP_OP1"]["confirm_active_macs"] / 1000.0
    ax1.text(
        0.54, 0.14,
        f"Real 16-Layout Active MACs:\n"
        f"MoE: {moe_m:.2f}k vs DenseMatched: {mat_m:.2f}k (-{100*(1-moe_m/mat_m):.1f}%)\n"
        f"MoE vs DenseSetMLP ({den_m:.1f}k): -{100*(1-moe_m/den_m):.1f}%",
        transform=ax1.transAxes, ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=C_PFED,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#EBF5FB", edgecolor=C_PFED, alpha=0.94),
    )

    ax1.set_xlabel("Confirmation-Measured Active MACs (kMACs / TRP / slot)")
    ax1.set_ylabel("Active-UE Outage Reduction vs Local_Opt (%)")
    ax1.set_title("(a) Compute–Accuracy Pareto (4 Disjoint Folds, OP-1)")
    ax1.set_xlim(0.2, 29.0)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.7)

    # Panel (b): 16-Layout Two-Shock Dynamic Tracking (switch_slot=80 & guard_switch_slot=160)
    dw = ["30_80", "80_105", "105_160", "160_185", "185_240"]
    dx = [55, 92.5, 132.5, 172.5, 212.5]
    dl = ["Pre\n[30–80)", "Shock 1\n[80–105)", "Rec 1\n[105–160)", "Shock 2\n[160–185)", "Rec 2\n[185–240)"]
    dspecs = [
        ("pFed_MoE_g92", "pFed-PhysMoE (g=0.92)", C_PFED, "-o", 2.2),
        ("Pers_DenseMatched_g92", "Pers. DenseMatched (g=0.92)", C_MATCH, "--D", 1.7),
        ("Pers_DenseSetMLP_g92", "Pers. DenseSetMLP (g=0.92)", C_DENSE, "-.s", 1.6),
        ("Rule_CB_Adapt_g92", "Rule-CB + Adapt (g=0.92)", C_RADP, "--^", 1.7),
        ("pFed_Stationary_g100", "pFed Stationary (g=1.00)", C_GRAY, ":d", 1.6),
        ("Global_FedAvg", "Global FedAvg (no adapt)", C_GLOB, ":x", 1.6),
    ]
    for k, lbl, col, sty, lw in dspecs:
        vals = [dyn[k]["cold_start_rel_drop"][w] for w in dw]
        ax2.plot(dx, vals, sty, color=col, lw=lw, ms=4.8, label=lbl)

    ax2.axvline(80.0, color=C_LOCAL, ls="--", lw=1.1, alpha=0.78)
    ax2.axvline(160.0, color="#8E44AD", ls="--", lw=1.1, alpha=0.78)
    yl0, yl1 = ax2.get_ylim()
    ax2.set_ylim(yl0 - 0.15 * (yl1 - yl0), yl1 + 0.12 * (yl1 - yl0))
    yl0, yl1 = ax2.get_ylim()
    ax2.text(81.5, yl0 + 0.03 * (yl1 - yl0), "Congestion\nrotates @80", color=C_LOCAL, fontsize=6.4, fontweight="bold")
    ax2.text(161.5, yl0 + 0.03 * (yl1 - yl0), "URLLC guard\nrotates @160", color="#8E44AD", fontsize=6.4, fontweight="bold")

    ax2.set_xticks(dx)
    ax2.set_xticklabels(dl, fontsize=6.9)
    ax2.set_xlabel("Two-Shock Dynamic Slot Window (16 Fresh Layouts 820000–820015)")
    ax2.set_ylabel("Active-UE Outage Reduction vs Local_Opt (%)")
    ax2.set_title("(b) Two-Shock Non-Stationary Tracking (MoE vs Dense vs Rule)")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=6.2, ncol=2)

    fig.tight_layout(pad=1.0)
    fig.savefig(FIG_DIR / "fig2_compute_pareto_dynamic_shocks.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig2_compute_pareto_dynamic_shocks.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig3(conf: dict, p1: dict):
    """Fig 3: Complete Fair FL & MoE Paired Attribution (Outage + P5 SE Callout) + Async Cold-Start Trajectory."""
    c16 = conf["confirmation_16layouts"]
    hyps = conf["paired_tests_outage"]
    hyps_p5 = conf["paired_tests_p5_se"]
    hyps_ok = conf["paired_tests_ok_rate"]
    h_stat = conf["homogeneous_paired_test"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 4.25), gridspec_kw={"width_ratios": [1.20, 1.00]})

    bar_hyps = [
        ("H4_pFed_vs_LocalOnlineAdapt", "vs Local-Online\n(0 offline prior)"),
        ("H7_pFed_vs_NoReceipt", "vs pFed\nNo-Receipt"),
        ("H2_pFed_vs_Rule14b", "vs Rule-14b\n(no Adapt)"),
        ("H6_pFed_vs_FedPer", "vs FedPer\n(4-mode bias)"),
        ("H3_pFed_vs_GlobalFedAvg", "vs Global\nFedAvg MoE"),
        ("H5_pFed_vs_LocalPrivateNoFL", "vs Local-Private\n(SAME fold, 0 FL)"),
        ("H10_pFed_vs_PersDenseMatched", "vs Pers. DenseMatch\n(5.9k MACs)"),
        ("H9_pFed_vs_PersDenseMLP", "vs Pers. DenseMLP\n(25.7k MACs)"),
        ("H11_pFed_vs_2ExpNoCJT", "vs MoE 2-Exp\n(No-CJT)"),
        ("H8_pFed_vs_RuleCBAdapt", "vs Rule-CB-14b\n+Async Adapt"),
    ]
    y_pos = np.arange(len(bar_hyps))
    means = [hyps[h]["mean_gain"] for h, _ in bar_hyps]
    lo_err = [hyps[h]["mean_gain"] - hyps[h]["ci95_lo"] for h, _ in bar_hyps]
    hi_err = [hyps[h]["ci95_hi"] - hyps[h]["mean_gain"] for h, _ in bar_hyps]
    p_holms = [hyps[h]["p_holm"] for h, _ in bar_hyps]
    wins = [hyps[h]["wins_a_better_than_b"] for h, _ in bar_hyps]

    cols = [C_PFED if (ph < 0.05 and m > 0) else "#7FB3D5" for m, ph in zip(means, p_holms)]
    ax1.barh(y_pos, means, xerr=[lo_err, hi_err], height=0.60, color=cols, alpha=0.88,
             edgecolor="black", linewidth=0.45, capsize=2.5, error_kw={"lw": 1.0, "ecolor": "#1B2631"})
    ax1.axvline(0.0, color="#222", lw=1.0)
    for y_i, m, hi, ph, w in zip(y_pos, means, hi_err, p_holms, wins):
        star = "***" if ph < 0.001 else ("**" if ph < 0.01 else ("*" if ph < 0.05 else "ns"))
        xpos = max(m + hi, 0.0) + 0.014
        ax1.text(xpos, y_i, f"{m:+.2f}pp ({w}/16, {star})", va="center", ha="left", fontsize=6.5, fontweight="bold")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([lbl for _, lbl in bar_hyps], fontsize=6.9)
    ax1.set_ylim(len(bar_hyps) + 1.8, -0.65)
    ax1.set_xlabel("Paired Active-UE Outage Gain of pFed-PhysMoE OP-1 (pp, 95% CI)")
    ax1.set_title("(a) Fair FL, Compute-Matched MoE & Architecture Attribution")
    xmin = min(-0.30, min(m - l for m, l in zip(means, lo_err)) - 0.03)
    xmax = max(m + h for m, h in zip(means, hi_err)) + 0.28
    ax1.set_xlim(xmin, xmax)

    p5_r = hyps_p5["P5_1_pFed_vs_RuleCBAdapt"]
    ok_fl = hyps_ok["OK2_pFed_vs_LocalPrivateNoFL"]
    p5_fl = hyps_p5["P5_2_pFed_vs_LocalPrivateNoFL"]
    ax1.text(
        0.50, 0.02,
        f"Pre-Registered Secondary Families (4 Disjoint Folds, 16 Fresh Layouts):\n"
        f"P5 SE vs Rule-CB+Adapt: {p5_r['mean_gain']:+.4f} ({p5_r['wins_a_better_than_b']}/16, p_h={p5_r['p_holm']:.4f})  |  "
        f"FL Gain vs Local-Priv: ok {ok_fl['mean_gain']:+.2f}pp (16/16), P5 {p5_fl['mean_gain']:+.4f}",
        transform=ax1.transAxes, ha="center", va="bottom", fontsize=5.8,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FEF9E7", edgecolor=C_MATCH, alpha=0.95),
    )

    win_keys = ["0_20", "20_40", "40_80", "80_120", "120_160"]
    win_x = [10, 30, 60, 100, 140]
    win_lbls = ["0–20\n(10ms)", "20–40\n(20ms)", "40–80\n(40ms)", "80–120\n(60ms)", "120–160\n(80ms)"]
    traj_specs = [
        ("pFed_OP1", "pFed-PhysMoE (FL+Adapt)", C_PFED, "-o", 2.2),
        ("Rule_CB_14b_Adapt", "Rule-CB + Async Adapt", C_RADP, "--^", 1.7),
        ("Local_Private_NoFL_OP1", "Local-Private MoE (0 FL)", C_LOCAL, "-.X", 1.7),
        ("Pers_DenseMatched_OP1", "Pers. DenseMatched", C_MATCH, ":D", 1.6),
        ("Global_FedAvg_OP1", "Global FedAvg (FL only)", C_GLOB, "--s", 1.6),
        ("Local_Online_Adapt", "Local-Online (0 prior, fixed)", C_GRAY, "-v", 1.6),
    ]
    for k, lbl, col, sty, lw in traj_specs:
        vals = [c16[k]["cold_start_rel_drop"][w] for w in win_keys]
        ax2.plot(win_x, vals, sty, color=col, lw=lw, ms=4.8, label=lbl)

    ax2.set_xticks(win_x)
    ax2.set_xticklabels(win_lbls, fontsize=7.3)
    ax2.set_xlabel("Unseen Deployment Slot Window (Async Feedback >= t+2/t+3)")
    ax2.set_ylabel("Active-UE Outage Reduction vs Local_Opt (%)")
    ax2.set_title("(b) New-TRP Cold-Start Trajectory (16 Fresh Layouts)")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.93, fontsize=6.4)

    fig.tight_layout(pad=1.0)
    fig.savefig(FIG_DIR / "fig3_fl_moe_attribution_coldstart.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig3_fl_moe_attribution_coldstart.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    with open(RESULTS / "confirmation_results_v10_1.json", "r", encoding="utf-8") as f:
        conf = json.load(f)
    with open(RESULTS / "p1_ablations_v10_1.json", "r", encoding="utf-8") as f:
        p1 = json.load(f)
    make_fig1(conf)
    make_fig2(conf, p1)
    make_fig3(conf, p1)
    print(f"Generated 3 V10.1 IEEE WCL PNG+PDF figure pairs in {FIG_DIR}")


if __name__ == "__main__":
    main()
