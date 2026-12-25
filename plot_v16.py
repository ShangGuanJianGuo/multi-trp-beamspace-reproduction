"""Publication-Quality IEEE WCL Figures for V16-WCL Physics-Routed Dual-Ended MoE (`plot_v16.py`)."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
FIG = RES / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.2,
    "axes.labelsize": 8.5,
    "legend.fontsize": 7.3,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})


def main():
    conf = json.loads((RES / "confirmation_results_v16.json").read_text(encoding="utf-8"))

    # ===================== FIG 1: REGIME I PAIRED EQUAL-WIRE GAIN + UNIFIED PER-SLOT MAC PARETO =====================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.75), dpi=300)

    tks = list(conf["suite2_reg1_matched_wire"].keys())
    xs = np.arange(len(tks))
    comps_s2 = [
        ("Rule_V12_24+1b",      "vs Rule V12 (24+1b)",        "#7F7F7F", -0.27),
        ("V15_Original_Bandit", "vs V15 Original (Bandit)",   "#8E44AD", -0.09),
        ("Rule_MultiUE_16+9b",  "vs Rule MultiUE (16+9b)",    "#E67E22", +0.09),
        ("Dense8_Pruned",       "vs Dense8 + Same Prune",     "#2980B9", +0.27),
    ]
    bw = 0.17
    for key, lbl, col, dx in comps_s2:
        gains = [-conf["suite2_reg1_matched_wire"][t]["tests"][key]["mean"] for t in tks]
        err_lo = [gains[i] - (-conf["suite2_reg1_matched_wire"][t]["tests"][key]["ci95"][1]) for i, t in enumerate(tks)]
        err_hi = [(-conf["suite2_reg1_matched_wire"][t]["tests"][key]["ci95"][0]) - gains[i] for i, t in enumerate(tks)]
        ax1.bar(xs + dx, gains, width=bw, color=col, alpha=0.88, edgecolor="black", linewidth=0.45,
                yerr=[np.maximum(0.0, err_lo), np.maximum(0.0, err_hi)], capsize=2.2,
                error_kw=dict(lw=0.85, ecolor="#333333"), label=lbl)
    ax1.axhline(0.0, color="black", linewidth=0.8)
    ax1.set_xticks(xs)
    ax1.set_xticklabels([f"{float(t[1:]):.1f} bit" for t in tks])
    ax1.set_xlabel("Matched Realized Inter-TRP Wire Bits (Zero Extrapolation)")
    ax1.set_ylabel("Paired Outage Reduction by V16 (+pp, Higher = Better)")
    ax1.set_ylim(0.0, 0.242)
    ax1.set_title("(a) Regime I: Paired Equal-Wire Gain of V16 PhyMoE (n=30–32/32, 95% CI)")
    ax1.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.94, fontsize=6.8)

    m14 = conf["suite1_reg2"]["B14_C104"]["methods"]
    pts = [
        ("V16_PhyMoE_Sparse",        "V16 PhyMoE Sparse\n(1,087 MACs, Ours)", "#C0392B", "*", 145, (38, -18)),
        ("V16_PhyMoE_Full",          "V16 PhyMoE Full (1,189)",               "#E74C3C", "o", 50,  (55, 2)),
        ("Dense8_Pruned",            "Dense8 Pruned (1,093)",                 "#2980B9", "v", 48,  (24, 24)),
        ("EpistMoE_Upgraded_Sparse", "EpistMoE Upgraded (1,094)",             "#16A085", "s", 46,  (14, 46)),
        ("Dense24_Pruned",           "Dense24 Pruned\n(3,242 MACs)",          "#1F618D", "^", 54,  (-28, 26)),
        ("Dense24_Full",             "Dense24 Full\n(3,539 MACs)",            "#2C3E50", "D", 48,  (-55, -24)),
        ("FlatDense13",              "FlatDense13\n(2,111 MACs)",             "#7F8C8D", "X", 55,  (12, -8)),
    ]
    for key, lbl, col, mk, sz, offs in pts:
        if key not in m14:
            continue
        x_m = m14[key]["total_macs_slot"]
        y_o = m14[key]["outage_pct"]
        ax2.scatter([x_m], [y_o], color=col, marker=mk, s=sz, zorder=5, edgecolors="black", linewidths=0.5)
        use_arr = key in ("V16_PhyMoE_Sparse", "V16_PhyMoE_Full", "Dense8_Pruned", "EpistMoE_Upgraded_Sparse", "Dense24_Pruned")
        ax2.annotate(lbl, (x_m, y_o), xytext=offs, textcoords="offset points", fontsize=6.9,
                     color=col, fontweight=("bold" if "Ours" in lbl else "normal"),
                     arrowprops=dict(arrowstyle="-", color=col, lw=0.65, alpha=0.7) if use_arr else None)
    ax2.set_xlim(900, 3850)
    ax2.set_ylim(13.356, 13.488)
    ax2.set_xlabel("Unified Total Active Neural MACs / TRP-Slot (Sender + Helper + 4-UE Forecast)")
    ax2.set_ylabel("Outage Rate at B14, C=104 (%)")
    ax2.set_title("(b) Unified Per-TRP-Slot Compute-Accuracy Pareto (0.0-MAC Hook)")
    plt.tight_layout()
    fig.savefig(FIG / "fig1_v16_reg1_and_pareto.pdf", bbox_inches="tight")
    fig.savefig(FIG / "fig1_v16_reg1_and_pareto.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ===================== FIG 2: REGIME II BUDGET FRONTIER + HELPER SAME-PACKET =====================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.65), dpi=300)
    cells_b = ["B8_C104", "B14_C52", "B14_C104", "B14_C208", "B20_C104", "B26_C104"]
    x_c = np.arange(len(cells_b))
    for key, lbl, col, ls, mk in [
        ("Rule_V12_24+1b",      "Rule V12 (24+1b)",         "#7F7F7F", ":",  "s"),
        ("Rule_MultiUE_16+9b",  "Rule MultiUE (16+9b)",     "#E67E22", "--", "^"),
        ("V15_Original_Bandit", "V15 Original (Bandit)",    "#8E44AD", "-.", "D"),
        ("Dense8_Pruned",       "Dense8 + Same Prune",      "#2980B9", "--", "v"),
        ("V16_PhyMoE_Sparse",   "V16 PhyMoE Sparse (Ours)", "#C0392B", "-",  "o"),
    ]:
        ys = [conf["suite1_reg2"][c]["methods"][key]["outage_pct"] for c in cells_b]
        ax1.plot(x_c, ys, color=col, linestyle=ls, marker=mk, linewidth=1.8 if "Ours" in lbl else 1.3,
                 markersize=4.8, label=lbl)
    ax1.set_xticks(x_c)
    ax1.set_xticklabels(["B8\nC104", "B14\nC52", "B14\nC104", "B14\nC208", "B20\nC104", "B26\nC104"])
    ax1.set_ylabel("Network Outage Rate (%)")
    ax1.set_title("(a) Regime II: Per-TRP Token-Bucket Frontier (6 Cells)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)

    s3 = conf["suite3_helper"]
    h_order = [
        ("Legacy_5Step",        "Legacy\n5-Step",   "#7F8C8D"),
        ("Dev4Grid_Rule",       "Fixed\n4-Grid",    "#95A5A6"),
        ("Helper_MoE_Misrouted","MoE\nMisrouted",   "#E67E22"),
        ("Helper_Dense24",      "Helper\nDense24",  "#2980B9"),
        ("Proposed_Helper_MoE", "Helper\nMoE (Ours)","#C0392B"),
    ]
    xh = np.arange(len(h_order))
    solves = [s3[k]["solves_per_layout"] for k, _, _ in h_order]
    cols = [c for _, _, c in h_order]
    bars = ax2.bar(xh, solves, color=cols, width=0.56, edgecolor="black", linewidth=0.5)
    for b_i, (k, _, _) in enumerate(h_order):
        ax2.text(b_i, solves[b_i] + 25, f"{solves[b_i]:.0f}\n({s3[k]['outage_pct']:.2f}%)",
                 ha="center", va="bottom", fontsize=7.0)
    sav_lp = 100.0 * (1.0 - s3["Proposed_Helper_MoE"]["solves_per_layout"] / s3["Legacy_5Step"]["solves_per_layout"])
    sav_mc = 100.0 * (1.0 - s3["Proposed_Helper_MoE"]["helper_total_macs_slot"] / max(1e-6, s3["Helper_Dense24"]["helper_total_macs_slot"]))
    ax2.set_xticks(xh); ax2.set_xticklabels([l for _, l, _ in h_order])
    ax2.set_ylim(0, max(solves) * 1.24)
    ax2.set_ylabel("Physical LP Solves / Layout")
    ax2.set_title(f"(b) Helper Same-Packet ({sav_lp:.1f}% Less LP; {sav_mc:.1f}% Less MACs)")
    plt.tight_layout()
    fig.savefig(FIG / "fig2_v16_reg2_and_helper.pdf", bbox_inches="tight")
    fig.savefig(FIG / "fig2_v16_reg2_and_helper.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ===================== FIG 3: FL SCARCITY CURVE + 4-ZONE SPECIALIZATION =====================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.65), dpi=300)
    fracs = [10, 25, 50, 100]
    s5 = conf["suite5_fl_scarcity"]
    fed_y = [s5["FedPhyMoE_10"]["outage_pct"], s5["FedPhyMoE_25"]["outage_pct"],
             s5["FedPhyMoE_50"]["outage_pct"], m14["V16_PhyMoE_Sparse"]["outage_pct"]]
    priv_y = [s5[f"LocalPriv_PhyMoE_{f}"]["outage_pct"] for f in fracs]
    d24_y = [s5["FedDense24_10"]["outage_pct"], s5["FedDense24_25"]["outage_pct"],
             s5["FedDense24_50"]["outage_pct"], m14["Dense24_Pruned"]["outage_pct"]]
    ax1.plot(fracs, priv_y, "s--", color="#7F8C8D", linewidth=1.5, label="Local-Private PhyMoE")
    ax1.plot(fracs, d24_y, "^-.", color="#2980B9", linewidth=1.4, label="8-bit FedDense24 (3x MACs)")
    ax1.plot(fracs, fed_y, "o-", color="#C0392B", linewidth=1.9, label="8-bit FedPhyMoE (Ours)")
    ax1.set_xticks(fracs); ax1.set_xticklabels(["10%", "25%", "50%", "100%"])
    ax1.set_xlabel("Local Training Data Fraction per TRP")
    ax1.set_ylabel("Blind Outage Rate at B14, C=104 (%)")
    ax1.set_title("(a) 8-bit Federated Learning Data-Scarcity Curve")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)

    zinfo = conf["suite5_four_zones"]
    znames = list(zinfo.keys())
    zshort = ["Highway\nHighMob", "Dense\nCoupled", "O2I\nFiberEdge", "Tight\nBackhaul"]
    r0 = np.array([zinfo[z]["expert_activation_pct"][0] for z in znames])
    r1 = np.array([zinfo[z]["expert_activation_pct"][1] for z in znames])
    r2 = np.array([zinfo[z]["expert_activation_pct"][2] for z in znames])
    xz = np.arange(4)
    ax2.bar(xz, r0, width=0.52, color="#2E86C1", label="Exp 0: Single-Rescue")
    ax2.bar(xz, r1, width=0.52, bottom=r0, color="#27AE60", label="Exp 1: Joint/Multi-Src")
    ax2.bar(xz, r2, width=0.52, bottom=r0 + r1, color="#E67E22", label="Exp 2: Robust/Unc.")
    for i in range(4):
        ax2.text(i, r0[i] / 2, f"{r0[i]:.1f}%", ha="center", va="center", color="white", fontsize=7.2, fontweight="bold")
        ax2.text(i, r0[i] + r1[i] / 2, f"{r1[i]:.1f}%", ha="center", va="center", color="white", fontsize=7.2, fontweight="bold")
        ax2.text(i, r0[i] + r1[i] + r2[i] / 2, f"{r2[i]:.1f}%", ha="center", va="center", color="white", fontsize=7.2, fontweight="bold")
    ax2.set_xticks(xz); ax2.set_xticklabels(zshort)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Expert Routing Share (%)")
    ax2.set_title("(b) Multi-Dim Physics Expert Activation Across 4 Zones")
    ax2.legend(loc="upper center", ncol=3, fontsize=6.6, frameon=True)
    plt.tight_layout()
    fig.savefig(FIG / "fig3_v16_fl_and_four_zones.pdf", bbox_inches="tight")
    fig.savefig(FIG / "fig3_v16_fl_and_four_zones.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ===================== FIG 4: UNCONFOUNDED ABLATIONS + DYNAMIC TWO-SHOCK =====================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.85), dpi=300)
    s4 = conf["suite4_b14_ablations"]
    ab_list = [
        ("DropExp2_RobustUnc",     "Drop Exp2 (Robust)"),
        ("Proto_NoRcpt_0b",        "No Receipt (24+0b)"),
        ("Pricing_Greedy0",        "Greedy Pricing"),
        ("DropExp1_JointMultiSrc", "Drop Exp1 (Joint)"),
        ("Pricing_Fixed2P",        "FixedPrice 2P"),
        ("Sup_PureLocalBandit",    "Pure-Local Bandit"),
        ("Route_Random",           "Random Routing"),
        ("DropExp0_SingleRescue",  "Drop Exp0 (Single)"),
        ("Proto_Old24_1b",         "Old Proto (24+1b)"),
        ("Loss_CF_PureBCE",        "CF Pure-BCE Only"),
        ("Bellman_LegacyRand",     "Legacy Rand Bellman"),
    ]
    ab_vals = [-s4[k]["V16PhyMoE_minus_x"]["mean"] for k, _ in ab_list]  # positive = degradation when ablated!
    ab_lbls = [l for _, l in ab_list]
    ya = np.arange(len(ab_list))
    bar_cols = ["#C0392B" if v >= 0 else "#2980B9" for v in ab_vals]
    ax1.barh(ya, ab_vals, color=bar_cols, alpha=0.86, edgecolor="black", linewidth=0.5)
    ax1.axvline(0.0, color="black", linewidth=0.8)
    for i, v in enumerate(ab_vals):
        ax1.text(max(v, 0) + 0.005, i, f"{v:+.3f} pp", va="center", fontsize=6.7)
    ax1.set_yticks(ya); ax1.set_yticklabels(ab_lbls)
    ax1.invert_yaxis()
    ax1.set_xlim(-0.04, 0.455)
    ax1.set_xlabel("Outage Degradation When Ablated (+pp)")
    ax1.set_title("(a) Unconfounded Module Ablations (B14, C=104)")

    s6 = conf["suite6_dynamic"]
    d_methods = [
        ("V16_Stationary",            "V16 Stationary",     "#95A5A6"),
        ("Old24+1b_PerSlot",          "Old 24+1b PerSlot",  "#2980B9"),
        ("Rule_MultiUE_16+9b_PerSlot","Rule MultiUE 16+9b", "#E67E22"),
        ("V15_Orig_PerSlot",          "V15 Orig PerSlot",   "#8E44AD"),
        ("V16_16+9b_PerSlot",         "V16 16+9b (Ours)",   "#C0392B"),
    ]
    xd = np.arange(2); bw = 0.15
    for idx_m, (mk, ml, mc) in enumerate(d_methods):
        yv = [s6["shock1_90_140"][mk]["outage_pct"], s6["shock2_140_200"][mk]["outage_pct"]]
        ax2.bar(xd + (idx_m - 2) * bw, yv, width=bw, color=mc, label=ml, edgecolor="black", linewidth=0.4)
    ax2.set_xticks(xd); ax2.set_xticklabels(["Shock 1: Backhaul\nCongestion [90,140)", "Shock 2: Helper\nguard_tight [140,200)"])
    all_dy = [s6[sh][mk]["outage_pct"] for sh in ("shock1_90_140", "shock2_140_200") for mk, _, _ in d_methods]
    ax2.set_ylim(min(all_dy) - 0.14, max(all_dy) + 0.12)
    ax2.set_ylabel("Post-Shock Outage Rate (%)")
    ax2.set_title("(b) Two-Shock Dynamic Blind Confirmation (16 Layouts)")
    ax2.legend(loc="upper left", fontsize=6.8, frameon=True, framealpha=0.94)
    plt.tight_layout()
    fig.savefig(FIG / "fig4_v16_ablations_and_dynamic.pdf", bbox_inches="tight")
    fig.savefig(FIG / "fig4_v16_ablations_and_dynamic.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[DONE] Generated 4 V16 publication figures (PDF + PNG) in {FIG}")


if __name__ == "__main__":
    main()
