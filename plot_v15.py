"""Generate 4 Crisp Publication-Grade IEEE WCL Figures (PDF + 300-DPI PNG) from V15 Blind Confirmation Results."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"
FIG_DIR = RES_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.2,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
})


def save_fig(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    conf = json.loads((RES_DIR / "confirmation_results_v15.json").read_text(encoding="utf-8"))

    # -------- Fig 1: Multi-Budget Outage Frontier & Matched Wire-Bit Comparison --------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))
    bks = ["B8_C104", "B14_C52", "B14_C104", "B14_C208", "B20_C104", "B26_C104"]
    x_lbl = ["B8\nC104", "B14\nC52", "B14\nC104", "B14\nC208", "B20\nC104", "B26\nC104"]
    x_pos = np.arange(len(bks))
    series1 = [
        ("Rule_V12_24+1b", "V12 Single-UE Rule (24+1b)", "#6c757d", "--", "s"),
        ("Rule_MultiUE_16+9b", "Multi-UE Rule (16+9b)", "#2b8cbe", "-.", "^"),
        ("FlatDense13", "FlatDense (16+9b)", "#e66101", ":", "D"),
        ("Dual_SetDense24", "Dual-Ended SetDense24 (16+9b)", "#5e3c99", "--", "v"),
        ("Proposed_V15_DualMoE", "Proposed V15 Dual-MoE (16+9b)", "#007a5a", "-", "o"),
    ]
    for mk, lbl, col, ls, mrk in series1:
        ys = [conf["suite1_reg2"][bk]["methods"][mk]["outage_pct"] for bk in bks]
        ax1.plot(x_pos, ys, label=lbl, color=col, linestyle=ls, marker=mrk, linewidth=2.0, markersize=5.5)
    ax1.set_xticks(x_pos); ax1.set_xticklabels(x_lbl)
    ax1.set_ylabel("Network Outage Rate (%)")
    ax1.set_title("(a) Per-TRP Token-Bucket Frontier (32 Blind Layouts)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)

    # Panel (b): Compute-Accuracy Pareto at Primary B14_C104
    m14 = conf["suite1_reg2"]["B14_C104"]["methods"]
    pts = [
        ("FlatDense13", "FlatDense13\n(3,094 MACs)", "#e66101", "D", (12, -8)),
        ("Old24+1b_FairBandit", "Old 24+1b Bandit", "#7f7f7f", "P", (-35, 16)),
        ("Dual_SetDense24", "Dual SetDense24\n(5,275 MACs)", "#5e3c99", "v", (-78, 16)),
        ("Dual_SetDense24_SelfEE", "SetDense24 Self-EE\n(4,378 MACs)", "#8073ac", "^", (-55, -24)),
        ("Dual_SetDense8", "Dual SetDense8 (1,704 MACs)", "#2b8cbe", "s", (-10, 32)),
        ("Proposed_V15_DualMoE", "V15 Dual-MoE (1,731 MACs)", "#007a5a", "o", (24, 14)),
        ("Proposed_V15_DualMoE_Sparse", "Proposed V15 Sparse-MoE\n(1,571 MACs, -70.2%)", "#005a32", "*", (10, -24)),
    ]
    for mk, lbl, col, mrk, ofs in pts:
        d = m14[mk]
        tot_mac = d["sender_macs_feas"] + d["helper_macs_event"]
        ax2.scatter(tot_mac, d["outage_pct"], color=col, marker=mrk, s=(130 if mrk == "*" else 68), zorder=5)
        ax2.annotate(
            lbl, (tot_mac, d["outage_pct"]), xytext=ofs, textcoords="offset points",
            fontsize=7.6, color=col, fontweight=("bold" if "Proposed" in lbl else "normal"),
            arrowprops=dict(arrowstyle="-", color=col, lw=0.7, alpha=0.65),
        )
    ax2.set_xlim(1300, 5650)
    ax2.set_ylim(12.586, 12.696)
    ax2.set_xlabel("Combined Active Neural MACs (Sender Feas. + Helper Event)")
    ax2.set_ylabel("Network Outage Rate (%)")
    ax2.set_title("(b) Accuracy-Compute Pareto at B=14, C=104 (4 Seeds)")
    fig.tight_layout()
    save_fig(fig, "fig1_v15_frontier_and_pareto")

    # -------- Fig 2: Helper-Side Controlled Same-Packet Study (Solves, Rescues, MACs) --------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.8))
    hs = conf["suite3_helper_same_pkt"]
    h_order = ["Legacy_5Step", "Dev4Grid_Rule", "Helper_MoE_Misrouted", "Helper_Dense8", "Helper_Dense24", "Helper_MoE"]
    h_lbls = ["Legacy\n5-Step", "Dev 4-Grid\nRule", "MoE\nMisrouted", "Helper\nDense8", "Helper\nDense24", "Proposed\nHelper MoE"]
    h_cols = ["#9aa0a6", "#7b8a97", "#d95f02", "#2b8cbe", "#5e3c99", "#007a5a"]
    y_resc = [hs[k]["net_resc_per_layout"] for k in h_order]
    y_solv = [hs[k]["solves_per_layout"] for k in h_order]
    xp = np.arange(len(h_order))
    b1 = ax1.bar(xp, y_resc, color=h_cols, width=0.62)
    ax1.set_xticks(xp); ax1.set_xticklabels(h_lbls, fontsize=8.0)
    ax1.set_ylabel("Net Rescued UE-Slots / Layout")
    ax1.set_title("(a) Identical-Packet Helper Net Rescues")
    ax1.set_ylim(min(y_resc) - 5.0, max(y_resc) + 3.5)
    for bar, val in zip(b1, y_resc):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.35, f"{val:.1f}", ha="center", va="bottom", fontsize=7.8)

    b2 = ax2.bar(xp, y_solv, color=h_cols, width=0.62)
    ax2.set_xticks(xp); ax2.set_xticklabels(h_lbls, fontsize=8.0)
    solv_red = 100.0 * (1.0 - hs["Helper_MoE"]["solves_per_layout"] / hs["Legacy_5Step"]["solves_per_layout"])
    mac_red = 100.0 * (1.0 - hs["Helper_MoE"]["macs_event"] / hs["Helper_Dense24"]["macs_event"])
    ax2.set_ylabel("Physical Projection/LP Solves / Layout")
    ax2.set_title(f"(b) Helper Solver Burden (-{solv_red:.1f}% Solves; -{mac_red:.1f}% MACs vs Dense24)")
    ax2.set_ylim(0, max(y_solv) * 1.15)
    for bar, val, k in zip(b2, y_solv, h_order):
        m_txt = f"{val:.0f}\n({hs[k]['macs_event']:.0f}M)" if hs[k]["macs_event"] > 0 else f"{val:.0f}"
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 25, m_txt, ha="center", va="bottom", fontsize=7.5)
    fig.tight_layout()
    save_fig(fig, "fig2_v15_helper_same_packet")

    # -------- Fig 3: Pure-Local Causal Bandit FL Data-Scarcity Curve --------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.8))
    fracs = [10, 25, 50, 100]
    fl = conf["suite5_fl_scarcity"]
    fed_moe_out = [fl["FedMoE_10"]["outage_pct"], fl["FedMoE_25"]["outage_pct"], fl["FedMoE_50"]["outage_pct"], m14["Proposed_V15_DualMoE"]["outage_pct"]]
    fed_sd_out = [fl["FedSetDense24_10"]["outage_pct"], fl["FedSetDense24_25"]["outage_pct"], fl["FedSetDense24_50"]["outage_pct"], m14["Dual_SetDense24"]["outage_pct"]]
    priv_out = [fl["LocalPriv_MoE_10"]["outage_pct"], fl["LocalPriv_MoE_25"]["outage_pct"], fl["LocalPriv_MoE_50"]["outage_pct"], fl["LocalPriv_MoE_100"]["outage_pct"]]
    fed_moe_r = [fl["FedMoE_10"]["net_resc_sum32"], fl["FedMoE_25"]["net_resc_sum32"], fl["FedMoE_50"]["net_resc_sum32"], m14["Proposed_V15_DualMoE"]["net_resc_sum32"]]
    priv_r = [fl["LocalPriv_MoE_10"]["net_resc_sum32"], fl["LocalPriv_MoE_25"]["net_resc_sum32"], fl["LocalPriv_MoE_50"]["net_resc_sum32"], fl["LocalPriv_MoE_100"]["net_resc_sum32"]]

    ax1.plot(fracs, priv_out, "r--s", lw=2.0, ms=6, label="Local-Private MoE (No FL)")
    ax1.plot(fracs, fed_sd_out, color="#5e3c99", ls="-.", marker="v", lw=2.0, ms=6, label="8-bit FedAvg SetDense24 (3x MACs)")
    ax1.plot(fracs, fed_moe_out, color="#007a5a", ls="-", marker="o", lw=2.2, ms=6.5, label="Proposed 8-bit FedMoE")
    ax1.set_xticks(fracs); ax1.set_xticklabels([f"{f}%" for f in fracs])
    ax1.set_xlabel("Per-TRP Local Bandit Training Data Fraction")
    ax1.set_ylabel("Network Outage Rate (%)")
    ax1.set_title("(a) Pure-Local Bandit FL vs Local-Private Outage")
    ax1.legend(loc="upper right", frameon=True)

    w = 0.34; xp = np.arange(len(fracs))
    b_p = ax2.bar(xp - w/2, priv_r, width=w, color="#d95f02", label="Local-Private MoE")
    b_f = ax2.bar(xp + w/2, fed_moe_r, width=w, color="#007a5a", label="Proposed 8-bit FedMoE")
    ax2.set_xticks(xp); ax2.set_xticklabels([f"{f}%" for f in fracs])
    ax2.set_xlabel("Per-TRP Local Bandit Training Data Fraction")
    ax2.set_ylabel("Total Net Rescued UE-Slots (32 Blind Layouts)")
    ax2.set_title("(b) Net Rescued Weak UEs Under Data Scarcity")
    ax2.set_ylim(0, max(fed_moe_r) * 1.18)
    for bar, v in zip(b_f, fed_moe_r):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 35, f"{v:.0f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#005a32")
    for bar, v in zip(b_p, priv_r):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 35, f"{v:.0f}", ha="center", va="bottom", fontsize=7.8, color="#a63603")
    ax2.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    save_fig(fig, "fig3_v15_fl_scarcity_curve")

    # -------- Fig 4: Expert Irreplaceability, Bellman/Protocol Ablation & Dynamic Two-Shock --------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))
    abl = conf["suite4_b14_ablations"]
    a_items = [
        ("DropRole2_Capable", "Drop Capable Exp (R2)"),
        ("DropRole1_Constrained", "Drop Constrained Exp (R1)"),
        ("Proto_NoRcpt_0b_u24", "0-bit Receipt (u=24)"),
        ("Pricing_Greedy0", "Bellman -> Greedy (0)"),
        ("Pricing_Fixed1P", "Bellman -> FixedPrice 1P"),
        ("Pricing_Fixed2P", "Bellman -> FixedPrice 2P"),
        ("Pricing_CreditOnly_Pooled", "Bellman -> Pooled CreditOnly"),
    ]
    diffs = [-abl[k]["DualMoE_minus_x"]["mean"] for k, _ in a_items]
    lo = [-abl[k]["DualMoE_minus_x"]["ci95"][1] for k, _ in a_items]
    hi = [-abl[k]["DualMoE_minus_x"]["ci95"][0] for k, _ in a_items]
    y_pos = np.arange(len(a_items))
    bar_cols = ["#b2182b", "#d6604d", "#f4a582", "#4393c3", "#2166ac", "#2166ac", "#67a9cf"]
    ax1.barh(y_pos, diffs, color=bar_cols, height=0.62)
    ax1.errorbar(diffs, y_pos, xerr=[np.maximum(0, np.array(diffs) - np.array(lo)), np.maximum(0, np.array(hi) - np.array(diffs))],
                 fmt="none", ecolor="black", elinewidth=1.1, capsize=2.5)
    ax1.axvline(0.0, color="black", lw=0.9)
    ax1.set_yticks(y_pos); ax1.set_yticklabels([lbl for _, lbl in a_items], fontsize=8.0)
    ax1.invert_yaxis()
    ax1.set_xlabel("Outage Degradation When Ablated (+pp, Higher = More Crucial)")
    ax1.set_title("(a) Expert, Protocol & Bellman Ablations (B=14, 32 Layouts)")

    # Panel (b): Dynamic Two-Shock (16 Blind Layouts 990000..990015)
    dyn = conf["suite6_dynamic_2shock"]
    d_methods = [
        ("Rule_MultiUE_24+1b_PerSlot", "Multi-UE Rule (24+1b)", "#6c757d"),
        ("Old24+1b_Stationary", "Old 24+1b Stationary", "#e66101"),
        ("Old24+1b_PerSlot", "Old 24+1b Per-Slot", "#2b8cbe"),
        ("V15_16+9b_PerSlot", "Proposed V15 (16+9b Per-Slot)", "#007a5a"),
    ]
    xp = np.arange(2); bw = 0.19
    for idx_m, (mk, lbl, col) in enumerate(d_methods):
        vals = [dyn["shock1"][mk], dyn["shock2"][mk]]
        bars = ax2.bar(xp + (idx_m - 1.5) * bw, vals, width=bw, color=col, label=lbl)
        for bar, v in zip(bars, vals):
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0, rotation=0)
    ax2.set_xticks(xp); ax2.set_xticklabels(["Shock 1: Backhaul\nCongestion [90,140)", "Shock 2: Helper Guard\nFlip [140,200)"])
    ax2.set_ylabel("Post-Shock Outage Rate (%)")
    ax2.set_title("(b) Two-Shock Dynamic Adaptation (16 Blind Layouts)")
    all_dv = [dyn[sh][mk] for sh in ("shock1", "shock2") for mk, _, _ in d_methods]
    ax2.set_ylim(min(all_dv) - 0.35, max(all_dv) + 0.55)
    ax2.legend(loc="upper left", fontsize=7.6, frameon=True)
    fig.tight_layout()
    save_fig(fig, "fig4_v15_ablations_and_dynamic")
    print(f"[PASS] Generated 4 publication PDF/PNG figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
