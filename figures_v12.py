"""Generate IEEE WCL Publication-Grade Core Figures for V12-WCL Final from Frozen Confirmation Results."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_V12 = Path(__file__).resolve().parent
RES_DIR = ROOT_V12 / "results"
FIG_DIR = RES_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.2,
    "axes.titlesize": 10.2,
    "axes.labelsize": 9.2,
    "legend.fontsize": 7.6,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "figure.dpi": 200,
})


def make_fig1(conf: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.2))

    # Panel (a): Regime II Policer + Pricing Discriminator (Bellman vs FixedPrice vs CreditOnly vs Greedy vs Rule)
    r2 = conf["reg2_summary"]
    d1 = conf["disc1_pricing_ablation"]
    Bs = [8, 14, 20, 26]
    ax1.plot(Bs, [r2[f"B{b}_C104"]["methods"]["Rule_Single_378"]["outage_pct"] for b in Bs], "s--", color="#7f7f7f", lw=1.5, ms=5.0, label="Rule Single (thr=0.38)")
    ax1.plot(Bs, [r2[f"B{b}_C104"]["methods"]["Rule_Adapt_010"]["outage_pct"] for b in Bs], "^--", color="#d62728", lw=1.5, ms=5.0, label="Rule Adapt (thr=0.10)")
    ax1.plot(Bs, [d1[f"B{b}_C104"]["methods"]["Greedy0_Full"]["outage_pct"] for b in Bs], "x:", color="#8c564b", lw=1.6, ms=5.5, label="MoE Greedy (No Price)")
    ax1.plot(Bs, [d1[f"B{b}_C104"]["methods"]["FixedPrice_Full"]["outage_pct"] for b in Bs], "v-.", color="#ff7f0e", lw=1.8, ms=5.2, label="MoE Dev-Optimal FixedPrice")
    ax1.plot(Bs, [d1[f"B{b}_C104"]["methods"]["CreditOnly_Full"]["outage_pct"] for b in Bs], "d:", color="#9467bd", lw=1.6, ms=4.8, label="MoE Credit-Only Value Table")
    ax1.plot(Bs, [r2[f"B{b}_C104"]["methods"]["MoE_Full_Bell"]["outage_pct"] for b in Bs], "o-", color="#17becf", lw=1.8, ms=5.0, label="MoE Full + Bellman (Credit+Load)")
    ax1.plot(Bs, [r2[f"B{b}_C104"]["methods"]["MoE_Sparse_Bell"]["outage_pct"] for b in Bs], "o-", color="#1f77b4", lw=2.3, ms=5.6, label="BudgetPhysMoE Sparse + Bellman")
    ax1.set_xticks(Bs)
    ax1.set_xlabel("Per-TRP Control Refill Rate $B$ (bit/slot, Bucket $C=104$)")
    ax1.set_ylabel("Network Active-UE Outage (%)")
    ax1.set_title("(a) Token-Bucket Policer & Pricing Controls (32 Unseen)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.93)

    # Panel (b): Same-MoE Single-Only vs Dual-Allowed & Shallow-Bucket (B=14, C=52) Comparison
    d2 = conf["disc2_single_vs_dual"]
    cells = ["B8_C104", "B14_C52", "B14_C104", "B14_C208", "B20_C104", "B26_C104"]
    clbls = ["B8\nC104", "B14\nC52*", "B14\nC104", "B14\nC208", "B20\nC104", "B26\nC104"]
    x = np.arange(len(cells))
    w = 0.27
    loc_o = conf["local_opt_outage_pct"]
    g_rule = [loc_o - r2[c]["methods"][r2[c]["precommitted_rule"]]["outage_pct"] for c in cells]
    g_sing = [loc_o - d2[c]["methods"]["SingleOnly_OwnBell_Full"]["outage_pct"] for c in cells]
    g_dual = [loc_o - r2[c]["methods"]["MoE_Full_Bell"]["outage_pct"] for c in cells]
    ax2.bar(x - w, g_rule, width=w, color="#7f7f7f", label="Pre-Committed Rule")
    ax2.bar(x,     g_sing, width=w, color="#ff7f0e", label="Same MoE: Single-Only (Own DP)")
    ax2.bar(x + w, g_dual, width=w, color="#1f77b4", label="Same MoE: Dual-Allowed (Bellman)")
    for i, c in enumerate(cells):
        diff_sd = d2[c]["tests_DualFull_minus_x"]["SingleOnly_OwnBell_Full"]["mean"]
        top_y = max(g_rule[i], g_sing[i], g_dual[i])
        ax2.text(x[i] + w * 0.5, top_y + 0.025, f"{-diff_sd:+.3f}", ha="center", va="bottom", fontsize=7.0, color="#1f77b4")
    ax2.set_xticks(x)
    ax2.set_xticklabels(clbls, fontsize=8.0)
    ax2.set_ylim(0.0, max(g_dual) + 0.34)
    ax2.set_ylabel("Outage Reduction vs. Local_Opt (pp)")
    ax2.set_title("(b) Single vs. Dual Net Gain (+pp Label; *C52 Also Saves 2.6% Bits)")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.93)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig1_budget_and_pricing_controls.{ext}", bbox_inches="tight")
    plt.close(fig)


def make_fig2(conf: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.1))

    # Panel (a): Regime I Billed Control Bits vs Outage (Zero Extrapolation)
    r1 = conf["reg1_curves"]
    styles = [
        ("Rule_Single_1b",    "Single-CB 1-bit Rule",       "s--", "#7f7f7f", 1.5),
        ("Rule_Adapt_1b",     "Adaptive CB 1-bit Rule",     "^--", "#d62728", 1.6),
        ("Rule_TunedDual_1b", "Tuned-Dual 1-bit Rule",      "v--", "#ff7f0e", 1.6),
        ("Logistic",          "Logistic + Same Pricing",    "d:",  "#8c564b", 1.4),
        ("Dense_Compute",     "Compute-Matched Dense",      "p:",  "#9467bd", 1.4),
        ("Dense_Param",       "Param-Matched Dense",        "h:",  "#2ca02c", 1.4),
        ("MoE_Full",          "BudgetPhysMoE (Full)",       "o-.", "#17becf", 1.6),
        ("MoE_Sparse",        "BudgetPhysMoE (Sparse)",     "o-",  "#1f77b4", 2.2),
    ]
    for key, lbl, fmt, col, lw in styles:
        pts = sorted(r1[key], key=lambda x: x["bits"])
        xs = [p["bits"] for p in pts if p["bits"] >= 2.0]
        ys = [p["outage_pct"] for p in pts if p["bits"] >= 2.0]
        ax1.plot(xs, ys, fmt, color=col, linewidth=lw, markersize=4.5, label=lbl)
    ax1.axhline(conf["local_opt_outage_pct"], color="black", linestyle=":", linewidth=1.1, label=f"Local_Opt ({conf['local_opt_outage_pct']:.2f}%)")
    ax1.set_xlabel("Billed Control Overhead (bit/TRP/slot, incl. 1-bit receipt)")
    ax1.set_ylabel("Network Active-UE Outage (%)")
    ax1.set_title("(a) Regime I: Billed Control Overhead vs. Outage (32 Unseen)")
    ax1.set_xlim(2.5, 16.5)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, ncol=1)

    # Panel (b): Unseen 16-Layout Two-Shock Dynamic Adaptation
    ds = conf["dynamic_summary"]
    tags = ["MoE_Stationary", "MoE_PerReceipt", "MoE_PerSlot", "Rule_PerSlot"]
    tlbls = ["MoE\nStationary", "MoE\nPer-Receipt", "MoE\nPer-Slot (Ours)", "Rule\nPer-Slot"]
    s1_vals = [ds[t]["shock1_congestion"]["post25_out_pct"] for t in tags]
    s2_vals = [ds[t]["shock2_guard"]["post25_out_pct"] for t in tags]
    s1_rec = [ds[t]["shock1_congestion"]["recovered_layouts"] for t in tags]
    s2_rec = [ds[t]["shock2_guard"]["recovered_layouts"] for t in tags]
    xb = np.arange(len(tags))
    wb = 0.34
    b1 = ax2.bar(xb - wb / 2, s1_vals, width=wb, color="#1f77b4", label="Shock 1: Congestion Rotation [90,115)")
    b2 = ax2.bar(xb + wb / 2, s2_vals, width=wb, color="#d62728", alpha=0.85, label="Shock 2: Guard Rotation [140,165)")
    for rect, rec in zip(b1, s1_rec):
        ax2.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.03, f"{rec}/16", ha="center", va="bottom", fontsize=7.5)
    for rect, rec in zip(b2, s2_rec):
        ax2.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.03, f"{rec}/16", ha="center", va="bottom", fontsize=7.5)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(tlbls, fontsize=8.0)
    ax2.set_ylabel("Post-Shock 25-Slot Cumulative Outage (%)")
    ax2.set_ylim(min(s1_vals + s2_vals) - 0.5, max(s1_vals + s2_vals) + 0.45)
    ax2.set_title("(b) Two-Shock Adaptation (Labels: OK-Rate Recovered / 16)")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.4)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig2_reg1_and_dynamic_shocks.{ext}", bbox_inches="tight")
    plt.close(fig)


def make_fig3(conf: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.8))

    r2 = conf["reg2_summary"]["B14_C104"]
    d1 = conf["disc1_pricing_ablation"]["B14_C104"]
    d2 = conf["disc2_single_vs_dual"]["B14_C104"]
    fa = conf["b14_full_ablations"]
    ra = conf["b14_rcpt_ablations_matched_unit"]

    # Strictly unconfounded paired families at B14_C104
    entries = [
        # Pricing & Dual (Same Full MoE weights)
        ("vs Pre-Committed Rule (Sparse)",       r2["tests"]["vs_precommitted_rule"]),
        ("vs MoE Greedy (Full, No Price)",       d1["tests_FullBell_minus_x"]["Greedy0_Full"]),
        ("vs MoE FixedPrice 1P (Full)",          d1["tests_FullBell_minus_x"]["FixedPrice_Full"]),
        ("vs MoE FixedPrice 2P (Full)",          d1["tests_FullBell_minus_x"]["FixedPrice2P_Full"]),
        ("vs MoE Credit-Only DP (Full)",         d1["tests_FullBell_minus_x"]["CreditOnly_Full"]),
        ("vs MoE Single-Only OwnDP (Full)",      d2["tests_DualFull_minus_x"]["SingleOnly_OwnBell_Full"]),
        # Controlled Full-MoE Architecture & FL (ALL sparse_gate=False!)
        ("Full MoE vs Dense Param",              fa["Dense_Param"]["MoEFull_minus_x_out"]),
        ("Full MoE vs Dense Compute",            fa["Dense_Compute"]["MoEFull_minus_x_out"]),
        ("Full MoE vs Logistic",                 fa["Logistic"]["MoEFull_minus_x_out"]),
        ("Full MoE vs FL Local-Private",         fa["FL_LocalPriv"]["MoEFull_minus_x_out"]),
        ("Full MoE vs FL Head Fine-Tune",        fa["FL_HeadFT"]["MoEFull_minus_x_out"]),
        ("Full MoE vs FL Std FedAvg (n.s.)",     fa["FL_StdFedAvg"]["MoEFull_minus_x_out"]),
        ("Full MoE vs Dual IndepProd",           fa["Dual_IndepProd"]["MoEFull_minus_x_out"]),
        ("Full MoE vs Dual Direct",              fa["Dual_Direct"]["MoEFull_minus_x_out"]),
        # Isolated Gate & Matched-Unit Receipts (ALL sparse_gate=True)
        ("Sparse Gate vs Full MoE",              r2["tests"]["Sparse_vs_Full"]),
        ("Ack1 (u=25) vs 0-bit NoRcpt (u=24)",   ra["Rcpt_None0_u24"]["Ack1u25_minus_x_out"]),
        ("Ack1 (u=25) vs 2-bit Status (u=26)",   ra["Rcpt_Status2_u26"]["Ack1u25_minus_x_out"]),
        ("Ack1 (u=25) vs 2-bit Quality (u=26)",  ra["Rcpt_Quality2_u26"]["Ack1u25_minus_x_out"]),
    ]
    y_pos = np.arange(len(entries))[::-1]
    means = [e[1]["mean"] for e in entries]
    lo_err = [e[1]["mean"] - e[1]["ci95"][0] for e in entries]
    hi_err = [e[1]["ci95"][1] - e[1]["mean"] for e in entries]
    cols = ["#1f77b4" if e[1].get("p_holm", e[1]["p_perm"]) < 0.05 and e[1]["mean"] < 0 else "#7f7f7f" for e in entries]

    ax1.axvline(0.0, color="black", linewidth=1.0)
    # Subtle separators between the 3 controlled families
    ax1.axhline(len(entries) - 6.5, color="#bbbbbb", linestyle=":", linewidth=0.9)
    ax1.axhline(len(entries) - 14.5, color="#bbbbbb", linestyle=":", linewidth=0.9)
    ax1.errorbar(means, y_pos, xerr=[lo_err, hi_err], fmt="none", ecolor="#333333", elinewidth=1.1, capsize=2.6)
    for y, m, c in zip(y_pos, means, cols):
        ax1.plot(m, y, "o", color=c, markersize=4.6)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([e[0] for e in entries], fontsize=7.2)
    ax1.set_xlabel("Paired Outage Diff: Proposed - Baseline (pp; <0 Better; Blue: $p_{\\mathrm{Holm}}<0.05$)")
    ax1.set_title("(a) Strictly Controlled Paired Ablations (B=14, C=104, 32 Unseen)")

    # Panel (b): Exact Hook-Verified Compute vs Outage Trade-Off at B14_C104
    pts_b = [
        ("BudgetPhysMoE\n(Sparse)", r2["methods"]["MoE_Sparse_Bell"]["active_macs_feas"], r2["methods"]["MoE_Sparse_Bell"]["outage_pct"], "#1f77b4", "o", 95, (7, 4)),
        ("BudgetPhysMoE\n(Full)",   r2["methods"]["MoE_Full_Bell"]["active_macs_feas"],   r2["methods"]["MoE_Full_Bell"]["outage_pct"],   "#17becf", "s", 65, (7, 4)),
        ("Dense\nCompute",          fa["Dense_Compute"]["active_macs_feas"],              fa["Dense_Compute"]["outage_pct"],              "#9467bd", "^", 65, (7, 4)),
        ("Dense\nParam",            fa["Dense_Param"]["active_macs_feas"],                fa["Dense_Param"]["outage_pct"],                "#2ca02c", "v", 65, (-12, 8)),
        ("Logistic",                fa["Logistic"]["active_macs_feas"],                   fa["Logistic"]["outage_pct"],                   "#8c564b", "D", 55, (7, -2)),
    ]
    for lbl, mx, oy, col, mk, sz, off in pts_b:
        ax2.scatter([mx], [oy], color=col, marker=mk, s=sz, zorder=4)
        ax2.annotate(lbl, (mx, oy), textcoords="offset points", xytext=off, fontsize=7.6)
    ax2.set_xlabel("Hook-Verified Active MACs per Actionable TRP-Slot")
    ax2.set_ylabel("Network Active-UE Outage (%) at $B=14, C=104$")
    ax2.set_title("(b) Exact Compute-Accuracy Frontier (Lower-Left Is Better)")
    ax2.set_xlim(0, 7600)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig3_controlled_ablations_and_compute.{ext}", bbox_inches="tight")
    plt.close(fig)


def main():
    conf = json.loads((RES_DIR / "confirmation_results_v12.json").read_text(encoding="utf-8"))
    make_fig1(conf)
    make_fig2(conf)
    make_fig3(conf)
    print(f"Generated 3 V12 IEEE WCL core figures (PDF + PNG) in {FIG_DIR}")


if __name__ == "__main__":
    main()
