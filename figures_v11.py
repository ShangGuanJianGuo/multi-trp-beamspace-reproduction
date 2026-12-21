"""Generate IEEE WCL Publication-Grade Core Figures for V11-WCL from Frozen Confirmation Results."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_V11 = Path(__file__).resolve().parent
RES_DIR = ROOT_V11 / "results"
FIG_DIR = RES_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "figure.dpi": 200,
})


def make_fig1(conf: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1))

    # Panel (a): Regime I Realized Control Bits vs Outage (%)
    r1 = conf["reg1_curves"]
    styles = [
        ("Rule_Single_1b",    "Single-CB 1-bit Rule",       "s--", "#7f7f7f", 1.6),
        ("Rule_Adapt_1b",     "Adaptive CB 1-bit Rule",     "^--", "#d62728", 1.7),
        ("Rule_TunedDual_1b", "Tuned-Dual 1-bit Rule",      "v--", "#ff7f0e", 1.7),
        ("Logistic",          "Logistic + Same Pricing",    "d:",  "#8c564b", 1.5),
        ("Dense_Compute",     "Compute-Matched Dense",      "p:",  "#9467bd", 1.5),
        ("Dense_Param",       "Param-Matched Dense",        "h:",  "#2ca02c", 1.5),
        ("MoE_Full",          "BudgetPhysMoE (Full-Comp)",  "o-.", "#17becf", 1.7),
        ("MoE_Sparse",        "BudgetPhysMoE (Sparse)",     "o-",  "#1f77b4", 2.3),
    ]
    for key, lbl, fmt, col, lw in styles:
        pts = sorted(r1[key], key=lambda x: x["bits"])
        xs = [p["bits"] for p in pts if p["bits"] >= 2.0]
        ys = [p["outage_pct"] for p in pts if p["bits"] >= 2.0]
        ax1.plot(xs, ys, fmt, color=col, linewidth=lw, markersize=4.8, label=lbl)
    ax1.axhline(conf["local_opt_outage_pct"], color="black", linestyle=":", linewidth=1.1, label=f"Local_Opt ({conf['local_opt_outage_pct']:.2f}%)")
    ax1.set_xlabel("Realized Control Overhead (bit/TRP/slot, incl. 1-bit receipt)")
    ax1.set_ylabel("Network Active-UE Outage (%)")
    ax1.set_title("(a) Regime I: Realized Bits vs. Outage (32 Unseen Layouts)")
    ax1.set_xlim(2.5, 16.5)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, ncol=1)

    # Panel (b): Regime II Per-TRP Token Bucket Refill Rate B in {8, 14, 20, 26}, C=104
    r2 = conf["reg2_summary"]
    Bs = [8, 14, 20, 26]
    series = [
        ("Rule_Single_378",  "Rule Single (thr=0.38)", "s--", "#7f7f7f"),
        ("Rule_Adapt_010",   "Rule Adapt (thr=0.10)",  "^--", "#d62728"),
        ("Rule_Res2_010",    "Rule Reserve-2 (thr=0.10)", "v--", "#ff7f0e"),
        ("MoE_Greedy0",      "MoE Greedy (No Bellman)", "x:",  "#8c564b"),
        ("MoE_Sparse_Bell",  "BudgetPhysMoE + Bellman", "o-",  "#1f77b4"),
    ]
    for key, lbl, fmt, col in series:
        ys = [r2[f"B{b}_C104"]["methods"][key]["outage_pct"] for b in Bs]
        lw = 2.3 if key == "MoE_Sparse_Bell" else 1.6
        ax2.plot(Bs, ys, fmt, color=col, linewidth=lw, markersize=5.5, label=lbl)
    ax2.set_xticks(Bs)
    ax2.set_xlabel("Per-TRP Control Refill Rate $B$ (bit/slot, Bucket $C=104$)")
    ax2.set_ylabel("Network Active-UE Outage (%)")
    ax2.set_title("(b) Regime II: Per-TRP Token-Bucket Policer (32 Unseen)")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig1_realized_bits_and_policer.{ext}", bbox_inches="tight")
    plt.close(fig)


def make_fig2(conf: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1))

    # Panel (a): Stratified Outage Reduction (Local_Opt - Policy) across Interference / Concentration / Correlation
    st = conf["strata_summary"]
    keys = ["ishare_low", "ishare_mid", "ishare_hi", "conc_low", "conc_hi", "rho_low", "rho_hi", "low_interf_weak"]
    labels = ["I-Share\nLow", "I-Share\nMid", "I-Share\nHigh", "T2-Share\nLow", "T2-Share\nHigh", "Corr $\\rho$\nLow", "Corr $\\rho$\nHigh", "Low-I\nWeak"]
    x = np.arange(len(keys))
    w = 0.26
    g_rs = [st[k]["local"]["outage_pct"] - st[k]["rule_s"]["outage_pct"] for k in keys]
    g_r2 = [st[k]["local"]["outage_pct"] - st[k]["rule_r2"]["outage_pct"] for k in keys]
    g_m  = [st[k]["local"]["outage_pct"] - st[k]["moe_sp"]["outage_pct"] for k in keys]
    ax1.bar(x - w, g_rs, width=w, color="#7f7f7f", label="Rule Single")
    ax1.bar(x,     g_r2, width=w, color="#ff7f0e", label="Rule Reserve-2")
    ax1.bar(x + w, g_m,  width=w, color="#1f77b4", label="BudgetPhysMoE + Bellman")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.6)
    ax1.set_ylim(0.0, 6.85)
    ax1.set_ylabel("Target-UE Outage Reduction vs. Local_Opt (pp)")
    ax1.set_title("(a) Applicability Across Interference & Mobility Strata")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94, ncol=2, fontsize=7.5)

    # Panel (b): Dynamic Two-Shock Post-25-Slot Cumulative Outage Comparison (16 Unseen Layouts)
    ds = conf["dynamic_summary"]
    tags = ["MoE_Stationary", "MoE_PerReceipt", "MoE_PerSlot", "Rule_PerSlot"]
    tlbls = ["MoE\nStationary", "MoE\nPer-Receipt", "MoE\nPer-Slot (Ours)", "Rule\nPer-Slot"]
    s1_vals = [ds[t]["shock1_congestion"]["post25_out_pct"] for t in tags]
    s2_vals = [ds[t]["shock2_guard"]["post25_out_pct"] for t in tags]
    s1_rec  = [ds[t]["shock1_congestion"]["recovered_layouts"] for t in tags]
    s2_rec  = [ds[t]["shock2_guard"]["recovered_layouts"] for t in tags]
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
    ax2.set_title("(b) Two-Shock Adaptation (Labels: Recovered / 16 Unseen)")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.5)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig2_strata_and_dynamic_shocks.{ext}", bbox_inches="tight")
    plt.close(fig)


def make_fig3(conf: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.3))

    # Panel (a): Paired Outage Difference (MoE_Sparse_Bell - Baseline) at B14_C104 with 95% CIs
    r2 = conf["reg2_summary"]["B14_C104"]
    ab = conf["b14_ablations"]
    pre_r = r2["precommitted_rule"]
    entries = [
        (f"Pre-Committed Rule ({pre_r})", r2["tests"]["vs_precommitted_rule"]),
        ("MoE Greedy (No Bellman)",       r2["tests"]["vs_MoE_Greedy0"]),
        ("MoE Full-Compute (No Gate)",    r2["tests"]["vs_MoE_Full"]),
        ("Dense Param-Matched",           ab["Dense_Param"]["moe_minus_x_out"]),
        ("Dense Compute-Matched",         ab["Dense_Compute"]["moe_minus_x_out"]),
        ("Logistic + Same Bellman",       ab["Logistic"]["moe_minus_x_out"]),
        ("FL Local-Private (No FL)",      ab["FL_LocalPriv"]["moe_minus_x_out"]),
        ("FL Standard FedAvg",            ab["FL_StdFedAvg"]["moe_minus_x_out"]),
        ("FL Neural FedPer",              ab["FL_NeuralFedPer"]["moe_minus_x_out"]),
        ("Dual Indep-Prod (psi=0)",       ab["Dual_IndepProd"]["moe_minus_x_out"]),
        ("Dual Direct Residual",          ab["Dual_Direct"]["moe_minus_x_out"]),
        ("0-bit No Receipt",              ab["Rcpt_None0"]["moe_minus_x_out"]),
        ("2-bit Status Receipt",          ab["Rcpt_Status2"]["moe_minus_x_out"]),
        ("2-bit Quality Receipt",         ab["Rcpt_Quality2"]["moe_minus_x_out"]),
    ]
    y_pos = np.arange(len(entries))[::-1]
    means = [e[1]["mean"] for e in entries]
    lo_err = [e[1]["mean"] - e[1]["ci95"][0] for e in entries]
    hi_err = [e[1]["ci95"][1] - e[1]["mean"] for e in entries]
    cols = ["#1f77b4" if e[1]["ci95"][1] < 0 else ("#2ca02c" if abs(e[1]["mean"]) < 0.01 else "#7f7f7f") for e in entries]
    ax1.axvline(0.0, color="black", linewidth=1.0)
    ax1.errorbar(means, y_pos, xerr=[lo_err, hi_err], fmt="o", color="#1f77b4", ecolor="#333333", elinewidth=1.2, capsize=3, markersize=4.5)
    for y, m, c in zip(y_pos, means, cols):
        ax1.plot(m, y, "o", color=c, markersize=5.0)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([e[0] for e in entries], fontsize=7.6)
    ax1.set_xlabel("Paired Outage Difference: MoE_Sparse - Baseline (pp, <0 = MoE Better)")
    ax1.set_title("(a) Paired Component, FL & Receipt Ablations (B=14, 32 Unseen)")

    # Panel (b): Compute vs Outage Scatter at B14_C104 (Active Feasible-Slot MACs vs Outage %)
    pts_b = [
        ("BudgetPhysMoE\n(Sparse)", r2["methods"]["MoE_Sparse_Bell"]["active_macs_feas"], r2["methods"]["MoE_Sparse_Bell"]["outage_pct"], "#1f77b4", "o", 95),
        ("BudgetPhysMoE\n(Full)",   r2["methods"]["MoE_Full_Bell"]["active_macs_feas"],   r2["methods"]["MoE_Full_Bell"]["outage_pct"],   "#17becf", "s", 65),
        ("Dense\nCompute",          ab["Dense_Compute"]["active_macs_feas"],              ab["Dense_Compute"]["outage_pct"],              "#9467bd", "^", 65),
        ("Dense\nParam",            ab["Dense_Param"]["active_macs_feas"],                ab["Dense_Param"]["outage_pct"],                "#2ca02c", "v", 65),
        ("Logistic",                ab["Logistic"]["active_macs_feas"],                   ab["Logistic"]["outage_pct"],                   "#8c564b", "D", 55),
    ]
    for lbl, mx, oy, col, mk, sz in pts_b:
        ax2.scatter([mx], [oy], color=col, marker=mk, s=sz, zorder=4)
        ax2.annotate(lbl, (mx, oy), textcoords="offset points", xytext=(6, 4), fontsize=7.8)
    ax2.set_xlabel("Mean Active Inference MACs per Actionable TRP-Slot")
    ax2.set_ylabel("Network Active-UE Outage (%) at $B=14, C=104$")
    ax2.set_title("(b) Compute-Accuracy Trade-Off (Lower-Left Is Better)")
    ax2.set_xlim(0, 7950)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig3_ablations_and_compute.{ext}", bbox_inches="tight")
    plt.close(fig)


def main():
    conf = json.loads((RES_DIR / "confirmation_results_v11.json").read_text(encoding="utf-8"))
    make_fig1(conf)
    make_fig2(conf)
    make_fig3(conf)
    print(f"Generated 3 IEEE WCL core figures (PDF + PNG) in {FIG_DIR}")


if __name__ == "__main__":
    main()
