import json, os, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

# Clean IEEE-style publication settings
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 7.8,
    "axes.linewidth": 0.9,
    "grid.linewidth": 0.5,
    "grid.alpha": 0.35,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

base = r"C:\Users\ADMIN\Desktop\MoE+FL\rank_admission_covariance\beamspace_type2\network_scale"
out_dir = os.path.join(base, "figures")
os.makedirs(out_dir, exist_ok=True)

res = json.load(open(os.path.join(base, "results", "8x12.json"), encoding="utf-8"))
wins = [json.load(open(fp, encoding="utf-8")) for fp in sorted(glob.glob(os.path.join(base, "windows", "8x12", "*.json")))]
assert len(wins) == 96

def get_ref_arrays(idx, sub_wins=wins):
    w = np.array([x["controls"][idx][x["weak"]] for x in sub_wins])
    n = np.array([float(np.mean(x["controls"][idx])) for x in sub_wins])
    return w, n

def get_method_arrays(m_key, sub_wins=wins):
    w = np.array([x["methods"][m_key]["rate"][x["weak"]] for x in sub_wins])
    n = np.array([float(np.mean(x["methods"][m_key]["rate"])) for x in sub_wins])
    p = np.array([bool(x["methods"][m_key].get("passed", x["methods"][m_key].get("protected", False))) for x in sub_wins])
    return w, n, p

def q25_mean(arr):
    s = np.sort(arr)
    k = max(1, len(s) // 4)
    return float(np.mean(s[:k]))

# =========================================================================
# FIGURE 1: 1x2 Main Overview (a) Pareto Tradeoff  (b) Per-Deployment Weak SE
# =========================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.1), gridspec_kw={"width_ratios": [1.08, 1.12]})
fig.subplots_adjust(wspace=0.25, left=0.055, right=0.985, top=0.88, bottom=0.13)

# --- Panel (a): Network Mean SE vs Weak-UE Mean SE (color = Pass Rate) ---
ref_h8_w, ref_h8_n = get_ref_arrays(2)
ref_h4_w, ref_h4_n = get_ref_arrays(0)

# Role-aware guard sweep dashed frontier
sweep_keys = ["role_low", "role_med", "role_strong", "role_extra"]
sweep_x = [res["summary"][k]["net_se"] for k in sweep_keys]
sweep_y = [res["summary"][k]["weak_se"] for k in sweep_keys]
ax1.plot(sweep_x, sweep_y, "--", color="#64748b", lw=1.4, zorder=2)
ax1.text(3.045, 2.13, "Role-aware\nguard sweep", fontsize=7.2, color="#475569", style="italic", rotation=-32, ha="center")

cmap = plt.cm.viridis
norm = plt.Normalize(vmin=32, vmax=80)

# Reference baselines (zero overlap)
ax1.scatter([ref_h8_n.mean()], [ref_h8_w.mean()], marker="X", s=110, color="#6b7280", edgecolor="black", lw=0.8, zorder=5)
ax1.annotate(f"Ref (8-hist sparse)\n({ref_h8_n.mean():.2f}, {ref_h8_w.mean():.2f})",
             xy=(ref_h8_n.mean(), ref_h8_w.mean()), xytext=(-8, -28), textcoords="offset points",
             fontsize=7.6, color="#374151", fontweight="bold",
             arrowprops=dict(arrowstyle="-", color="#9ca3af", lw=0.6))

ax1.scatter([ref_h4_n.mean()], [ref_h4_w.mean()], marker="X", s=95, color="#9ca3af", edgecolor="black", lw=0.8, zorder=5)
ax1.annotate(f"Ref (4-hist sparse)\n({ref_h4_n.mean():.2f}, {ref_h4_w.mean():.2f})",
             xy=(ref_h4_n.mean(), ref_h4_w.mean()), xytext=(18, -14), textcoords="offset points",
             fontsize=7.4, color="#4b5563",
             arrowprops=dict(arrowstyle="-", color="#9ca3af", lw=0.6))

# Physical points (cleanly separated labels)
pts = [
    ("role_low", "Role-Low\n(35.4% pass)", "o", (-78, -6), "normal"),
    ("role_med", "Role-Med\n(59.4%)", "o", (-74, -8), "normal"),
    ("role_strong", "D: Role-Strong\n(65.6% pass)", "o", (-98, -16), "bold"),
    ("role_extra", "Role-Extra (67.7%)", "o", (-62, -22), "normal"),
    ("energy_strong", "A / B: Energy & Wtd.\n(67.7–68.8% pass)", "s", (12, 4), "normal"),
    ("E", "E / E-full (Interf.-Aware)\n(77.1% pass, 74/96)", "*", (-52, 24), "bold"),
]

# Also plot B and Efull subtly underneath so all points are truthfully shown
for extra_k, extra_mk, extra_sz in [("B", "^", 75), ("Efull", "*", 175)]:
    ex, ey = res["summary"][extra_k]["net_se"], res["summary"][extra_k]["weak_se"]
    ep = res["summary"][extra_k]["n_pass"] / 96.0 * 100.0
    ax1.scatter([ex], [ey], c=[ep], cmap=cmap, norm=norm, marker=extra_mk, s=extra_sz, edgecolor="#1f2937", linewidth=0.8, alpha=0.85, zorder=5)

for k, lbl, mk, offset, fw in pts:
    x, y = res["summary"][k]["net_se"], res["summary"][k]["weak_se"]
    pr = res["summary"][k]["n_pass"] / 96.0 * 100.0
    sz = 240 if mk == "*" else 95
    ec = "#111827" if mk == "*" else "#1f2937"
    lw = 1.2 if mk == "*" else 0.9
    sc = ax1.scatter([x], [y], c=[pr], cmap=cmap, norm=norm, marker=mk, s=sz, edgecolor=ec, linewidth=lw, zorder=6)
    ax1.annotate(lbl, xy=(x, y), xytext=offset, textcoords="offset points",
                 fontsize=7.6, fontweight=fw, color="#111827",
                 arrowprops=dict(arrowstyle="-", color="#64748b", lw=0.7))

# Physics direct selector (red warning diamond)
ps_x = res["summary"]["physics_selector"]["net_se"]
ps_y = res["summary"]["physics_selector"]["weak_se"]
ps_p = res["summary"]["physics_selector"]["n_pass"] / 96.0 * 100.0
ax1.scatter([ps_x], [ps_y], marker="D", s=105, color="#dc2626", edgecolor="black", lw=1.0, zorder=7)
ax1.annotate(f"Physics Direct Selector\n(Only {ps_p:.1f}% pass: 40 mis-admits)",
             xy=(ps_x, ps_y), xytext=(-148, 16), textcoords="offset points",
             fontsize=7.6, color="#b91c1c", fontweight="bold",
             arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.0))

# Big curved arrow from Ref(h8) to E/Efull + clean callout box in open left-middle space
ax1.annotate("", xy=(res["summary"]["E"]["net_se"] - 0.035, res["summary"]["E"]["weak_se"] - 0.04),
             xytext=(ref_h8_n.mean() + 0.03, ref_h8_w.mean() + 0.06),
             arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.8, connectionstyle="arc3,rad=-0.12"))
ax1.text(2.535, 1.56, "+151% Weak-UE SE\n+27% Network SE\n(Same 296 kb/win)",
         fontsize=7.9, fontweight="bold", color="#0f766e",
         bbox=dict(boxstyle="round,pad=0.32", facecolor="#f0fdfa", edgecolor="#0f766e", alpha=0.95))

cbar = fig.colorbar(sc, ax=ax1, pad=0.02, fraction=0.045)
cbar.set_label("Joint Protection Pass Rate (%)", fontsize=8.5)

ax1.set_xlim(2.50, 3.52)
ax1.set_ylim(0.72, 2.96)
ax1.set_xlabel("Network Mean Effective SE (bit/s/Hz)")
ax1.set_ylabel("Weak-UE Mean Effective SE (bit/s/Hz)")
ax1.set_title("(a) 8×12 Physical-Layer SE Trade-off (96 Windows)")
ax1.grid(True, linestyle=":")

# --- Panel (b): Per-Deployment + Overall Weak-UE SE (Mean + Bottom-25% Nested Bar) ---
groups = [
    ("regular_central", "Regular\nCentral\n(n=32)"),
    ("regular_uniform", "Regular\nUniform\n(n=32)"),
    ("shift_uniform", "Shift\nUniform\n(n=32)"),
    ("overall", "Overall\n8×12\n(n=96)"),
]

bar_methods = [
    ("ref", "Ref (8-hist sparse)", "#cbd5e1", "#64748b"),
    ("energy_strong", "A (Energy)", "#93c5fd", "#2563eb"),
    ("role_strong", "D (Role-Aware)", "#fcd34d", "#d97706"),
    ("Efull", "E-full (Interf.-Aware)", "#6ee7b7", "#047857"),
]

x_pos = np.arange(len(groups))
width = 0.20

for bi, (mkey, mlbl, c_mean, c_q25) in enumerate(bar_methods):
    means, q25s, pass_strs = [], [], []
    for gkey, _ in groups:
        sub = wins if gkey == "overall" else [w for w in wins if w["group"] == gkey]
        if mkey == "ref":
            w_arr, _ = get_ref_arrays(2, sub)
            means.append(float(np.mean(w_arr)))
            q25s.append(q25_mean(w_arr))
            pass_strs.append("")
        else:
            w_arr, _, p_arr = get_method_arrays(mkey, sub)
            means.append(float(np.mean(w_arr)))
            q25s.append(q25_mean(w_arr))
            pass_strs.append(f"{int(p_arr.sum())}/{len(sub)}")

    offs = x_pos + (bi - 1.5) * width
    ax2.bar(offs, means, width=width * 0.90, color=c_mean, edgecolor="#1f2937", lw=0.7, label=mlbl, zorder=3)
    ax2.bar(offs, q25s, width=width * 0.90, color=c_q25, edgecolor="#1f2937", lw=0.7, hatch="///", alpha=0.92, zorder=4)

    for xi, mv, qv, ps_txt in zip(offs, means, q25s, pass_strs):
        ax2.text(xi, mv + 0.04, f"{mv:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#111827")
        if ps_txt:
            ax2.text(xi, mv + 0.20, ps_txt, ha="center", va="bottom", fontsize=6.0, color="#475569")

# Clean annotations well below the top legend!
ax2.annotate("3.9× vs Ref\n(32/32 pass)", xy=(0 + 1.5 * width, 3.40), xytext=(4, 14),
             textcoords="offset points", ha="center", fontsize=7.5, fontweight="bold", color="#047857",
             arrowprops=dict(arrowstyle="->", color="#047857", lw=0.9))
ax2.annotate("2.5× Mean\n3.5× Tail", xy=(3 + 1.5 * width, 2.75), xytext=(-6, 22),
             textcoords="offset points", ha="center", fontsize=7.5, fontweight="bold", color="#047857",
             arrowprops=dict(arrowstyle="->", color="#047857", lw=0.9))

ax2.set_xticks(x_pos)
ax2.set_xticklabels([g[1] for g in groups])
ax2.set_ylim(0, 4.30)
ax2.set_ylabel("Weak-UE Effective SE (bit/s/Hz)")
ax2.set_title("(b) Weak-UE Mean SE (Full) & Bottom-25% Tail (Hatched)")
ax2.grid(True, axis="y", linestyle=":")

handles, labels = ax2.get_legend_handles_labels()
handles.append(Patch(facecolor="#e2e8f0", edgecolor="#1f2937", hatch="///", label="Hatched = Bottom-25% Mean"))
ax2.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.64, 0.99), frameon=True, framealpha=0.95, fontsize=7.1, ncol=2, columnspacing=0.8)

fig.suptitle("Largest-Scale (8-TRP × 12-UE, 24 Streams) Physical-Layer Performance Before MoE",
             fontsize=12, fontweight="bold", y=0.97)

fig1_png = os.path.join(out_dir, "fig_8x12_phy_weak_se_overview.png")
fig1_pdf = os.path.join(out_dir, "fig_8x12_phy_weak_se_overview.pdf")
fig.savefig(fig1_png, dpi=300)
fig.savefig(fig1_pdf)
plt.close(fig)

# =========================================================================
# FIGURE 2: 1x2 Distribution & Per-Window Gain (a) ECDF  (b) Gain & Pass/Fail
# =========================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.0), gridspec_kw={"width_ratios": [1.0, 1.18]})
fig.subplots_adjust(wspace=0.24, left=0.055, right=0.985, top=0.88, bottom=0.14)

# --- Panel (a): ECDF of Weak-UE SE across all 96 windows ---
ecdf_items = [
    ("ref2", "Ref (8-hist sparse, mean 0.98)", "#6b7280", "--", 1.8),
    ("role_extra", "Role-Extra (mean 1.60, 68% pass)", "#94a3b8", "-.", 1.5),
    ("role_strong", "D: Role-Strong (mean 1.96, 66% pass)", "#d97706", "-", 1.9),
    ("energy_strong", "A: Energy-Strong (mean 2.11, 68% pass)", "#2563eb", "-", 1.9),
    ("Efull", "E-full: Interf.-Aware (mean 2.43, 77% pass)", "#059669", "-", 2.4),
    ("role_low", "Role-Low (mean 2.53, only 35% pass)", "#dc2626", ":", 1.8),
]

y_grid = np.arange(1, 97) / 96.0
for key, lbl, col, ls, lw in ecdf_items:
    if key == "ref2":
        arr, _ = get_ref_arrays(2)
    else:
        arr, _, _ = get_method_arrays(key)
    ax1.plot(np.sort(arr), y_grid, linestyle=ls, color=col, lw=lw, label=lbl)

ax1.axhline(0.25, color="#475569", linestyle="--", lw=0.8, alpha=0.7)
ax1.axhline(0.50, color="#475569", linestyle="--", lw=0.8, alpha=0.7)
# Place 25th percentile label cleanly in open upper-left/mid-left area (no overlap with legend!)
ax1.text(0.08, 0.268, "25th Pct.\n(Edge)", fontsize=7.4, color="#334155", ha="left", va="bottom",
         bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.8))
ax1.text(4.92, 0.515, "50th Percentile (Median)", fontsize=7.5, color="#334155", ha="right")

ref_p50 = np.median(get_ref_arrays(2)[0])
ef_p50 = np.median(get_method_arrays("Efull")[0])
ax1.annotate("", xy=(ef_p50, 0.50), xytext=(ref_p50, 0.50),
             arrowprops=dict(arrowstyle="->", color="#059669", lw=1.8))
ax1.text((ref_p50 + ef_p50) / 2, 0.535, f"+{ef_p50 - ref_p50:.2f}\n(3.8× median)",
         ha="center", fontsize=7.8, fontweight="bold", color="#047857")

ax1.set_xlim(0, 5.0)
ax1.set_ylim(0, 1.02)
ax1.set_xlabel("Weak-UE Effective SE (bit/s/Hz)")
ax1.set_ylabel("Empirical CDF (96 Independent Windows)")
ax1.set_title("(a) Weak-UE Effective SE Distribution (ECDF)")
ax1.grid(True, linestyle=":")
ax1.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=7.4)

# --- Panel (b): Per-Window Weak-UE SE Gain (SE - Ref) Split by Pass vs Fail ---
gain_methods = [
    ("role_extra", "Role-\nExtra"),
    ("role_strong", "D\n(Role-Str.)"),
    ("energy_strong", "A\n(Energy)"),
    ("role_med", "Role-\nMed"),
    ("Efull", "E-full\n(Interf.)"),
    ("E", "E\n(Interf.)"),
    ("role_low", "Role-\nLow"),
    ("physics_selector", "Physics\nDirect"),
]

ref_base, _ = get_ref_arrays(2)
rng = np.random.default_rng(42)

ps_w_list, ps_p_list = [], []
for w in wins:
    seed_str = str(w["seed"])
    dec = res["decisions"][seed_str]["physics_selector"]
    act = dec if isinstance(dec, str) else dec.get("action", dec.get("arm"))
    obj = w["methods"][act]
    ps_w_list.append(obj["rate"][w["weak"]])
    ps_p_list.append(bool(obj.get("passed", obj.get("protected", False))))
ps_w_arr = np.array(ps_w_list)
ps_p_arr = np.array(ps_p_list)

positions = np.arange(len(gain_methods))
ax2.axhline(0, color="#111827", lw=0.9, linestyle="-", alpha=0.6)

for idx, (mkey, mlbl) in enumerate(gain_methods):
    if mkey == "physics_selector":
        w_arr, p_arr = ps_w_arr, ps_p_arr
    else:
        w_arr, _, p_arr = get_method_arrays(mkey)
    gains = w_arr - ref_base

    ax2.boxplot([gains], positions=[idx], widths=0.45, patch_artist=True, showfliers=False,
                boxprops=dict(facecolor="#f1f5f9", edgecolor="#64748b", lw=0.9),
                medianprops=dict(color="#0f172a", lw=1.6),
                whiskerprops=dict(color="#64748b", lw=0.9),
                capprops=dict(color="#64748b", lw=0.9))

    jitter = rng.uniform(-0.17, 0.17, size=len(gains))
    ax2.scatter(idx + jitter[p_arr], gains[p_arr], s=14, color="#10b981", alpha=0.65, edgecolors="none", zorder=4)
    ax2.scatter(idx + jitter[~p_arr], gains[~p_arr], s=18, color="#ef4444", marker="x", alpha=0.80, lw=0.9, zorder=5)

    mg = float(np.mean(gains))
    pr = int(p_arr.sum())
    col_t = "#047857" if mkey in ("E", "Efull") else ("#b91c1c" if pr < 50 else "#1e293b")
    ax2.text(idx, 3.62, f"+{mg:.2f}\n({pr}/96)", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=col_t)

ax2.set_xticks(positions)
ax2.set_xticklabels([g[1] for g in gain_methods])
ax2.set_ylim(-1.22, 4.18)
ax2.set_ylabel("Per-Window Weak-UE SE Gain vs. Ref (bit/s/Hz)")
ax2.set_title("(b) Per-Window Weak-UE SE Gain & Protection Outcome")
ax2.grid(True, axis="y", linestyle=":")

legend_elems = [
    Line2D([0], [0], marker="o", color="w", label="Joint Protection Passed", markerfacecolor="#10b981", markersize=6),
    Line2D([0], [0], marker="x", color="#ef4444", label="Protection Violated (Failed)", linestyle="None", markersize=6, markeredgewidth=1.2),
    Patch(facecolor="#f1f5f9", edgecolor="#64748b", label="IQR Box & Median"),
]
ax2.legend(handles=legend_elems, loc="lower center", frameon=True, framealpha=0.95, fontsize=7.3, ncol=3, columnspacing=0.8)

fig.suptitle("8×12 Weak-UE SE Distribution & Window-Level Protection Diagnostics Before MoE",
             fontsize=12, fontweight="bold", y=0.97)

fig2_png = os.path.join(out_dir, "fig_8x12_phy_weak_se_ecdf.png")
fig2_pdf = os.path.join(out_dir, "fig_8x12_phy_weak_se_ecdf.pdf")
fig.savefig(fig2_png, dpi=300)
fig.savefig(fig2_pdf)
plt.close(fig)

print(f"Ref P50={ref_p50:.4f}, Efull P50={ef_p50:.4f}, ratio={ef_p50/ref_p50:.2f}x")
