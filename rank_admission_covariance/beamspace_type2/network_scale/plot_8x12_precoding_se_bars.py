import json, os, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "legend.fontsize": 9.0,
    "axes.linewidth": 1.0,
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

# Reference baseline (h8_sparse)
ref_w = np.array([w["controls"][2][w["weak"]] for w in wins])
ref_n = np.array([float(np.mean(w["controls"][2])) for w in wins])
ref_q25 = float(np.mean(np.sort(ref_w)[:len(ref_w)//4]))
ref_w_mean = float(ref_w.mean())
ref_n_mean = float(ref_n.mean())

# 6 precoding versions ordered cleanly by Weak-UE Mean SE
versions = [
    ("ref",           "Dual-TRP RZF\n(Baseline)",        ref_w_mean, ref_q25, ref_n_mean),
    ("role_extra",    "BS-WMMSE\n(Extra-Guard)",         res["summary"]["role_extra"]["weak_se"],    res["summary"]["role_extra"]["weak_bottom_quartile"],    res["summary"]["role_extra"]["net_se"]),
    ("role_strong",   "BS-WMMSE\n(Role-Aware D)",        res["summary"]["role_strong"]["weak_se"],   res["summary"]["role_strong"]["weak_bottom_quartile"],   res["summary"]["role_strong"]["net_se"]),
    ("energy_strong", "BS-WMMSE\n(Energy A)",            res["summary"]["energy_strong"]["weak_se"], res["summary"]["energy_strong"]["weak_bottom_quartile"], res["summary"]["energy_strong"]["net_se"]),
    ("role_med",      "BS-WMMSE\n(Role-Med)",            res["summary"]["role_med"]["weak_se"],      res["summary"]["role_med"]["weak_bottom_quartile"],      res["summary"]["role_med"]["net_se"]),
    ("E",             "BS-WMMSE\n(Interf.-Aware E)",     res["summary"]["E"]["weak_se"],             res["summary"]["E"]["weak_bottom_quartile"],             res["summary"]["E"]["net_se"]),
]

x = np.arange(len(versions))
w_bar = 0.25

weak_vals = [v[2] for v in versions]
q25_vals  = [v[3] for v in versions]
net_vals  = [v[4] for v in versions]
labels    = [v[1] for v in versions]

fig, ax = plt.subplots(figsize=(11.2, 5.2))
fig.subplots_adjust(left=0.075, right=0.98, top=0.87, bottom=0.15)

# 3 clean side-by-side SE bars per precoding version
b_q25  = ax.bar(x - w_bar, q25_vals,  width=w_bar * 0.92, color="#1d4ed8", edgecolor="#1e293b", lw=0.8, label="Bottom-25% Weak-UE SE", zorder=3)
b_weak = ax.bar(x,         weak_vals, width=w_bar * 0.92, color="#10b981", edgecolor="#1e293b", lw=0.9, label="Weak-UE Mean SE", zorder=4)
b_net  = ax.bar(x + w_bar, net_vals,  width=w_bar * 0.92, color="#cbd5e1", edgecolor="#475569", lw=0.8, label="Network Mean SE", zorder=3)

# Highlight the best Weak-UE Mean SE bar (Interf.-Aware E) with stronger border
b_weak[-1].set_facecolor("#059669")
b_weak[-1].set_linewidth(1.5)

# Horizontal baseline reference line for Weak-UE Mean SE
ax.axhline(ref_w_mean, color="#047857", linestyle="--", lw=1.1, alpha=0.65, zorder=2)
ax.text(5.38, ref_w_mean + 0.04, f"Baseline Weak-UE SE = {ref_w_mean:.2f}", ha="right", va="bottom",
        fontsize=8.0, color="#065f46", style="italic")

# Value labels on all bars + Percentage Gain badges on Weak-UE Mean SE bars
for i in range(len(versions)):
    # Bottom-25% value
    ax.text(x[i] - w_bar, q25_vals[i] + 0.04, f"{q25_vals[i]:.2f}", ha="center", va="bottom",
            fontsize=8.0, color="#1e3a8a", fontweight="bold")
    # Network Mean value
    ax.text(x[i] + w_bar, net_vals[i] + 0.04, f"{net_vals[i]:.2f}", ha="center", va="bottom",
            fontsize=8.0, color="#475569")

    # Weak-UE Mean SE value + % gain over baseline
    wv = weak_vals[i]
    if i == 0:
        ax.text(x[i], wv + 0.04, f"{wv:.2f}\n(Ref)", ha="center", va="bottom",
                fontsize=8.3, color="#065f46", fontweight="bold")
    else:
        pct = (wv - ref_w_mean) / ref_w_mean * 100.0
        is_best = (i == len(versions) - 1)
        ax.text(x[i], wv + 0.04, f"{wv:.2f}", ha="center", va="bottom",
                fontsize=8.6 if is_best else 8.3, color="#064e3b", fontweight="bold")
        # Percentage improvement pill cleanly above the Weak-UE bar (above Net bar height if close)
        y_pill = max(wv + 0.25, net_vals[i] + 0.26) if i >= 4 else wv + 0.26
        # Wait: let's keep percentage badge directly tied to Weak-UE bar cleanly without colliding with Net bar!
        # Since Weak-UE bar is at x[i] and Net bar is at x[i]+0.25, placing pill at x[i] right above wv+0.24 is clear if not too wide,
        # OR even cleaner: put f"{wv:.2f}\n(+{pct:.1f}%)" in a compact badge right above Weak-UE bar!

# Redraw Weak-UE labels cleanly in one shot so zero overlap with neighboring bars
# Let's clear the temporary texts above? Better: rewrite the loop cleanly below!
plt.close(fig)

# --- Clean Final Pass ---
fig, ax = plt.subplots(figsize=(11.6, 5.4))
fig.subplots_adjust(left=0.072, right=0.985, top=0.86, bottom=0.14)

b_q25  = ax.bar(x - w_bar, q25_vals,  width=w_bar * 0.90, color="#2563eb", edgecolor="#1e293b", lw=0.8, label="Bottom-25% Weak-UE SE", zorder=3)
b_weak = ax.bar(x,         weak_vals, width=w_bar * 0.90, color="#10b981", edgecolor="#064e3b", lw=0.95, label="Weak-UE Mean SE (with % Gain vs. RZF)", zorder=4)
b_net  = ax.bar(x + w_bar, net_vals,  width=w_bar * 0.90, color="#cbd5e1", edgecolor="#475569", lw=0.8, label="Network Mean SE", zorder=3)

b_weak[-1].set_facecolor("#059669")
b_weak[-1].set_linewidth(1.5)

ax.axhline(ref_w_mean, color="#059669", linestyle="--", lw=1.2, alpha=0.70, label=f"RZF Weak-UE Baseline ({ref_w_mean:.2f})", zorder=2)

for i in range(len(versions)):
    # Bottom-25% label
    ax.text(x[i] - w_bar, q25_vals[i] + 0.04, f"{q25_vals[i]:.2f}", ha="center", va="bottom",
            fontsize=8.0, color="#1d4ed8", fontweight="bold")
    # Network Mean label
    net_pct = (net_vals[i] - ref_n_mean) / ref_n_mean * 100.0
    net_lbl = f"{net_vals[i]:.2f}" if i == 0 else f"{net_vals[i]:.2f}\n(+{net_pct:.0f}%)"
    ax.text(x[i] + w_bar, net_vals[i] + 0.04, net_lbl, ha="center", va="bottom",
            fontsize=7.5, color="#475569")

    # Weak-UE Mean SE + % gain
    wv = weak_vals[i]
    if i == 0:
        ax.text(x[i], wv + 0.05, f"{wv:.2f}\n(Base)", ha="center", va="bottom",
                fontsize=8.2, color="#065f46", fontweight="bold")
    else:
        pct = (wv - ref_w_mean) / ref_w_mean * 100.0
        is_best = (i == len(versions) - 1)
        ax.text(x[i], wv + 0.05, f"{wv:.2f}", ha="center", va="bottom",
                fontsize=8.6 if is_best else 8.3, color="#064e3b", fontweight="bold")
        # Put green % gain callout cleanly above the bar group (at y = 3.68 or staggered cleanly) with thin stem to Weak-UE bar!
        ax.annotate(f"+{pct:.1f}%",
                    xy=(x[i], wv + 0.22),
                    xytext=(x[i], 3.74 if is_best else 3.68),
                    ha="center", va="bottom",
                    fontsize=9.2 if is_best else 8.4,
                    fontweight="bold",
                    color="#ffffff" if is_best else "#065f46",
                    bbox=dict(boxstyle="round,pad=0.26",
                              facecolor="#059669" if is_best else "#ecfdf5",
                              edgecolor="#059669", lw=1.2 if is_best else 0.9),
                    arrowprops=dict(arrowstyle="-", color="#10b981", lw=0.8, ls=":"))

ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_xlim(-0.55, 5.55)
ax.set_ylim(0, 4.48)
ax.set_ylabel("Effective Spectral Efficiency, SE (bit/s/Hz)")
ax.set_title("8×12 (24 Streams, 96 Windows) Physical-Layer SE Comparison Across Precoding Versions (Before MoE)", pad=12)
ax.grid(True, axis="y", linestyle=":")
ax.legend(loc="upper left", frameon=True, framealpha=0.95, ncol=2, columnspacing=1.3)

png_path = os.path.join(out_dir, "fig_8x12_precoding_versions_se.png")
pdf_path = os.path.join(out_dir, "fig_8x12_precoding_versions_se.pdf")
fig.savefig(png_path, dpi=300)
fig.savefig(pdf_path)
plt.close(fig)

print("SAVED:", png_path)
for k, lbl, wv, qv, nv in versions:
    pct_w = (wv - ref_w_mean) / ref_w_mean * 100.0
    pct_q = (qv - ref_q25) / ref_q25 * 100.0
    pct_n = (nv - ref_n_mean) / ref_n_mean * 100.0
    print(f"  {k:14s} | weak={wv:.4f} ({pct_w:+6.1f}%) | q25={qv:.4f} ({pct_q:+6.1f}%) | net={nv:.4f} ({pct_n:+5.1f}%)")
