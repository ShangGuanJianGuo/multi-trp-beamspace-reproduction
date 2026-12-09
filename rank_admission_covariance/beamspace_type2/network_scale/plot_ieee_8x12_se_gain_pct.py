import json, os, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

avail_fonts = {f.name for f in font_manager.fontManager.ttflist}
zh_font = "SimSun" if "SimSun" in avail_fonts else ("Microsoft YaHei" if "Microsoft YaHei" in avail_fonts else "SimHei")
en_font = "Times New Roman" if "Times New Roman" in avail_fonts else "DejaVu Serif"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": [en_font, zh_font, "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "font.size": 9.0,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.3,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "axes.linewidth": 0.8,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

base = r"C:\Users\ADMIN\Desktop\MoE+FL\rank_admission_covariance\beamspace_type2\network_scale"
out_dir = os.path.join(base, "figures")
os.makedirs(out_dir, exist_ok=True)

res = json.load(open(os.path.join(base, "results", "8x12.json"), encoding="utf-8"))
wins = [json.load(open(fp, encoding="utf-8")) for fp in sorted(glob.glob(os.path.join(base, "windows", "8x12", "*.json")))]

ref_w = np.array([w["controls"][2][w["weak"]] for w in wins])
ref_n = np.array([float(np.mean(w["controls"][2])) for w in wins])
ref_w_mean = float(ref_w.mean())
ref_q25 = float(np.mean(np.sort(ref_w)[:len(ref_w)//4]))
ref_n_mean = float(ref_n.mean())

# Ordered left-to-right by increasing Weak-UE emphasis
versions = [
    ("role_extra",    "BS-WMMSE\n(Extra-Guard)"),
    ("role_strong",   "BS-WMMSE\n(Role-Aware D)"),
    ("energy_strong", "BS-WMMSE\n(Energy A)"),
    ("role_med",      "BS-WMMSE\n(Role-Med)"),
    ("E",             "BS-WMMSE\n(Interf.-Aware E)"),
]

weak_pct, q25_pct, net_pct = [], [], []
for k, _ in versions:
    s = res["summary"][k]
    weak_pct.append((s["weak_se"] - ref_w_mean) / ref_w_mean * 100.0)
    q25_pct.append((s["weak_bottom_quartile"] - ref_q25) / ref_q25 * 100.0)
    net_pct.append((s["net_se"] - ref_n_mean) / ref_n_mean * 100.0)

x = np.arange(len(versions))
step = 0.275
bar_w = 0.235

fig, ax = plt.subplots(figsize=(7.16, 3.85))
fig.subplots_adjust(left=0.095, right=0.985, top=0.955, bottom=0.225)

# Classic Red, Blue, Purple solid bars with plain black borders (no hatch)
c_blue   = "#2878b5"   # Classic Academic Blue
c_red    = "#c82423"   # Classic Academic Red
c_purple = "#7b4ea3"   # Classic Academic Purple

ax.bar(x - step, weak_pct, width=bar_w, color=c_blue,   edgecolor="black", linewidth=0.75,
       label="弱用户平均 SE 提升 (%)", zorder=3)
ax.bar(x,        q25_pct,  width=bar_w, color=c_red,    edgecolor="black", linewidth=0.75,
       label="最差 25% 弱用户 SE 提升 (%)", zorder=3)
ax.bar(x + step, net_pct,  width=bar_w, color=c_purple, edgecolor="black", linewidth=0.75,
       label="全网平均 SE 提升 (%)", zorder=3)

ax.yaxis.grid(True, linestyle="--", linewidth=0.45, color="#888888", alpha=0.5, zorder=0)
ax.set_axisbelow(True)
ax.tick_params(top=False, right=True)

# Crisp zero-overlap percentage labels above every bar
for i in range(len(versions)):
    dx_w = -0.04 if q25_pct[i] > weak_pct[i] else 0.0
    ax.text(x[i] - step + dx_w, weak_pct[i] + 5.0, f"+{weak_pct[i]:.1f}%",
            ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#1b5583")

    dx_q = -0.025 if i == 0 else 0.0
    dx_n = +0.035 if i == 0 else +0.015
    ax.text(x[i] + dx_q, q25_pct[i] + 5.0, f"+{q25_pct[i]:.1f}%",
            ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#9c1c1b")
    ax.text(x[i] + step + dx_n, net_pct[i] + 5.0, f"+{net_pct[i]:.1f}%",
            ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#5a347a")

ax.set_xticks(x)
ax.set_xticklabels([v[1] for v in versions])
ax.set_xlim(-0.58, len(versions) - 0.42)
ax.set_ylim(0, 360)
ax.set_yticks(np.arange(0, 351, 50))
ax.set_ylabel("SE Improvement over Dual-TRP RZF (%)")

# Progression arrow & x-axis label
ax.annotate("", xy=(0.86, -0.175), xytext=(0.14, -0.175), xycoords="axes fraction",
            arrowprops=dict(arrowstyle="->", color="#222222", lw=0.85))
ax.text(0.50, -0.205, "Precoding Versions (Increasing Weak-UE Emphasis, 8-TRP × 12-UE, 96 Windows)",
        transform=ax.transAxes, ha="center", va="top", fontsize=8.4, style="italic", color="#111111")

# Classic IEEE boxed legend with crisp Chinese font (SimSun) while keeping Times New Roman on axes
zh_prop = font_manager.FontProperties(family=zh_font, size=8.6)
leg = ax.legend(loc="upper left", frameon=True, fancybox=False, edgecolor="black",
                facecolor="white", framealpha=1.0, ncol=1, borderpad=0.5, handlelength=2.1,
                prop=zh_prop)
leg.get_frame().set_linewidth(0.75)

png_path = os.path.join(out_dir, "fig_ieee_8x12_se_gain_pct.png")
pdf_path = os.path.join(out_dir, "fig_ieee_8x12_se_gain_pct.pdf")
eps_path = os.path.join(out_dir, "fig_ieee_8x12_se_gain_pct.eps")
fig.savefig(png_path, dpi=600, bbox_inches="tight", pad_inches=0.05)
fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.05)
fig.savefig(eps_path, bbox_inches="tight", pad_inches=0.05)
plt.close(fig)

print(f"Fonts: en={en_font}, zh={zh_font}")
