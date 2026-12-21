import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
s = pd.read_csv("results/05_final_summary.csv")
fam = {"historique":"Unconditional","normale":"Unconditional","student":"Unconditional","GAN":"Unconditional",
       "AR-GARCH":"Conditional econometric","FHS-EWMA":"Conditional econometric",
       "cGAN":"Conditional deep learning","cGAN-cal":"Conditional deep learning","QR-NN":"Conditional deep learning","QR-NN-cal":"Conditional deep learning"}
name = {"historique":"Historical","normale":"Normal","student":"Student-t"}
col = {"Unconditional":"#f47230","Conditional econometric":"#257de0","Conditional deep learning":"#00b894"}
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
for ax, a in zip(axes, (0.05, 0.01)):
    d = s[s.alpha == a]
    for f, c in col.items():
        x = d[d.methode.map(fam) == f]
        ax.scatter(x.pinball_x1000, x.pct_CC*100, s=70, color=c, edgecolor="white", linewidth=2, label=f, zorder=3)
    off = {(0.05,"student"):(-58,6), (0.05,"historique"):(-10,8), (0.05,"normale"):(-10,8)}
    for _, r in d.iterrows():
        if a == 0.01 and fam[r.methode] == "Unconditional": continue
        ax.annotate(name.get(r.methode, r.methode), (r.pinball_x1000, r.pct_CC*100), xytext=off.get((a, r.methode), (6, 4)),
                    textcoords="offset points", fontsize=9, color="#333333")
    if a == 0.01:
        ax.annotate("Historical, GAN,\nStudent-t, Normal", (0.74, 0), xytext=(-40, 18), textcoords="offset points", fontsize=9, color="#333333")
    ax.set_xlabel("Pinball loss ×1000 (lower = more accurate)", color="#555555")
    ax.set_ylabel("Portfolios passing Christoffersen CC test (%)", color="#555555")
    ax.set_title(f"VaR {int(a*100)}% — coverage vs accuracy (15 portfolios, 2020–2025)", fontsize=11, loc="left")
    ax.set_ylim(-5, 100); ax.grid(color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
    for sp in ("top","right"): ax.spines[sp].set_visible(False)
    for sp in ("left","bottom"): ax.spines[sp].set_color("#bbbbbb")
    ax.tick_params(colors="#555555")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc="lower center", ncol=3, fontsize=10)
plt.tight_layout(rect=(0, 0.06, 1, 1)); plt.savefig("figures/00_coverage_vs_accuracy.png", dpi=150, facecolor="white")
