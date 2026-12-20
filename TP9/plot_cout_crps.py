"""TP9 : graphique « coût total » contre « CRPS » de chaque modèle, à partir de results.csv.

Coût total = entraînement (somme des plis) + inférence sur toutes les fenêtres de test des plis.
Affiche aussi le gain de CRPS par rapport à la naïve saisonnière (snaive24), pli par pli puis en moyenne."""
from collections import defaultdict
import csv
from statistics import mean, pstdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data import load_windows

rows = list(csv.DictReader(open("results.csv")))
by = defaultdict(dict)
for r in rows:
    m = r["model"]
    if "leak" in m or m.endswith("-ref") or m.endswith("-cpu"):   # expériences de fuite, coût CPU seul
        continue
    by[m][int(r["fold"])] = r

n_windows = {k: len(load_windows(k)["y_test"]) for k in sorted({k for d in by.values() for k in d})}
ref = by["snaive24"]

points = []
for m, d in by.items():
    cost = sum(float(r["train_s"]) + float(r["infer_s_per_1k"]) * n_windows[k] / 1000 for k, r in d.items())
    crps = [float(r["CRPS"]) for r in d.values()]
    gains = [1 - float(r["CRPS"]) / float(ref[k]["CRPS"]) for k, r in sorted(d.items())]
    points.append((m, cost, mean(crps), pstdev(crps), gains))
points.sort(key=lambda p: p[2])

print("| Modèle | Coût total (s) | CRPS (WQL) | Gain CRPS / naïve saisonnière (plis 1 / 2 / 3) | Gain CRPS moyen |")
print("|---|---|---|---|---|")
for m, cost, crps, sd, gains in points:
    print(f"| {m} | {cost:.1f} | {crps:.4f} ± {sd:.4f} | "
          f"{' / '.join(f'{100 * g:+.1f} %' for g in gains)} | {100 * mean(gains):+.1f} % |")

fig, ax = plt.subplots(figsize=(8, 5))
for m, cost, crps, sd, _ in points:
    if m == "naive":                                   # CRPS hors d'échelle, donné dans le tableau
        continue
    ax.errorbar(cost, crps, yerr=sd, fmt="o", capsize=3)
    ax.annotate(m, (cost, crps), textcoords="offset points", xytext=(5, 4), fontsize=8)
ax.set_xscale("log")
ax.set_xlabel("coût total (s, échelle log) : entraînement + inférence sur les 3 plis")
ax.set_ylabel("CRPS (WQL), moyenne ± écart-type entre plis")
ax.set_title("Coût total contre CRPS (naive hors graphique)")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("figs/cout_crps.png", dpi=120)
print("figs/cout_crps.png")
