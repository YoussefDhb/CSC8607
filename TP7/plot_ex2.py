"""Trace la précision (k-NN et sonde linéaire) des checkpoints de l'enseignant en fonction des époques."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

with open("results_eval.csv", newline="") as fh:
    rows = [r for r in csv.DictReader(fh) if r["space"] == "h" and float(r["label_frac"]) == 1.0]

teacher = sorted((int(r["ckpt_epoch"]), float(r["knn"]), float(r["probe"]))
                 for r in rows if r["tag"].startswith("teacher-ep"))
mine = [(int(r["ckpt_epoch"]), float(r["knn"]), float(r["probe"])) for r in rows if r["tag"] == "e30"]

fig, ax = plt.subplots(figsize=(7, 4.5))
ep, knn, probe = zip(*teacher)
ax.plot(ep, knn, "o-", color="tab:blue", label="enseignant : k-NN")
ax.plot(ep, probe, "s-", color="tab:orange", label="enseignant : sonde linéaire")
if mine:
    e, k, p = mine[-1]
    ax.plot(e, k, "*", color="tab:blue", markersize=15, label=f"mon SimCLR ({e} époques) : k-NN")
    ax.plot(e, p, "*", color="tab:orange", markersize=15, label=f"mon SimCLR ({e} époques) : sonde")
ax.set_xscale("log")
ax.set_xticks(ep)
ax.set_xticklabels([str(e) for e in ep])
ax.set_xlabel("époques de pré-entraînement (échelle log)")
ax.set_ylabel("précision sur le test CIFAR-10")
ax.set_title("SimCLR : précision de l'encodeur gelé (h, 100 % des étiquettes)")
ax.grid(True, which="both", alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig("ex2_5.png", dpi=150)
for e, k, p in teacher + mine:
    print(f"époque {e:3d}  k-NN {k:.4f}  sonde {p:.4f}")
print("figure enregistrée dans ex2_5.png")
