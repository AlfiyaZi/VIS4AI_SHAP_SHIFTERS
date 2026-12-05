"""Step 19 (technique: neuron-level analysis): which of Model B's 768 neurons decide who is a neighbour?

Phase I (black box): Model B's neighbours are extremely close (median d10 ~ 0.0007) and one edit replaces
most of them. Step 2 showed that two random stays already have cosine ~0.995: almost all of every vector
is one direction shared by all stays. Here we go down to single neurons (dimensions of the mean-pooled
layer output):

  (a) share of each neuron in the cosine of random pairs: is the shared direction carried by a few
      "rogue" neurons?
  (b) the same across the 13 layers.
  (c) selectivity: for each neuron and each input field, eta^2 = share of the neuron's variance
      explained by the field's value (correlation ratio). Which neurons encode which field, and do the
      rogue neurons encode anything at all?
  (d) ablation: remove the top-k rogue neurons (or centre / standardise all neurons), rebuild the
      neighbours and measure accuracy, macro recall, distance scale and HbA1c-edit fragility (neighbours
      replaced) on a sample of stays. If the rogue neurons only inflate the norm, the neighbour ranking
      and fragility should barely change; if they drive it, they should change a lot.

Writes figures/fig_neurons_B.png and (gitignored) outputs/neurons_share_B.csv, neurons_eta2_B.csv,
neurons_ablation_B.csv.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (CACHE, FIELDS, FIG, MODEL_COLORS, MUTED, NAVY, OUT, PATHWAY_ORDER, BertEncoder,
                    apply_style, knn_other_patients, l2n, load_cohort, record_values, render)

apply_style()
CB = MODEL_COLORS["model_b"]
rng = np.random.default_rng(0)
df = load_cohort().reset_index(drop=True)
values = [record_values(r) for r in df.to_dict("records")]
y = df["true_next_pathway"].to_numpy()
patient = df["patient_nbr"].to_numpy()
layers = np.load(CACHE / "phase2_model_b_layers.npy", mmap_mode="r")
X = np.asarray(layers[:, -1, :], dtype=np.float32)
n, D = X.shape

# ---- (a) + (b): share of each neuron in the random-pair cosine --------------------------------
i, j = rng.integers(0, n, 20000), rng.integers(0, n, 20000)


def neuron_share(x):
    xn = l2n(x)
    contrib = (xn[i] * xn[j]).mean(0)              # sum over neurons = mean random-pair cosine
    return contrib, contrib.sum()


contrib, cos_mean = neuron_share(X)
order = np.argsort(-np.abs(contrib))
share = contrib / cos_mean
print(f"layer 12: mean random-pair cosine {cos_mean:.4f}")
for d in order[:8]:
    print(f"  neuron {d:3d}: share {share[d]:6.1%}  mean {X[:, d].mean():8.3f}  std {X[:, d].std():.3f}  "
          f"|mean|/std {abs(X[:, d].mean()) / X[:, d].std():6.1f}")
cum = np.cumsum(share[order])
print("  cumulative share of top 1/2/5/10 neurons:", [round(float(cum[k - 1]), 3) for k in (1, 2, 5, 10)])
pd.DataFrame({"neuron": np.arange(D), "share": share, "mean": X.mean(0), "std": X.std(0)}) \
  .sort_values("share", ascending=False).to_csv(OUT / "neurons_share_B.csv", index=False)

layer_rows = []
for L in range(layers.shape[1]):
    c, m = neuron_share(np.asarray(layers[:, L, :], dtype=np.float32))
    s = np.sort(np.abs(c / m))[::-1]
    layer_rows.append({"layer": L, "cos": m, "top1": s[0], "top2": s[:2].sum(), "top5": s[:5].sum(),
                       "top_neuron": int(np.argmax(np.abs(c)))})
layer_df = pd.DataFrame(layer_rows)
print(layer_df.round(3).to_string(index=False))

# ---- (c) selectivity: eta^2 of each neuron for each field -------------------------------------
def groups_of(col):
    s = df[col]
    if pd.api.types.is_numeric_dtype(s) and s.nunique() > 12:
        s = pd.qcut(s, 10, duplicates="drop")
    return pd.factorize(s.astype(str))[0]


def eta2(x, g):
    """Correlation ratio per neuron: between-group variance / total variance."""
    xc = x - x.mean(0)
    tot = (xc ** 2).sum(0)
    k = g.max() + 1
    sums = np.zeros((k, x.shape[1])); np.add.at(sums, g, xc)
    cnt = np.bincount(g, minlength=k)[:, None]
    return (sums ** 2 / np.maximum(cnt, 1)).sum(0) / tot


eta = pd.DataFrame({f: eta2(X, groups_of(c)) for f, c in FIELDS.items()})
eta["Outcome (next pathway)"] = eta2(X, pd.factorize(y)[0])
eta.index.name = "neuron"
eta.to_csv(OUT / "neurons_eta2_B.csv")
print("\nper field: best neuron eta^2 and number of neurons with eta^2 > 0.3")
summary = pd.DataFrame({"best_neuron": eta.idxmax(), "max_eta2": eta.max(), "n_gt_0.3": (eta > 0.3).sum()})
print(summary.round(3).sort_values("max_eta2", ascending=False).to_string())
print("rogue neurons, max eta^2 over fields:",
      {int(d): round(float(eta.drop(columns="Outcome (next pathway)").loc[d].max()), 3) for d in order[:3]})

# ---- (d) ablation ------------------------------------------------------------------------------
SAMPLE = 1000
applied = df["hba1c_elevation_applied"].to_numpy()
samp = rng.choice(np.flatnonzero(applied), SAMPLE, replace=False)
edited = [render({**values[s], "A1C": ">8"}) for s in samp]
print(f"\nencoding {SAMPLE} HbA1c-edited stays with Bio_ClinicalBERT ...")
XE = BertEncoder().encode(edited)
mu, sd = X.mean(0), X.std(0)


def vote(lbl):
    vals, cnt = np.unique(lbl, return_counts=True)
    tied = set(vals[cnt == cnt.max()])
    return next(v for v in lbl if v in tied)


def knn_query(xn, q, row):
    d = 1.0 - xn @ q
    d[patient == patient[row]] = np.inf
    return np.lexsort((np.arange(len(d)), d))[:10]


variants = {"original": lambda x: x}
for k in (1, 2, 5, 10):
    variants[f"drop top {k}"] = (lambda k: lambda x: np.delete(x, order[:k], axis=-1))(k)
variants["centred"] = lambda x: x - mu
variants["standardised"] = lambda x: (x - mu) / sd

orig_nb, _ = knn_other_patients(X, patient)
rows = []
for name, f in variants.items():
    xv = f(X)
    nb, dist = knn_other_patients(xv, patient)
    pred = np.array([vote(y[r]) for r in nb])
    xn, qn = l2n(xv), l2n(f(XE))
    replaced = np.array([10 - len(set(nb[s]) & set(knn_query(xn, qn[t], s))) for t, s in enumerate(samp)])
    rows.append({"variant": name,
                 "random_pair_cos": float((xn[i[:5000]] * xn[j[:5000]]).sum(1).mean()),
                 "median_d10": float(np.median(dist[:, -1])),
                 "overlap_with_original": float(np.mean([len(set(a) & set(b)) / 10 for a, b in zip(nb, orig_nb)])),
                 "accuracy": float((pred == y).mean()),
                 "macro_recall": float(np.mean([(pred[y == c] == c).mean() for c in PATHWAY_ORDER])),
                 "replaced_mean": float(replaced.mean()), "fragile_share": float((replaced >= 8).mean())})
    print(rows[-1])
abl = pd.DataFrame(rows)
abl.to_csv(OUT / "neurons_ablation_B.csv", index=False)

# ---- figure -------------------------------------------------------------------------------------
fig = plt.figure(figsize=(16, 11))
gs = fig.add_gridspec(2, 3, width_ratios=[1.1, 1, 1.5], height_ratios=[1, 1.1], hspace=0.45, wspace=0.35)

ax = fig.add_subplot(gs[0, 0])
top = order[:15]
ax.bar(range(len(top)), share[top] * 100, color=[CB if k < 2 else MUTED for k in range(len(top))])
ax.set_xticks(range(len(top)), [str(d) for d in top], rotation=60, fontsize=9)
ax.set_ylabel("share of random-pair cosine (%)")
ax.set_xlabel("neuron (layer 12)")
ax.set_title(f"(a) One neuron carries most of the similarity\nrandom-pair cosine {cos_mean:.3f}; "
             f"top 2 = {cum[1]:.0%}", fontsize=11)

ax = fig.add_subplot(gs[0, 1])
for col, lab, c in (("top1", "top 1 neuron", CB), ("top2", "top 2", NAVY), ("top5", "top 5", MUTED)):
    ax.plot(layer_df.layer, layer_df[col] * 100, "o-", label=lab, color=c, ms=4)
ax.set_xlabel("layer"); ax.set_ylabel("share of random-pair cosine (%)")
ax.set_ylim(0, 105); ax.legend(fontsize=9)
ax.set_title("(b) Across layers", fontsize=11)

ax = fig.add_subplot(gs[0, 2])
sel = list(dict.fromkeys([int(d) for f in eta.columns for d in eta[f].nlargest(2).index] + [int(d) for d in order[:2]]))
cols = list(summary.sort_values("max_eta2", ascending=False).index)
mat = eta.loc[sel, cols].T
im = ax.imshow(mat.to_numpy(), aspect="auto", cmap="Reds", vmin=0, vmax=1)
ax.set_yticks(range(len(cols)), cols, fontsize=9)
ax.set_xticks(range(len(sel)), [f"{d}*" if d in order[:2] else str(d) for d in sel], rotation=90, fontsize=8)
ax.grid(False)
fig.colorbar(im, ax=ax, fraction=0.03, label="eta² (variance explained by the field)")
ax.set_title("(c) Which neuron encodes which field (top 2 per field; * = rogue neuron)", fontsize=11)

names = abl.variant.tolist()
for k, (col, lab, fmt) in enumerate((("macro_recall", "KNN macro recall", "{:.3f}"),
                                      ("replaced_mean", f"neighbours replaced by HbA1c edit (n={SAMPLE})", "{:.1f}"),
                                      ("overlap_with_original", "neighbour overlap with original", "{:.2f}"))):
    ax = fig.add_subplot(gs[1, k])
    ax.barh(names[::-1], abl[col][::-1], color=[CB if v == "original" else MUTED for v in names[::-1]])
    for yy, v in enumerate(abl[col][::-1]):
        ax.text(v, yy, " " + fmt.format(v), va="center", fontsize=9)
    ax.set_title(f"(d{k + 1}) {lab}", fontsize=11)
    ax.set_xlim(0, abl[col].max() * 1.25)
fig.suptitle("Model B at neuron level: who decides the neighbours?", x=0.01, ha="left", fontweight="bold")
fig.savefig(FIG / "fig_neurons_B.png", dpi=150, bbox_inches="tight")
print("wrote", FIG / "fig_neurons_B.png")
