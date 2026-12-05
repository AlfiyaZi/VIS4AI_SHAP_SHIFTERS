"""Step 20 (intervention): can Model B be steered to match patients by clinical state instead of admission details?

Steps 3, 5b and 19 showed that Model B's similarity is dominated by the admission fields (specialty,
admission source, admission type, payer). Here we intervene on the representation, without retraining:

  B original      Phase I Model B: mean over all tokens of the last layer
  B erased        the same vectors with the admission information linearly removed (least-squares fit on
                  one-hot admission fields, residual kept) -- concept erasure
  B clinical      re-encoded with the same Bio_ClinicalBERT, but averaged only over the tokens of the clinical
                  fields (age, stay, labs, medications, diagnoses, glucose, HbA1c, insulin, med change,
                  diabetes med)
  A               Model A for reference

For each: which fields the 10 neighbours share (lift over random, as in Phase I Fig. 1), vote accuracy and
macro recall, and HbA1c fragility (neighbours replaced by the HbA1c edit) on 1,000 stays.

Writes figures/fig_clinical_steering_B.png and (gitignored) outputs/clinical_steering_B.csv,
outputs/clinical_steering_lift_B.csv.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (CACHE, FIG, MAX_LENGTH, MODEL_COLORS, MUTED, NAVY, OUT, PATHWAY_ORDER, BertEncoder,
                    apply_style, field_spans, knn_other_patients, l2n, load_cohort, record_values, render)

apply_style()
ADMIN = ["Admission Type", "Source", "Specialty", "Payer"]
CLINICAL = ["Age", "Hospital Stay", "Labs", "Medications", "Diagnoses count", "Max Glucose", "A1C", "Insulin",
            "Med Change", "Diabetes Med"]
DEMO = ["Sex"]
ORDER = ADMIN + CLINICAL + DEMO
rng = np.random.default_rng(0)

df = load_cohort().reset_index(drop=True)
values = [record_values(r) for r in df.to_dict("records")]
texts = df["model_text"].tolist()
y = df["true_next_pathway"].to_numpy()
patient = df["patient_nbr"].to_numpy()
n = len(df)
XB = np.asarray(np.load(CACHE / "phase2_model_b_layers.npy", mmap_mode="r")[:, -1, :], dtype=np.float32)

SAMPLE = 1000
samp = rng.choice(np.flatnonzero(df["hba1c_elevation_applied"].to_numpy()), SAMPLE, replace=False)
edited_vals = [{**values[s], "A1C": ">8"} for s in samp]


# ---- encoder: one pass gives the standard mean and the clinical-only mean ----------------------------
def clinical_char_mask(text):
    spans = field_spans(text)
    return [(s - len(f) - 2, e) for f, (s, e) in spans.items() if f in CLINICAL]   # field name + value


def encode_both(enc, txts, batch=64):
    torch = enc.torch
    std = np.zeros((len(txts), 768), np.float32)
    cli = np.zeros((len(txts), 768), np.float32)
    order = np.argsort([len(t) for t in txts], kind="stable")
    with torch.inference_mode():
        for b in range(0, len(txts), batch):
            idx = order[b:b + batch]
            x = enc.tok([txts[i] for i in idx], padding=True, truncation=True, max_length=MAX_LENGTH,
                        return_tensors="pt", return_offsets_mapping=True)
            offs = x.pop("offset_mapping").numpy()
            h = enc.model(**x).last_hidden_state.float().numpy()
            att = x["attention_mask"].numpy().astype(bool)
            for r, i in enumerate(idx):
                std[i] = h[r][att[r]].mean(0)
                ranges = clinical_char_mask(txts[i])
                m = np.array([att[r, t] and e > s and any(s >= a and e <= z for a, z in ranges)
                              for t, (s, e) in enumerate(offs[r])])
                cli[i] = h[r][m].mean(0)
            if b % (batch * 50) == 0:
                print(f"  {b:6,d} / {len(txts):,d}")
    return std, cli


CACHE_F = CACHE / "phase2_clinical_pooling.npz"          # gitignored cache, so the analysis can be re-run fast
if CACHE_F.exists():
    z = np.load(CACHE_F)
    XS, XC, ES, EC = z["XS"], z["XC"], z["ES"], z["EC"]
    assert (z["samp"] == samp).all()
else:
    enc = BertEncoder()
    print("encoding all stays (standard + clinical pooling) ...")
    XS, XC = encode_both(enc, texts)
    print("encoding the HbA1c-edited sample ...")
    ES, EC = encode_both(enc, [render(v) for v in edited_vals])
    np.savez(CACHE_F, XS=XS, XC=XC, ES=ES, EC=EC, samp=samp)
check = float(np.median((l2n(XS) * l2n(XB)).sum(1)))
print(f"standard pooling vs Phase II cache: median cosine {check:.6f}")
assert check > 0.9999, "re-encoding does not reproduce Model B"

# ---- concept erasure of the admission fields (linear, least squares) --------------------------------
O = pd.get_dummies(pd.DataFrame([{f: v[f] for f in ADMIN} for v in values]), dtype=np.float32)
O_e = pd.get_dummies(pd.DataFrame([{f: v[f] for f in ADMIN} for v in edited_vals]), dtype=np.float32) \
        .reindex(columns=O.columns, fill_value=0.0)
mu_x, mu_o = XB.mean(0), O.to_numpy().mean(0)
Oc = O.to_numpy() - mu_o
Bmat, *_ = np.linalg.lstsq(Oc, XB - mu_x, rcond=None)
XE = (XB - mu_x) - Oc @ Bmat
EE = (ES - mu_x) - (O_e.to_numpy() - mu_o) @ Bmat
r2 = 1 - (XE ** 2).sum() / ((XB - mu_x) ** 2).sum()
print(f"admission fields explain {r2:.1%} of Model B's (centred) variance; removed")

# ---- metrics ------------------------------------------------------------------------------------------
codes = {f: pd.factorize(pd.Series([v[f] for v in values]))[0] for f in ORDER}
chance = {f: float((np.bincount(c) / n) @ (np.bincount(c) / n)) for f, c in codes.items()}


def vote(lbl):
    vals, cnt = np.unique(lbl, return_counts=True)
    tied = set(vals[cnt == cnt.max()])
    return next(v for v in lbl if v in tied)


def lift(nb):
    return {f: float((codes[f][nb] == codes[f][:, None]).mean() - chance[f]) for f in ORDER}


def scores(nb):
    pred = np.array([vote(y[r]) for r in nb])
    return {"accuracy": float((pred == y).mean()),
            "macro_recall": float(np.mean([(pred[y == c] == c).mean() for c in PATHWAY_ORDER]))}


def replaced(xall, xedit, nb):
    xn, qn = l2n(xall), l2n(xedit)
    out = []
    for t, s in enumerate(samp):
        d = 1.0 - xn @ qn[t]
        d[patient == patient[s]] = np.inf
        new = np.lexsort((np.arange(n), d))[:10]
        out.append(10 - len(set(nb[s]) & set(new)))
    return np.array(out)


pos = {e: i for i, e in enumerate(df["encounter_id"])}
nbA = np.array([[pos[e] for e in row] for row in df["model_a_neighbors"]])
variants = {"B original": (XB, ES), "B erased": (XE, EE), "B clinical": (XC, EC)}
rows, lifts = [], {"A": lift(nbA)}
rA = df["model_a_flips_hba1c_elevation"].astype(float).to_numpy()[samp]
rows.append({"variant": "A", **scores(nbA), "replaced_mean": float(np.nanmean(rA)),
             "admin_lift": np.mean([lifts["A"][f] for f in ADMIN]),
             "clinical_lift": np.mean([lifts["A"][f] for f in CLINICAL])})
for name, (xall, xedit) in variants.items():
    nb, _ = knn_other_patients(xall, patient)
    lifts[name] = lift(nb)
    rep = replaced(xall, xedit, nb)
    rows.append({"variant": name, **scores(nb), "replaced_mean": float(rep.mean()),
                 "admin_lift": np.mean([lifts[name][f] for f in ADMIN]),
                 "clinical_lift": np.mean([lifts[name][f] for f in CLINICAL])})
res = pd.DataFrame(rows)
lift_df = pd.DataFrame(lifts).loc[ORDER]
res.to_csv(OUT / "clinical_steering_B.csv", index=False)
lift_df.to_csv(OUT / "clinical_steering_lift_B.csv")
print(res.round(3).to_string(index=False))
print(lift_df.round(2).to_string())

# ---- figure -------------------------------------------------------------------------------------------
COL = {"A": MODEL_COLORS["model_a"], "B original": MODEL_COLORS["model_b"], "B erased": "#F4A261",
       "B clinical": "#2A9D8F"}
fig = plt.figure(figsize=(16, 8))
gs = fig.add_gridspec(2, 2, width_ratios=[1.5, 1], hspace=0.5, wspace=0.3)
ax = fig.add_subplot(gs[:, 0])
ypos = np.arange(len(ORDER))
h = 0.2
for k, v in enumerate(COL):
    ax.barh(ypos + (k - 1.5) * h, lift_df[v], height=h, color=COL[v], label=v)
ax.set_yticks(ypos, ORDER)
ax.invert_yaxis()
for yy in (len(ADMIN) - 0.5, len(ADMIN) + len(CLINICAL) - 0.5):
    ax.axhline(yy, color=MUTED, lw=0.8, ls=":")
for yy, lab in ((-0.45, "admission"), (len(ADMIN) - 0.45, "clinical"), (len(ADMIN) + len(CLINICAL) - 0.45, "demographic")):
    ax.text(0.72, yy, lab, ha="right", va="top", color=MUTED, style="italic", fontsize=10)
ax.set_xlabel("share of neighbours with the same value, minus random")
ax.set_title("Which fields the 10 neighbours share", fontsize=12)
ax.legend(loc="center right", fontsize=10)

names = list(COL)
for k, (col, lab, fmt) in enumerate((("macro_recall", "Vote macro recall (chance 0.25)", "{:.3f}"),
                                      ("replaced_mean", f"Neighbours replaced by the HbA1c edit (n = {SAMPLE})", "{:.1f}"))):
    ax = fig.add_subplot(gs[k, 1])
    vals = res.set_index("variant").loc[names, col]
    ax.barh(names[::-1], vals[::-1], color=[COL[v] for v in names[::-1]])
    for yy, v in enumerate(vals[::-1]):
        ax.text(v, yy, " " + fmt.format(v), va="center", fontsize=10)
    ax.set_xlim(0, vals.max() * 1.25)
    ax.set_title(lab, fontsize=12)
fig.suptitle("Steering Model B towards clinical state: erase the admission fields, or pool only clinical tokens",
             x=0.01, ha="left", fontweight="bold")
fig.savefig(FIG / "fig_clinical_steering_B.png", dpi=150, bbox_inches="tight")
print("wrote", FIG / "fig_clinical_steering_B.png")
