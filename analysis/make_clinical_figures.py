#!/usr/bin/env python3
"""
Generate the two main-text figures for the clinical (NEJM-format) manuscript.

Figure 1: primary industry vs advocacy-plus-individual divergence with
          plain-language position labels.
Figure 2: PCA coalition map using the STORED canonical coalition assignments
          (output/coalitions/coalition_assignments.csv), not a live re-fit,
          so the known one-comment KMeans version drift cannot appear here.

Axis-interpretation labels on Figure 2 are empirically verified in this script
(PC1 vs address rate; PC2 vs heavy-touch positions) and the run aborts if the
correlations fall below the thresholds asserted in the figure legend.

Usage:  python analysis/make_clinical_figures.py
Writes: output/figures/fig1_clinical.png, output/figures/fig2_clinical.png
"""
from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

POS = ["pos_oversight", "pos_regulation", "pos_liability",
       "pos_reimbursement", "pos_interoperability", "pos_evaluation"]
NULL = {"pos_oversight": "H0", "pos_regulation": "R0", "pos_liability": "L0",
        "pos_reimbursement": "P0", "pos_interoperability": "D0",
        "pos_evaluation": "E0"}


def load_coded() -> pd.DataFrame:
    d = pd.read_csv(ROOT / "output" / "comments_with_codes.csv", dtype=str).fillna("")
    return d[d["coded_pos_oversight"] != ""]


# ---------------------------------------------------------------- figure 1
def figure1() -> None:
    d = load_coded()
    t = d["coded_commenter_type"]
    ind = d[t.isin(["AIC", "HIT", "TEC"])]
    adv = d[t.isin(["ADV", "IND"])]

    rows = [
        ("pos_oversight", "H1", "Mandatory clinician review\nof every AI decision"),
        ("pos_oversight", "H2", "Risk-tiered review\n(autonomous AI for routine tasks)"),
        ("pos_regulation", "R1", "New AI-specific\nfederal rules"),
        ("pos_regulation", "R3", "Clarify how existing\nrules apply"),
        ("pos_liability", "L1", "Greater accountability\nfor AI developers"),
        ("pos_liability", "L4", "Safe harbor for clinicians\nusing validated AI"),
        ("pos_evaluation", "E3", "Evaluation across the\nfull product lifecycle"),
    ]
    data = []
    for var, stance, label in rows:
        gi = ind[f"coded_{var}"]; gi = gi[gi != NULL[var]]
        ga = adv[f"coded_{var}"]; ga = ga[ga != NULL[var]]
        data.append((label, 100 * (gi == stance).mean(), 100 * (ga == stance).mean()))
    df = pd.DataFrame(data, columns=["label", "ind", "adv"])

    fig, ax = plt.subplots(figsize=(9.5, 7.2))
    y = np.arange(len(df))[::-1].astype(float)
    h = 0.36
    IC, AC = "#A63A2E", "#2E5E8C"
    ax.barh(y + h / 2, df["ind"], height=h, color=IC,
            label="Industry-affiliated commenters (n=154)")
    ax.barh(y - h / 2, df["adv"], height=h, color=AC,
            label="Advocacy organizations + individuals (n=165)")
    for yi, (_, r) in zip(y, df.iterrows()):
        ax.text(r["ind"] + 1.5, yi + h / 2, f"{r['ind']:.0f}%", va="center",
                fontsize=11, color=IC, fontweight="bold")
        ax.text(r["adv"] + 1.5, yi - h / 2, f"{r['adv']:.0f}%", va="center",
                fontsize=11, color=AC, fontweight="bold")
    ax.set_yticks(y); ax.set_yticklabels(df["label"], fontsize=11)
    ax.set_xlabel("Commenters endorsing the position (% of those addressing the domain)",
                  fontsize=11)
    ax.set_xlim(0, 103)
    for k in [1, 3, 5]:
        ax.axhline((y[k] + y[k + 1]) / 2, color="#DDDDDD", lw=0.9)
    for idx, lab in [((0, 1), "Oversight\nP<0.001"), ((2, 3), "Regulation\nP<0.001"),
                     ((4, 5), "Liability\nP=0.001"), ((6, 6), "Evaluation\nP<0.001")]:
        yy = np.mean([y[idx[0]], y[idx[1]]])
        ax.text(-40, yy, lab, fontsize=9.5, color="#666",
                va="center", ha="center", clip_on=False)
    ax.axhspan(y[-1] - 0.55, y[-1] + 0.55, color="#F2F2EA", zorder=0)
    ax.legend(loc="lower right", fontsize=10.5, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Figure 1. Industry vs Advocacy Organizations Plus Individuals on "
                 "Clinical AI Governance",
                 fontsize=12.5, loc="left", pad=12)
    plt.tight_layout()
    plt.savefig(OUT / "fig1_clinical.png", dpi=250, bbox_inches="tight")
    plt.close(fig)
    print("wrote fig1_clinical.png")


# ---------------------------------------------------------------- figure 2
def figure2() -> None:
    d = load_coded()
    ca = pd.read_csv(ROOT / "output" / "coalitions" / "coalition_assignments.csv")
    m = d.merge(ca[["comment_id", "coalition"]], left_on="id", right_on="comment_id")
    assert len(m) == 446, f"expected 446 merged comments, got {len(m)}"

    X = OneHotEncoder(sparse_output=False, handle_unknown="ignore").fit_transform(
        m[[f"coded_{v}" for v in POS]].values)
    p = PCA(n_components=2, random_state=42).fit(X)
    Z = p.transform(X)
    ev = p.explained_variance_ratio_ * 100

    # verify the axis interpretations printed on the figure
    addr = np.column_stack([(m[f"coded_{v}"] != NULL[v]).values for v in POS]).mean(axis=1)
    heavy = ((m["coded_pos_oversight"] == "H1") |
             (m["coded_pos_regulation"] == "R1")).astype(int).values
    r1 = abs(np.corrcoef(Z[:, 0], addr)[0, 1])
    r2 = abs(np.corrcoef(Z[:, 1], heavy)[0, 1])
    assert r1 > 0.8, f"PC1/engagement correlation {r1:.2f} no longer supports the axis label"
    assert r2 > 0.5, f"PC2/heavy-touch correlation {r2:.2f} no longer supports the axis label"

    COL = {"Comprehensive Pragmatists": "#1F6E43",
           "Selective Universalists": "#2E5E8C",
           "Limited Engagement": "#A0A0A0"}
    LAB = {"Comprehensive Pragmatists":
           "Comprehensive Pragmatists (n=226)\nbroad engagement, incremental positions",
           "Selective Universalists":
           "Selective Universalists (n=91)\nnarrow engagement, strong protective positions",
           "Limited Engagement":
           "Limited Engagement (n=129)\nlittle substantive input"}

    fig, ax = plt.subplots(figsize=(9, 7))
    rng = np.random.default_rng(7)
    J = rng.normal(0, 0.05, Z.shape)  # jitter: identical profiles overplot
    for coal in ["Limited Engagement", "Selective Universalists",
                 "Comprehensive Pragmatists"]:
        i = (m["coalition"] == coal).values
        ax.scatter(Z[i, 0] + J[i, 0], Z[i, 1] + J[i, 1], s=34, alpha=0.75,
                   color=COL[coal], edgecolors="white", linewidths=0.4,
                   label=LAB[coal])
        ax.scatter(Z[i, 0].mean(), Z[i, 1].mean(), s=260, marker="X",
                   color=COL[coal], edgecolors="black", linewidths=1.2, zorder=5)
    ax.set_xlabel(f"Principal component 1 ({ev[0]:.0f}% of variation)\n"
                  "addresses few domains  \u2192  addresses most domains", fontsize=11)
    ax.set_ylabel(f"Principal component 2 ({ev[1]:.0f}% of variation)\n"
                  "lighter-touch  \u2192  heavier-touch positions", fontsize=11)
    ax.set_title("Figure 2. Three Coalitions in the Comment Record\n"
                 "Each point is one comment, placed by its pattern of positions "
                 "across the six governance domains", fontsize=12.5, loc="left", pad=12)
    ax.legend(loc="upper left", fontsize=9.5, frameon=True,
              framealpha=0.95, edgecolor="#CCC")
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(0.99, 0.01, "X marks each coalition's center", transform=ax.transAxes,
            fontsize=9, color="#666", ha="right")
    plt.tight_layout()
    plt.savefig(OUT / "fig2_clinical.png", dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote fig2_clinical.png (PC1 r={r1:.2f} with engagement; "
          f"PC2 r={r2:.2f} with heavy-touch)")


if __name__ == "__main__":
    figure1()
    figure2()
