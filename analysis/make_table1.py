#!/usr/bin/env python3
"""
Regenerate Table 1 (submission depth by stakeholder type) from the coded corpus.

Written after a full audit found the original Table 1 medians did not reproduce
from repository data; this script is the authoritative source for those numbers.
It also prints the supporting statistics quoted in Results (ANOVA on log counts,
organized-vs-individual Mann-Whitney, pairwise BH-FDR comparisons).

Usage:  python analysis/make_table1.py
Writes: output/tables/table1_submission_depth.csv
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import f_oneway, mannwhitneyu
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

LABEL = {"HSP": "Health systems / providers", "HIT": "Health IT vendors",
         "AIC": "AI companies", "MPS": "Medical professional societies",
         "ADV": "Advocacy organizations", "PAY": "Payers",
         "POL": "Policy / academic", "LAB": "Labor organizations",
         "TEC": "Technology / pharma / device", "IND": "Individuals"}
ORG = ["MPS", "HSP", "HIT", "AIC", "TEC", "PAY", "LAB", "POL", "ADV"]


def main() -> None:
    rows = [json.loads(l) for l in open(ROOT / "output" / "coded_comments.jsonl")]
    recs = []
    for r in rows:
        topics = r.get("topics") or {}
        supp = r.get("supplementary") or {}
        recs.append({"t": r.get("commenter_type"),
                     "n": supp.get("n_proposals"),
                     "ntopics": sum(1 for v in topics.values() if v == 1),
                     "cfr": supp.get("has_cfr_citation")})
    g = pd.DataFrame(recs)
    g = g[g["t"].notna()]
    g["n"] = pd.to_numeric(g["n"], errors="coerce")
    g["cfr"] = pd.to_numeric(g["cfr"], errors="coerce")

    tab = g.groupby("t").agg(
        n_comments=("n", "size"),
        median_proposals=("n", "median"),
        q1=("n", lambda s: s.quantile(.25)),
        q3=("n", lambda s: s.quantile(.75)),
        median_topics=("ntopics", "median"),
        cfr_pct=("cfr", lambda s: 100 * s.mean())).round(1)
    tab["IQR"] = tab["q1"].astype(str) + "-" + tab["q3"].astype(str)
    tab = tab.drop(columns=["q1", "q3"])
    tab.index = [LABEL.get(i, i) for i in tab.index]
    tab = tab.sort_values("median_proposals", ascending=False)
    tab = tab[["n_comments", "median_proposals", "IQR", "median_topics", "cfr_pct"]]
    tab.to_csv(OUT / "table1_submission_depth.csv")
    print(tab.to_string(), "\n")

    grps = [v["n"].dropna().values for _, v in g.groupby("t")
            if v["n"].notna().sum() > 1]
    F, p = f_oneway(*[np.log1p(x) for x in grps])
    dfb, dfw = len(grps) - 1, sum(len(x) for x in grps) - len(grps)
    print(f"ANOVA on log1p counts: F({dfb},{dfw}) = {F:.1f}, p = {p:.1e}")

    o = g[g["t"].isin(ORG)]["n"].dropna()
    i = g[g["t"] == "IND"]["n"].dropna()
    _, pu = mannwhitneyu(o, i, alternative="two-sided")
    print(f"organized median {o.median()} vs individuals {i.median()}, "
          f"Mann-Whitney p = {pu:.1e}")

    names, ps = [], []
    for ct in ORG:
        x = g[g["t"] == ct]["n"].dropna()
        if len(x) > 1:
            names.append(ct)
            ps.append(mannwhitneyu(x, i, alternative="two-sided")[1])
    rej, padj, _, _ = multipletests(ps, method="fdr_bh")
    print("pairwise vs individuals (BH-FDR adjusted):")
    for nm, pa, r in zip(names, padj, rej):
        print(f"  {nm}: p_adj = {pa:.1e} {'sig' if r else 'ns'}")
    print("all significant:", bool(all(rej)))


if __name__ == "__main__":
    main()
