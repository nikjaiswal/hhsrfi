# Quantitative claim audit: manuscript vs repository
Every checkable numeric claim re-derived from repo data.

## VERIFIED (reproduce exactly)

| Claim family | Manuscript | Repo | Status |
|---|---|---|---|
| Corpus n | 446 coded (447 rows, 1 no text) | 446 / 447 | OK |
| Commenter counts | HIT 124, IND 88, ADV 77, MPS 54, HSP 47, AIC 22, POL 11, PAY 10, TEC 8, LAB 5 | identical | OK |
| Industry / advocacy n | 154 / 77 | 154 / 77 | OK |
| Table 3 oversight | chi2=34.4, p=3e-8; H1 9/46; H2 89/51 | identical | OK |
| Table 3 regulation | chi2=46.6, p=2e-9; R1 10/50; R3 45/17 | identical | OK |
| Table 3 liability | chi2=19.0, p=8e-4; L1 2/21; L4 30/12 | identical | OK |
| Table 3 null axes | reimb p=0.19; interop p=0.46 | identical | OK |
| Evaluation | E3 81/81; chi2=9.8, p=4.3e-2 | identical | OK |
| Reliability kappa | 0.70 / 0.75 / 0.74 | 0.697 / 0.750 / 0.744 | OK |
| Preference index | HIT L4 1.6x; ADV R1 1.8x; ADV D3 1.9x | 1.585 / 1.807 / 1.872 | OK |
| RFI coverage range | 35.0% (Q10) to 52.2% (Q1) | identical | OK |
| Coalition profiles | CP 10.5 prop / 42.9% CFR; SU 5.7; LE 4.8 / 20.2% | 10.54 / 0.429 / 5.66 / 4.78 / 0.202 | OK |
| Coalition modal stances | CP H2/R2/E3; SU H1/R1/E3 | identical | OK |
| LE "not addressed" modal on every axis | asserted | true on all 6 | OK |
| LE address rate | 42.6% | 0.426 | OK |
| Cosignatory range | 15 briefs, 90,000-795,000 | 15, 90,000-795,000 | OK |
| Named briefs | CTA 795k, GCI 400k, MGMA 350k, APA 190k | identical | OK |
| Bootstrap ARI k=3 | 0.80, CI 0.33-0.97 | 0.805, CI 0.326-0.974 | OK |
| Cross-algorithm ARI | KMeans-Ward 0.61, KMeans-GMM 0.26 | 0.6111 / 0.2603 | OK |

## CORRECTED IN v0.14 / v0.15

| Claim | Manuscript said | Repo says | Action |
|---|---|---|---|
| Proposal medians | HSP 14, HIT 13, AIC 12, MPS 11, ADV 5, IND 3 | 10.0 / 9.5 / 10.0 / 8.0 / 8.0 / 3.5 | rewritten from data |
| ANOVA F | F(9,436)=14.2, p<1e-19 | F(9,436)=15.5, p=5e-22 | corrected |
| Corpus median proposals | 7 | 8.0 | corrected |
| CFR: societies vs individuals | 51% vs 4%, "12-fold" | 20.4% vs 10.2% | claim deleted, replaced |
| Topic engagement | organized 12-14, individuals ~6 | 12 vs 5.5 | corrected |
| Silhouette k=2 vs k=3 | 0.27 vs 0.17 | 0.187 vs 0.175 | corrected (favors k=3) |
| Large briefs all in Coalition I | "every one" | 13 of 15 (Teladoc in SU, Cityblock in LE) | corrected |
| Feature dimension | 41-dimensional | 35 | corrected earlier |
| Pairwise test | Wilcoxon | independent groups | changed to Mann-Whitney |

## UNRESOLVED

1. **Coalition n drift.** Stored artifacts (`coalition_profiles.csv`, `rfi_x_coalition.csv`,
   `coalition_assignments.csv` header) use 226/91/129, matching the manuscript. A live re-run
   of `analysis/coalitions.py` produces 225/92/129. One comment moves between Comprehensive
   Pragmatists and Selective Universalists. Cause is likely a scikit-learn version difference
   in KMeans despite random_state=42. Pin the sklearn version in requirements and re-run once
   to lock, or state the tolerance.

2. **ADV D3 preference index rests on n=3.** The 1.9x over-endorsement of patient-controlled
   data flows is computed from 3 comments out of 42 addressing the axis. Statistically fragile.
   Recommend dropping it or reporting the raw count alongside.

## NOT AUDITED (not numeric or not reproducible from repo)

- Reference list (all [TBD:] placeholders)
- Representative comment excerpt quotations (verbatim text, not recomputed)
- Regression coefficients in `multinomial_logit_with_bootstrap_ci.csv` (not cited numerically in text)
