# Quantitative claim audit: manuscript vs repository
Every checkable numeric claim re-derived from repo data.

## VERIFIED (reproduce exactly)

| Claim family | Manuscript | Repo | Status |
|---|---|---|---|
| Corpus n | 446 coded (447 rows, 1 no text) | 446 / 447 | OK |
| Commenter counts | HIT 124, IND 88, ADV 77, MPS 54, HSP 47, AIC 22, POL 11, PAY 10, TEC 8, LAB 5 | identical | OK |
| Primary comparison n | industry 154 / ADV+IND 165 | 154 / 165 | OK |
| Table 3 oversight | chi2=53.4, p=1.5e-11; H1 9/49; H2 89/46 | identical | OK |
| Table 3 regulation | chi2=63.1, p=6.5e-13; R1 10/52; R3 46/20 | identical | OK |
| Table 3 liability | chi2=18.6, p=9.5e-4; L1 2/20; L4 30/14 | identical | OK |
| Table 3 reimbursement | p=0.27 | identical | OK |
| Table 3 interoperability | p=0.049, BH q=0.059 | identical | nominal only |
| Table 3 evaluation | E3 81/70; chi2=22.1, p=1.9e-4 | identical | OK |
| Advocacy-only sensitivity | n=77; evaluation p=0.043, BH q=0.065 | identical | separate estimand |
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
| Silhouette k=2 vs k=3 | 0.27 vs 0.17 | 0.187 vs 0.175 | corrected (numerically favors k=2) |
| Large briefs all in Coalition I | "every one" | 13 of 15 (Teladoc in SU, Cityblock in LE) | corrected |
| Feature dimension | 41-dimensional | 35 | corrected earlier |
| Pairwise test | Wilcoxon | independent groups | changed to Mann-Whitney |

## RESOLVED REPRODUCIBILITY ISSUE

The manuscript's primary outputs now use the released canonical 226/91/129 assignment file
rather than silently replacing it on a fresh fit. `scikit-learn==1.6.1` is pinned, and the
cross-model script sorts rows by comment ID before KMeans. Newly fitted assignments remain
sensitivity results because software and row-order changes can alter KMeans initialization.

## UNRESOLVED

1. **ADV D3 preference index rests on n=3.** The 1.9x over-endorsement of patient-controlled
   data flows is computed from 3 comments out of 42 addressing the axis. Statistically fragile.
   Recommend dropping it or reporting the raw count alongside.

## NOT AUDITED (not numeric or not reproducible from repo)

- Reference list (all [TBD:] placeholders)
- Representative comment excerpt quotations (verbatim text, not recomputed)
- Regression coefficients in `multinomial_logit_with_bootstrap_ci.csv` (not cited numerically in text)
