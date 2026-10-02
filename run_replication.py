#!/usr/bin/env python3
"""
FULL-CORPUS CROSS-MODEL REPLICATION.

One command. Re-codes all 446 comments with a second-vendor model, then re-runs
the clustering and the industry-vs-advocacy comparison on those codes and shows
everything side by side with the canonical Claude results.

    export OPENAI_API_KEY=sk-...
    python run_replication.py

That is it. The run resumes if interrupted, so you can stop and restart freely.

Options you probably do not need:
    --model gpt-4o        second model (default gpt-4o)
    --provider openai     openai | gemini
    --subsample           only the 30-comment subsample (cheap smoke test)
    --workers 6           parallel API calls
    --yes                 skip the cost confirmation prompt
    --analyze-only        skip extraction, just re-run analysis on existing codes

Outputs land in output/cross_model/:
    run_metadata.json           provider/model/prompt/schema provenance
    second_model_codes.jsonl     raw extractions (resume file)
    second_model_codes.csv       tidy codes
    agreement_table.csv          per-variable kappa + % agreement
    coalition_comparison.csv     coalition sizes, both models
    table3_comparison.csv        primary 154-vs-165 comparison, both models
    table3_advocacy_only_sensitivity.csv  industry-vs-advocacy sensitivity
    REPLICATION_SUMMARY.txt      paste-ready summary
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# ---------- dependency check (fail fast, tell the user exactly what to run) ----------
_MISSING = []
try:
    import pandas as pd
except ImportError:
    _MISSING.append("pandas")
try:
    import numpy as np
except ImportError:
    _MISSING.append("numpy")
try:
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.metrics import cohen_kappa_score, adjusted_rand_score
except ImportError:
    _MISSING.append("scikit-learn")
try:
    from scipy.stats import chi2_contingency
except ImportError:
    _MISSING.append("scipy")

if _MISSING:
    print("Missing packages. Run this, then re-run the script:\n")
    print(f"    pip install {' '.join(sorted(set(_MISSING)))} openai\n")
    sys.exit(1)

from models import CommentExtraction            # noqa: E402
from prompt import SYSTEM_PROMPT, build_user_prompt  # noqa: E402
from utils import get_analyzable_text            # noqa: E402

INPUT_CSV = ROOT / "output" / "comments_with_codes.csv"
SUBSAMPLE_JSON = ROOT / "output" / "stochastic_robustness" / "subsample_ids.json"
VALIDATION_MANIFEST = ROOT / "validation" / "v2_sample_manifest.json"
REVIEWER_A = ROOT / "validation" / "v2_reviewer_a.csv"
REVIEWER_B = ROOT / "validation" / "v2_reviewer_b.csv"
OUT_DIR = ROOT / "output" / "cross_model"
OUT_DIR.mkdir(parents=True, exist_ok=True)
JSONL = OUT_DIR / "second_model_codes.jsonl"
RUN_METADATA = OUT_DIR / "run_metadata.json"
PRIMARY_MODEL_LABEL = "Claude Sonnet 4.6"

POSITION_VARS = ["pos_oversight", "pos_regulation", "pos_liability",
                 "pos_reimbursement", "pos_interoperability", "pos_evaluation"]
POSITION_NULL = {"pos_oversight": "H0", "pos_regulation": "R0", "pos_liability": "L0",
                 "pos_reimbursement": "P0", "pos_interoperability": "D0",
                 "pos_evaluation": "E0"}
CATEGORICAL_VARS = POSITION_VARS + ["commenter_type", "evidence_type", "has_cfr_citation"]
INDUSTRY = ["AIC", "HIT", "TEC"]
TOOL_SCHEMA = CommentExtraction.model_json_schema()

# GPT-4o pricing, USD per 1M tokens
PRICE_IN, PRICE_OUT = 2.50, 10.00


def _s(v) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return ""
    s = str(v).strip()
    if s == "":
        return ""
    # Numeric-looking values ("1.0", "8.0") must not be split on the decimal point.
    try:
        f = float(s)
        return str(int(f)) if f == int(f) else s
    except ValueError:
        pass
    # Enum reprs like "OversightPosition.H2" -> "H2"
    return s.split(".")[-1] if "." in s else s


# ---------------------- second-model callers ----------------------
def call_openai(model, system, user):
    from openai import OpenAI
    client = OpenAI()
    resp = client.chat.completions.create(
        model=model, temperature=1.0,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}],
        tools=[{"type": "function", "function": {
            "name": "extract_comment_data",
            "description": "Extract structured variables from the public comment.",
            "parameters": TOOL_SCHEMA}}],
        tool_choice={"type": "function", "function": {"name": "extract_comment_data"}},
    )
    return json.loads(resp.choices[0].message.tool_calls[0].function.arguments)


def call_gemini(model, system, user):
    import google.generativeai as genai
    genai.configure(api_key=os.environ["GOOGLE_API_KEY"])
    gm = genai.GenerativeModel(
        model_name=model, system_instruction=system,
        generation_config={"temperature": 1.0,
                           "response_mime_type": "application/json",
                           "response_schema": TOOL_SCHEMA})
    return json.loads(gm.generate_content(user).text)


def call_anthropic(model, system, user):
    import anthropic
    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
    resp = client.messages.create(
        model=model,
        max_tokens=4096,
        temperature=1.0,
        system=system,
        messages=[{"role": "user", "content": user}],
        tools=[{"name": "extract_comment_data",
                "description": "Extract structured variables from the public comment.",
                "input_schema": TOOL_SCHEMA}],
        tool_choice={"type": "tool", "name": "extract_comment_data"},
    )
    for block in resp.content:
        if block.type == "tool_use":
            return block.input
    raise RuntimeError("no tool_use block returned")


CALLERS = {"openai": call_openai, "gemini": call_gemini, "anthropic": call_anthropic}

# USD per 1M tokens (input, output). Update if vendor pricing changes.
PRICING = {
    "gpt-4o": (2.50, 10.00),
    "gpt-5": (2.50, 10.00),
    "gemini-2.5-pro": (1.25, 10.00),
    "claude-opus-4-8": (15.00, 75.00),
    "claude-sonnet-5": (3.00, 15.00),
    "claude-haiku-4-5-20251001": (1.00, 5.00),
}

DEFAULT_MODELS = {
    "openai": "gpt-4o",
    "gemini": "gemini-2.5-pro",
    "anthropic": "claude-sonnet-4-6",
}


def price_for(model):
    for k, v in PRICING.items():
        if model.startswith(k) or k.startswith(model):
            return v
    return (PRICE_IN, PRICE_OUT)


def prompt_metadata() -> dict:
    """Return stable identifiers for the coding prompt and output schema."""
    schema_json = json.dumps(TOOL_SCHEMA, sort_keys=True, separators=(",", ":"))
    return {
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        "user_prompt_builder": "prompt.build_user_prompt",
        "tool_schema_sha256": hashlib.sha256(schema_json.encode("utf-8")).hexdigest(),
    }


def load_run_metadata() -> dict | None:
    if not RUN_METADATA.exists():
        return None
    try:
        return json.loads(RUN_METADATA.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        sys.exit(f"Cannot read {RUN_METADATA}: {exc}")


def ensure_run_metadata(args) -> dict:
    """Create or validate provenance before writing any extraction rows."""
    expected = {
        "provider": args.provider,
        "model": args.model,
        **prompt_metadata(),
    }
    existing = load_run_metadata()
    if existing is None:
        if JSONL.exists() and JSONL.stat().st_size:
            sys.exit(
                f"Existing codes in {JSONL} have no run metadata. Do not append or infer "
                "their model. Archive them and rerun extraction to establish provenance."
            )
        metadata = {
            **expected,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        RUN_METADATA.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        return metadata

    mismatches = [
        key for key, value in expected.items()
        if existing.get(key) != value
    ]
    if mismatches:
        sys.exit(
            "Existing run metadata does not match this request for: "
            + ", ".join(mismatches)
            + ". Use a separate output directory or archive the existing run."
        )
    return existing


def second_model_label() -> str:
    """Label saved codes only from their persisted provenance."""
    metadata = load_run_metadata()
    if not metadata:
        return "unverified second-model run"
    provider = metadata.get("provider") or "unknown provider"
    model = metadata.get("model") or "unknown model"
    return f"{provider} {model}"


def flatten(e: dict) -> dict:
    pos = e.get("positions", {}) or {}
    supp = e.get("supplementary", {}) or {}
    out = {v: pos.get(v) for v in POSITION_VARS}
    out.update({
        "commenter_type": e.get("commenter_type"),
        "evidence_type": supp.get("evidence_type"),
        "has_cfr_citation": supp.get("has_cfr_citation"),
        "n_proposals": supp.get("n_proposals"),
    })
    return out


# ---------------------- extraction ----------------------
def run_extraction(df, ids, args):
    run_meta = ensure_run_metadata(args)
    done = set()
    if JSONL.exists():
        for line in JSONL.read_text().splitlines():
            try:
                done.add(json.loads(line)["id"])
            except Exception:
                pass
    todo = [i for i in ids if i not in done]
    if not todo:
        print(f"All {len(ids)} comments already coded. Skipping extraction.")
        return

    # cost estimate
    chars = sum(len(get_analyzable_text(df.loc[i].to_dict())) for i in todo)
    tok_in = chars / 4 + len(todo) * 1500
    tok_out = len(todo) * 600
    p_in, p_out = price_for(args.model)
    cost = tok_in / 1e6 * p_in + tok_out / 1e6 * p_out
    print(f"\nTo code: {len(todo)} comments ({len(done)} already done)")
    print(f"Estimated cost with {args.model}: ~${cost:.2f}")
    if not args.yes:
        if input("Proceed? [y/N] ").strip().lower() not in ("y", "yes"):
            sys.exit("Aborted.")

    caller = CALLERS[args.provider]
    lock = threading.Lock()
    counter = {"ok": 0, "fail": 0}
    t0 = time.time()

    def work(cid):
        row = df.loc[cid].to_dict()
        text = get_analyzable_text(row) or "[No content in submission.]"
        user = build_user_prompt(cid, (row.get("organization") or "").strip(), text)
        for attempt in range(5):
            try:
                rec = flatten(caller(args.model, SYSTEM_PROMPT, user))
                rec["id"] = cid
                rec["_meta"] = {
                    "provider": run_meta["provider"],
                    "model": run_meta["model"],
                    "system_prompt_sha256": run_meta["system_prompt_sha256"],
                    "user_prompt_sha256": hashlib.sha256(user.encode("utf-8")).hexdigest(),
                    "tool_schema_sha256": run_meta["tool_schema_sha256"],
                    "extracted_at": datetime.now(timezone.utc).isoformat(),
                }
                with lock:
                    with open(JSONL, "a") as f:
                        f.write(json.dumps(rec) + "\n")
                    counter["ok"] += 1
                    n = counter["ok"] + counter["fail"]
                    if n % 10 == 0 or n == len(todo):
                        el = time.time() - t0
                        print(f"  {n}/{len(todo)}  ok={counter['ok']} fail={counter['fail']}  "
                              f"{el/60:.1f} min elapsed")
                return
            except Exception as e:  # noqa: BLE001
                msg = str(e)
                if "429" in msg or "rate" in msg.lower():
                    time.sleep(20 * (attempt + 1))
                    continue
                if attempt == 4:
                    with lock:
                        counter["fail"] += 1
                        print(f"  FAILED {cid}: {msg[:120]}")
                    return
                time.sleep(3 * (attempt + 1))

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(work, todo))
    print(f"\nExtraction done. ok={counter['ok']} fail={counter['fail']}")


# ---------------------- analysis ----------------------
def cluster_and_label(codes: pd.DataFrame) -> pd.Series:
    """Replicate analysis/coalitions.py: one-hot, KMeans k=3, label by engagement profile."""
    # KMeans initialization is row-order sensitive even with random_state fixed.
    # Stable comment-ID order makes independent model runs directly reproducible.
    codes = codes.sort_index()
    pos = pd.DataFrame({v: codes[v].apply(_s) for v in POSITION_VARS}, index=codes.index)
    X = OneHotEncoder(sparse_output=False, handle_unknown="ignore").fit_transform(pos.values)
    lab = KMeans(n_clusters=3, n_init=100, random_state=42).fit_predict(X)
    meta = []
    for c in range(3):
        sub = pos[lab == c]
        rates = [(sub[v] != POSITION_NULL[v]).mean() for v in POSITION_VARS]
        meta.append({"c": c, "mean": float(np.mean(rates)),
                     "oversight": rates[0], "reimb": rates[3]})
    by_rate = sorted(meta, key=lambda m: -m["mean"])
    names = {by_rate[0]["c"]: "Comprehensive Pragmatists"}
    rest = [m for m in meta if m["c"] != by_rate[0]["c"]]
    restrictive = max(rest, key=lambda m: m["oversight"] - m["reimb"])
    limited = [m for m in rest if m["c"] != restrictive["c"]][0]
    names[restrictive["c"]] = "Selective Universalists"
    names[limited["c"]] = "Limited Engagement"
    return pd.Series([names[c] for c in lab], index=codes.index)


def head_to_head(
    codes: pd.DataFrame,
    types: pd.Series,
    comparison_codes=("ADV", "IND"),
):
    """Industry vs a defined comparison group among commenters addressing an axis."""
    ind = codes[types.isin(INDUSTRY)]
    adv = codes[types.isin(comparison_codes)]
    rows, tests = [], []
    for v in POSITION_VARS:
        na = POSITION_NULL[v]
        gi = ind[v].apply(_s); gi = gi[gi != na]
        ga = adv[v].apply(_s); ga = ga[ga != na]
        stances = sorted(set(gi) | set(ga))
        if len(stances) >= 2 and len(gi) and len(ga):
            tab = np.array([[(gi == s).sum() for s in stances],
                            [(ga == s).sum() for s in stances]])
            keep = tab.sum(axis=0) > 0
            try:
                chi2, p, _, _ = chi2_contingency(tab[:, keep])
            except Exception:
                chi2, p = float("nan"), float("nan")
        else:
            chi2, p = float("nan"), float("nan")
        tests.append({"axis": v, "ind_n": len(gi), "adv_n": len(ga),
                      "chi2": round(chi2, 1), "p": p})
        for s in stances:
            pi = 100 * (gi == s).mean() if len(gi) else 0
            pa = 100 * (ga == s).mean() if len(ga) else 0
            rows.append({"axis": v, "stance": s, "ind_pct": round(pi),
                         "adv_pct": round(pa), "delta": round(pi - pa)})
    return pd.DataFrame(rows), pd.DataFrame(tests)


def analyze(df, args):
    if not JSONL.exists():
        sys.exit("No extractions found. Run without --analyze-only first.")
    second = pd.DataFrame([json.loads(l) for l in JSONL.read_text().splitlines()])
    second = second.drop_duplicates(subset="id", keep="last").set_index("id").sort_index()
    second.to_csv(OUT_DIR / "second_model_codes.csv")
    idx = sorted(i for i in second.index if i in df.index)
    second, claude = second.loc[idx], df.loc[idx]
    print(f"\nAnalyzing {len(idx)} comments coded by both models.")

    # 1. per-variable agreement
    rows = []
    for v in CATEGORICAL_VARS:
        a = claude[f"coded_{v}"].apply(_s).values
        b = second[v].apply(_s).values
        try:
            k = cohen_kappa_score(a, b)
        except Exception:
            k = float("nan")
        rows.append({"variable": v, "n": len(a),
                     "pct_agreement": round(100 * (a == b).mean(), 1),
                     "cohen_kappa": round(k, 3)})
    a = pd.to_numeric(claude["coded_n_proposals"], errors="coerce")
    b = pd.to_numeric(second["n_proposals"], errors="coerce")
    ok = a.notna() & b.notna()
    rows.append({"variable": "n_proposals", "n": int(ok.sum()),
                 "pct_agreement": round(100 * (a[ok] == b[ok]).mean(), 1),
                 "cohen_kappa": f"within1={round(100*((a[ok]-b[ok]).abs()<=1).mean(),1)}%"})
    agree = pd.DataFrame(rows)
    agree.to_csv(OUT_DIR / "agreement_table.csv", index=False)
    pos_k = [r["cohen_kappa"] for r in rows
             if r["variable"] in POSITION_VARS and isinstance(r["cohen_kappa"], float)]
    mean_k = round(float(np.mean(pos_k)), 3) if pos_k else float("nan")

    # 2. coalition replication
    claude_pos = pd.DataFrame({v: claude[f"coded_{v}"] for v in POSITION_VARS}, index=idx)
    coal_claude = cluster_and_label(claude_pos)
    coal_second = cluster_and_label(second)
    ari = adjusted_rand_score(coal_claude.values, coal_second.values)
    comp = pd.DataFrame({"claude": coal_claude.value_counts(),
                         "second_model": coal_second.value_counts()}).fillna(0).astype(int)
    comp.to_csv(OUT_DIR / "coalition_comparison.csv")

    # 3. Primary Table 3 replication: industry vs advocacy organizations plus
    # individuals (the prespecified 154-vs-165 comparison in the primary corpus).
    t3_c, tests_c = head_to_head(claude_pos, claude["coded_commenter_type"].apply(_s))
    t3_s, tests_s = head_to_head(second, second["commenter_type"].apply(_s))
    merged = t3_c.merge(t3_s, on=["axis", "stance"], how="outer",
                        suffixes=("_claude", "_second")).fillna(0)
    merged.to_csv(OUT_DIR / "table3_comparison.csv", index=False)

    # Separate sensitivity estimand: industry vs advocacy organizations alone.
    adv_only_rows, adv_only_tests = head_to_head(
        claude_pos,
        claude["coded_commenter_type"].apply(_s),
        comparison_codes=("ADV",),
    )
    adv_only_rows.merge(
        adv_only_tests,
        on="axis",
        how="left",
    ).to_csv(OUT_DIR / "table3_advocacy_only_sensitivity.csv", index=False)

    # 3b. SENSITIVITY: second model's commenter_type + Claude's positions.
    # Pre-specified principle: each variable coded by whichever instrument agreed
    # more closely with human review. The second model classified commenter type
    # better; the primary model coded positions better.
    t3_sub, tests_sub = head_to_head(claude_pos, second["commenter_type"].apply(_s))

    # 3c. MOBILIZATION ORDERING: does the depth ranking across stakeholder types
    # survive under the second model's proposal counts? Absolute counts may differ;
    # what matters for the finding is the ordering and the organized/individual gap.
    from scipy.stats import spearmanr, kruskal, mannwhitneyu

    ORG = ["MPS", "HSP", "HIT", "AIC", "TEC", "PAY", "LAB", "POL", "ADV"]
    ctypes = claude["coded_commenter_type"].apply(_s)
    np_c = pd.to_numeric(claude["coded_n_proposals"], errors="coerce")
    np_s = pd.to_numeric(second["n_proposals"], errors="coerce")

    med = pd.DataFrame({"type": ctypes, "primary": np_c.values, "second": np_s.values})
    med = med[med["type"] != ""]
    grp = med.groupby("type").agg(n=("primary", "size"),
                                  primary_med=("primary", "median"),
                                  second_med=("second", "median"))
    grp = grp[grp["n"] >= 5].sort_values("primary_med", ascending=False)
    rho, prho = spearmanr(grp["primary_med"], grp["second_med"])
    grp.to_csv(OUT_DIR / "mobilization_ordering.csv")

    def org_ind_gap(col):
        o = med[med["type"].isin(ORG)][col].dropna()
        i = med[med["type"] == "IND"][col].dropna()
        if len(o) < 2 or len(i) < 2:
            return None
        u, p = mannwhitneyu(o, i, alternative="greater")
        return float(o.median()), float(i.median()), p

    gap_c, gap_s = org_ind_gap("primary"), org_ind_gap("second")
    k_c = kruskal(*[g["primary"].dropna().values for _, g in med.groupby("type")
                    if g["primary"].notna().sum() >= 2])
    k_s = kruskal(*[g["second"].dropna().values for _, g in med.groupby("type")
                    if g["second"].notna().sum() >= 2])

    KEY = [("pos_oversight", "H1"), ("pos_oversight", "H2"),
           ("pos_regulation", "R1"), ("pos_liability", "L4"),
           ("pos_evaluation", "E3")]
    lines = []
    lines.append(f"CROSS-MODEL REPLICATION: {second_model_label()} vs {PRIMARY_MODEL_LABEL}")
    lines.append(f"Comments coded by both models: {len(idx)}")
    lines.append("")
    lines.append("1. PER-VARIABLE AGREEMENT")
    lines.append(agree.to_string(index=False))
    lines.append(f"\nMean kappa across six position axes: {mean_k}")
    lines.append("")
    lines.append("2. COALITION STRUCTURE REPLICATION")
    lines.append(comp.to_string())
    lines.append(f"\nAdjusted Rand index between the two coalition solutions: {ari:.3f}")
    lines.append("(ARI 1.0 = identical partitions; >0.5 = strong structural replication)")
    if ari >= 0.5:
        lines.append("Interpretation: the coalition partition shows strong structural replication.")
    else:
        lines.append("Interpretation: the coalition partition does NOT show strong structural replication.")
    lines.append("")
    lines.append("3. INDUSTRY vs ADVOCACY+INDIVIDUALS, KEY STANCES (% addressing)")
    lines.append(f"{'axis':22s}{'stance':7s}{'Primary ind/cmp':>18s}{'Second ind/cmp':>18s}")
    for ax, st in KEY:
        r = merged[(merged.axis == ax) & (merged.stance == st)]
        if len(r):
            r = r.iloc[0]
            lines.append(f"{ax:22s}{st:7s}"
                         f"{int(r.ind_pct_claude):>8d}/{int(r.adv_pct_claude):<9d}"
                         f"{int(r.ind_pct_second):>8d}/{int(r.adv_pct_second):<9d}")
    lines.append("")
    lines.append("3b. SENSITIVITY: stakeholder groups from the second model,")
    lines.append("    positions from the primary model (best instrument per variable)")
    lines.append(f"{'axis':22s}{'stance':7s}{'primary ind/cmp':>18s}{'substituted':>18s}")
    for ax, st in KEY:
        r0 = t3_c[(t3_c.axis == ax) & (t3_c.stance == st)]
        r1 = t3_sub[(t3_sub.axis == ax) & (t3_sub.stance == st)]
        if len(r0) and len(r1):
            r0, r1 = r0.iloc[0], r1.iloc[0]
            lines.append(f"{ax:22s}{st:7s}"
                         f"{int(r0.ind_pct):>8d}/{int(r0.adv_pct):<9d}"
                         f"{int(r1.ind_pct):>8d}/{int(r1.adv_pct):<9d}")
    lines.append("  Axis-level tests under substitution:")
    for _, r in tests_sub.iterrows():
        p = r['p']
        ps = "nan" if pd.isna(p) else f"{p:.1e}"
        lines.append(f"    {r['axis']:22s} chi2={r['chi2']:>6}  p={ps}")
    lines.append("")
    lines.append("3c. MOBILIZATION ORDERING (does the depth finding survive?)")
    lines.append(f"{'type':6s}{'n':>5s}{'primary med':>13s}{'second med':>12s}")
    for t, r in grp.iterrows():
        lines.append(f"{t:6s}{int(r['n']):>5d}{r['primary_med']:>13.1f}{r['second_med']:>12.1f}")
    lines.append(f"  Spearman rho between the two median rankings: {rho:.3f} (p={prho:.1e})")
    for nm, g in (("primary", gap_c), ("second", gap_s)):
        if g:
            lines.append(f"  {nm}: organized median {g[0]:.1f} vs individuals {g[1]:.1f}, "
                         f"Mann-Whitney p={g[2]:.1e}")
    lines.append(f"  Kruskal-Wallis across stakeholder types: "
                 f"primary H={k_c.statistic:.1f} p={k_c.pvalue:.1e}; "
                 f"second H={k_s.statistic:.1f} p={k_s.pvalue:.1e}")
    lines.append("  Absolute counts may differ between models. What matters is whether")
    lines.append("  the ranking and the organized-vs-individual gap are preserved.")
    lines.append("")
    lines.append("4. AXIS-LEVEL TESTS")
    for name, t in (("Claude", tests_c), ("Second model", tests_s)):
        lines.append(f"  {name}:")
        for _, r in t.iterrows():
            p = r['p']
            ps = "nan" if pd.isna(p) else f"{p:.1e}"
            lines.append(f"    {r['axis']:22s} chi2={r['chi2']:>6}  p={ps}")
    lines.append("")
    lines.append("INTERPRETATION")
    lines.append("  Directional stakeholder gaps and mobilization ordering may be robust even")
    lines.append("  when the coalition partition is not. Do not describe coalition replication")
    lines.append("  as successful unless ARI exceeds the stated threshold. Legacy rows without")
    lines.append("  provider/model metadata remain audit evidence, not a named-model result.")

    txt = "\n".join(line.rstrip() for line in lines)
    (OUT_DIR / "REPLICATION_SUMMARY.txt").write_text(txt)
    print("\n" + txt)
    print(f"\nWritten to {OUT_DIR}")


def boot_kappa_ci(a, b, n_boot=1000, seed=42):
    """Percentile bootstrap CI for Cohen's kappa, matching the primary pipeline."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    n = len(a)
    ks = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            ks.append(cohen_kappa_score(a[idx], b[idx]))
        except Exception:
            pass
    if not ks:
        return float("nan"), float("nan")
    return float(np.percentile(ks, 2.5)), float(np.percentile(ks, 97.5))


def analyze_validation(df, args):
    """Four-way reliability on the human-validated sample.

    Reports Claude and the second model each against Reviewer A and Reviewer B,
    plus A vs B, so the second model is judged against human ground truth rather
    than against Claude.
    """
    if not JSONL.exists():
        sys.exit("No extractions found. Run without --analyze-only first.")
    second = pd.DataFrame([json.loads(l) for l in JSONL.read_text().splitlines()])
    second = second.drop_duplicates(subset="id", keep="last").set_index("id")

    ra = pd.read_csv(REVIEWER_A, dtype=str).fillna("").set_index("comment_id")
    rb = pd.read_csv(REVIEWER_B, dtype=str).fillna("").set_index("comment_id")

    idx = [i for i in second.index if i in ra.index and i in rb.index and i in df.index]
    if not idx:
        sys.exit("No overlap between extractions and reviewer files. "
                 "Did you run with --validation-sample?")
    print(f"\nComments with codes from all four raters: {len(idx)}")
    second, claude, ra, rb = second.loc[idx], df.loc[idx], ra.loc[idx], rb.loc[idx]

    VARS = POSITION_VARS + ["commenter_type", "evidence_type", "has_cfr_citation"]
    rows = []
    for v in VARS:
        if v not in ra.columns or v not in rb.columns:
            continue
        series = {
            "claude": claude[f"coded_{v}"].apply(_s).values,
            "second": second[v].apply(_s).values,
            "A": ra[v].apply(_s).values,
            "B": rb[v].apply(_s).values,
        }
        rec = {"variable": v, "n": len(idx)}
        for lo, hi in [("claude", "A"), ("claude", "B"),
                       ("second", "A"), ("second", "B"), ("A", "B")]:
            x, y = series[lo], series[hi]
            try:
                k = cohen_kappa_score(x, y)
            except Exception:
                k = float("nan")
            ci = boot_kappa_ci(x, y)
            rec[f"{lo}_vs_{hi}_kappa"] = round(k, 3)
            rec[f"{lo}_vs_{hi}_ci"] = f"{ci[0]:.2f}-{ci[1]:.2f}"
            rec[f"{lo}_vs_{hi}_pct"] = round(100 * (x == y).mean(), 1)
        rows.append(rec)

    tab = pd.DataFrame(rows)
    tab.to_csv(OUT_DIR / "validation_four_way.csv", index=False)

    posrows = tab[tab.variable.isin(POSITION_VARS)]

    def m(col):
        return round(float(posrows[col].mean()), 3)

    lines = []
    lines.append(f"FOUR-WAY RELIABILITY ON THE HUMAN-VALIDATED SAMPLE")
    lines.append(f"Second model: {second_model_label()}   n = {len(idx)}")
    lines.append("")
    hdr = f"{'variable':22s}{'Cl-A':>7s}{'Cl-B':>7s}{'2nd-A':>7s}{'2nd-B':>7s}{'A-B':>7s}"
    lines.append(hdr)
    lines.append("-" * len(hdr))
    for _, r in tab.iterrows():
        lines.append(f"{r['variable']:22s}"
                     f"{r['claude_vs_A_kappa']:>7}{r['claude_vs_B_kappa']:>7}"
                     f"{r['second_vs_A_kappa']:>7}{r['second_vs_B_kappa']:>7}"
                     f"{r['A_vs_B_kappa']:>7}")
    lines.append("-" * len(hdr))
    lines.append(f"{'MEAN (6 position axes)':22s}"
                 f"{m('claude_vs_A_kappa'):>7}{m('claude_vs_B_kappa'):>7}"
                 f"{m('second_vs_A_kappa'):>7}{m('second_vs_B_kappa'):>7}"
                 f"{m('A_vs_B_kappa'):>7}")
    lines.append("")
    lines.append("Bootstrap 95% CIs are in validation_four_way.csv.")
    lines.append("")
    lines.append("HOW TO READ THIS:")
    lines.append("  Human-human (A-B) is the ceiling for this task.")
    lines.append("  If Claude tracks the humans as closely as the humans track each")
    lines.append("  other, and the second model tracks them less closely, the coding")
    lines.append("  instrument is justified on evidence rather than assertion.")
    lines.append("  If the second model matches the humans equally well, report both")
    lines.append("  and treat the choice of model as immaterial to the findings.")

    txt = "\n".join(lines)
    (OUT_DIR / "VALIDATION_SUMMARY.txt").write_text(txt)
    print("\n" + txt)
    print(f"\nWritten to {OUT_DIR}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=list(CALLERS), default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--subsample", action="store_true")
    ap.add_argument("--validation-sample", action="store_true",
                    help="Code the 100 human-reviewed comments and report a "
                         "four-way reliability table against both reviewers.")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()

    if args.analyze_only:
        metadata = load_run_metadata()
        if metadata:
            if args.provider and args.provider != metadata.get("provider"):
                sys.exit("--provider conflicts with the saved run metadata.")
            if args.model and args.model != metadata.get("model"):
                sys.exit("--model conflicts with the saved run metadata.")
        elif args.provider or args.model:
            print("WARNING: command-line values cannot establish provenance for existing "
                  "rows; outputs will remain labeled as an unverified second-model run.")
    else:
        args.provider = args.provider or "openai"
        args.model = args.model or DEFAULT_MODELS[args.provider]
        keyvar = {"openai": "OPENAI_API_KEY",
                  "gemini": "GOOGLE_API_KEY",
                  "anthropic": "ANTHROPIC_API_KEY"}[args.provider]
        if not os.environ.get(keyvar):
            sys.exit(f"Set your key first:\n\n    export {keyvar}=...\n")

    df = pd.read_csv(INPUT_CSV, dtype=str).fillna("")
    df = df[df["id"] != ""].drop_duplicates(subset="id").set_index("id")
    if args.validation_sample:
        ids = json.loads(VALIDATION_MANIFEST.read_text())["comment_ids"]
    elif args.subsample:
        ids = json.loads(SUBSAMPLE_JSON.read_text())
    else:
        ids = [i for i in df.index if _s(df.loc[i, "coded_pos_oversight"])]
    ids = [i for i in ids if i in df.index]

    if not args.analyze_only:
        run_extraction(df, ids, args)
    if args.validation_sample:
        analyze_validation(df, args)
    else:
        analyze(df, args)


if __name__ == "__main__":
    main()
