#!/usr/bin/env python3
"""
Reconcile the 7,330 "received" vs 447 "posted" gap on docket HHS-ONC-2026-0001.

Queries the regulations.gov v4 API for every posted comment, pulls each one's
detail record, and reports how many identical submissions each posted comment
represents (the `duplicateComments` field). That tells you how much of the gap
is mass-mail deduplication versus withheld submissions.

Get a free API key in ~30 seconds at https://api.data.gov/signup/

Usage:
    export REGULATIONS_API_KEY=your_key
    python check_docket_counts.py

Outputs:
    output/docket_audit/posted_comments.csv     one row per posted comment
    output/docket_audit/SUMMARY.txt             paste-ready reconciliation
"""
from __future__ import annotations
import os
import sys
import time
from pathlib import Path

try:
    import requests
    import pandas as pd
except ImportError:
    sys.exit("Run first:\n\n    pip install requests pandas\n")

DOCKET = "HHS-ONC-2026-0001"
BASE = "https://api.regulations.gov/v4"
OUT = Path("output/docket_audit")
OUT.mkdir(parents=True, exist_ok=True)

KEY = os.environ.get("REGULATIONS_API_KEY")
if not KEY:
    sys.exit("Set your key first:\n\n    export REGULATIONS_API_KEY=...\n\n"
             "Free key: https://api.data.gov/signup/")


def get(url, **params):
    """GET with retry on rate limit."""
    params["api_key"] = KEY
    for attempt in range(6):
        r = requests.get(url, params=params, timeout=60)
        if r.status_code == 429:
            wait = 60 * (attempt + 1)
            print(f"    rate limited, sleeping {wait}s")
            time.sleep(wait)
            continue
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.json()
    raise RuntimeError("repeatedly rate limited")


# ---- 1. list every posted comment in the docket ----
print(f"Listing posted comments for {DOCKET} ...")
ids, page = [], 1
while True:
    js = get(f"{BASE}/comments",
             **{"filter[docketId]": DOCKET,
                "page[size]": 250,
                "page[number]": page,
                "sort": "lastModifiedDate"})
    batch = js.get("data", [])
    ids += [d["id"] for d in batch]
    total = js.get("meta", {}).get("totalElements")
    print(f"  page {page}: {len(batch)} (running total {len(ids)} of {total})")
    if not js.get("meta", {}).get("hasNextPage"):
        break
    page += 1

print(f"\nPosted comments found: {len(ids)}")

# ---- 2. detail record for each (duplicateComments lives here) ----
print("Fetching detail records (this is the slow part) ...")
rows = []
for i, cid in enumerate(ids, 1):
    js = get(f"{BASE}/comments/{cid}")
    if not js:
        continue
    a = js["data"]["attributes"]
    rows.append({
        "id": cid,
        "title": a.get("title"),
        "organization": a.get("organization"),
        "submitterName": " ".join(filter(None, [a.get("firstName"), a.get("lastName")])),
        "postedDate": a.get("postedDate"),
        "duplicateComments": a.get("duplicateComments"),
        "documentType": a.get("documentType"),
        "withdrawn": a.get("withdrawn"),
    })
    if i % 25 == 0 or i == len(ids):
        print(f"  {i}/{len(ids)}")

df = pd.DataFrame(rows)
df.to_csv(OUT / "posted_comments.csv", index=False)

# ---- 3. reconcile ----
dup = pd.to_numeric(df["duplicateComments"], errors="coerce").fillna(1)
represented = int(dup.sum())
campaigns = df[dup > 1].copy()
campaigns["duplicateComments"] = dup[dup > 1]
campaigns = campaigns.sort_values("duplicateComments", ascending=False)

RECEIVED = 7330
lines = [
    f"DOCKET RECONCILIATION: {DOCKET}",
    "",
    f"Agency-reported comments received:      {RECEIVED:,}",
    f"Comments posted to the docket:          {len(df):,}",
    f"Submissions represented by posted set:  {represented:,}",
    f"  (sum of duplicateComments; a posted campaign copy carries its own count)",
    f"Unexplained gap:                        {RECEIVED - represented:,}",
    "",
    f"Posted comments representing >1 submission: {len(campaigns)}",
]
if len(campaigns):
    lines.append("")
    lines.append("Largest consolidated campaigns:")
    for _, r in campaigns.head(15).iterrows():
        who = r["organization"] or r["submitterName"] or "(no name)"
        lines.append(f"  {int(r['duplicateComments']):>6,}  {str(r['title'])[:60]}  [{who[:30]}]")
else:
    lines.append("")
    lines.append("No posted comment reports duplicateComments > 1.")
    lines.append("The gap is therefore NOT explained by posted campaign consolidation.")
    lines.append("Likely causes: submissions withheld as out of scope or duplicative,")
    lines.append("or the received count includes submissions never posted.")

lines += [
    "",
    "HOW TO USE THIS:",
    "  If represented ~= 7,330, the gap is deduplication and you can state the",
    "  campaign size precisely.",
    "  If represented ~= 447, the withheld submissions are simply not in the public",
    "  record and you can only state that you analyzed the complete POSTED record.",
]

txt = "\n".join(lines)
(OUT / "SUMMARY.txt").write_text(txt)
print("\n" + txt)
print(f"\nWritten to {OUT}")
