#!/usr/bin/env python3
"""
Audit duplicate-comment consolidation in the publicly posted record for docket
HHS-ONC-2026-0001.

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
    output/docket_audit/SUMMARY.txt             paste-ready public-record audit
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

# ---- 3. summarize the publicly posted record ----
# duplicateComments is the number of additional duplicate submissions attached
# to a posted record, so every posted record contributes one represented
# submission before its duplicates are added.
dup = pd.to_numeric(df["duplicateComments"], errors="coerce").fillna(0)
additional_duplicates = int(dup.sum())
represented = len(df) + additional_duplicates
campaigns = df[dup > 0].copy()
campaigns["duplicateComments"] = dup[dup > 0]
campaigns = campaigns.sort_values("duplicateComments", ascending=False)

lines = [
    f"PUBLIC DOCKET AUDIT: {DOCKET}",
    "",
    f"Publicly posted comments:               {len(df):,}",
    f"Additional duplicates reported by API: {additional_duplicates:,}",
    f"Submissions represented by posted set: {represented:,}",
    "  (one per posted record, plus its reported duplicate comments)",
    "",
    f"Posted comments with duplicates: {len(campaigns)}",
]
if len(campaigns):
    lines.append("")
    lines.append("Largest consolidated campaigns:")
    for _, r in campaigns.head(15).iterrows():
        who = r["organization"] or r["submitterName"] or "(no name)"
        lines.append(f"  {int(r['duplicateComments']):>6,}  {str(r['title'])[:60]}  [{who[:30]}]")
else:
    lines.append("")
    lines.append("No posted comment reports additional duplicate submissions.")

lines += [
    "",
    "SCOPE:",
    "  This audit describes the complete publicly posted record and any duplicate",
    "  submissions reported for those records. It does not estimate or infer an",
    "  unpublished total of submissions received by the agency.",
]

txt = "\n".join(lines)
(OUT / "SUMMARY.txt").write_text(txt)
print("\n" + txt)
print(f"\nWritten to {OUT}")
