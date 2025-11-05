#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Auto-detect families and pick the best rate per family (plus base if present).

Definition:
  - Columns are <prefix>_answer{q}; e.g.,
      base_answer1, duo_0p25_answer1, duo_0p5_answer1, keydiff_0p3_answer1, ...
  - A "family" is auto-detected from prefixes that match:  <family>_<rate>
    where <rate> matches the pattern: [0-9]+p[0-9]+  (e.g., 0p25, 0p5, 1p0).
  - 'base' (no rate) is included as a candidate for *every* family if base_answer{q} exists.

Behavior:
  - For each detected family, for every (dataset, index_in_dataset, question),
    select the candidate with the highest utility among:
       {family_<rate> for that family that exist} ∪ {base if present}
  - The number of questions (q) is automatically detected from all available *_answer{q} columns;
    no fixed or maximum q limit is imposed.
  - Write one CSV per family into --out-dir:
       <out-dir>/<family>.csv
    with columns:
       dataset,index_in_dataset,q,best_method,best_utility
    where best_method is the winning prefix (e.g., 'duo_0p5' or 'base').

Inputs:
  - Required columns: dataset, index_in_dataset
  - Optional: num_questions (per-row cap) — ignored if larger than available q’s.
  - Utilities live directly in *_answer{q} (strictly no *_utility{q} columns are expected).

Example:
  python3 best_per_family_autodetect.py \
    --answers answers.csv \
    --out-dir out_best_by_family
"""

import argparse
import os
import re
from typing import Dict, List

import numpy as np
import pandas as pd

# Matches "<prefix>_answer<q>"
ANSWER_RE = re.compile(r"^(?P<prefix>.+)_answer(?P<q>\d+)$")
# Detect a rate suffix like 0p25, 0p5, 1p0 on the *prefix* (before _answerq)
RATE_SUFFIX_RE = re.compile(r"^(?P<family>.+)_(?P<rate>[0-9]+p[0-9]+)$")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True, help="Path to CSV (utilities in *_answer{q})")
    ap.add_argument("--out-dir", required=True, help="Directory to write per-family CSVs")
    return ap.parse_args()


def build_util_map(cols: List[str]) -> Dict[str, Dict[int, str]]:
    """
    Build mapping:
      util_map[prefix][q] = column name storing the utility
    where prefix is e.g., 'base', 'duo_0p25', 'keydiff_0p7', ...
    """
    util_map: Dict[str, Dict[int, str]] = {}
    for c in cols:
        m = ANSWER_RE.match(c)
        if not m:
            continue
        prefix = m.group("prefix")   # part before _answer{q}
        q = int(m.group("q"))
        util_map.setdefault(prefix, {})[q] = c

    if not util_map:
        raise ValueError("No '<prefix>_answer{q}' columns found.")
    return util_map


def autodetect_families(util_map: Dict[str, Dict[int, str]]) -> Dict[str, List[str]]:
    """
    Auto-detect families from prefixes in util_map.

    A family is any set of prefixes that share the same <family> when the prefix
    matches '<family>_<rate>' with <rate> like '0p25'.

    Returns:
      families: { family_name -> [candidate_prefixes_present] }

    Notes:
      - 'base' (no rate) is *not* a family; but we include 'base' later as a candidate
        for *every* detected family if 'base' exists in util_map.
      - If a prefix doesn't match RATE_SUFFIX_RE and isn't 'base', we ignore it here
        (it's a standalone method without a rate). If you want, you could treat those
        as single-member families; for the "best rate per method" requirement, we focus
        on true family+rate variants.
    """
    families: Dict[str, List[str]] = {}
    for prefix in util_map.keys():
        if prefix == "base":
            continue
        m = RATE_SUFFIX_RE.match(prefix)
        if not m:
            continue
        fam = m.group("family")
        families.setdefault(fam, []).append(prefix)

    for fam in families:
        families[fam].sort()

    return families


def select_and_write_per_family(
    df: pd.DataFrame,
    util_map: Dict[str, Dict[int, str]],
    families: Dict[str, List[str]],
    out_dir: str,
):
    os.makedirs(out_dir, exist_ok=True)

    base_available = "base" in util_map
    any_written = False

    if not families:
        raise SystemExit("No families detected (no '<family>_<rate>' prefixes found). Nothing to write.")

    for fam, members in families.items():
        candidates = members.copy()
        if base_available:
            candidates = ["base"] + candidates

        if not candidates:
            print(f"⚠️  Family '{fam}': no candidates present. Skipping.")
            continue

        all_qs = sorted({q for pref in candidates for q in util_map.get(pref, {}).keys()})

        out_rows: List[Dict[str, object]] = []

        for _, row in df.iterrows():
            ds = row["dataset"]
            idx = row["index_in_dataset"]

            for q in all_qs:
                best_pref, best_u = None, -np.inf
                for pref in candidates:
                    col = util_map.get(pref, {}).get(q)
                    if not col:
                        continue
                    try:
                        u = float(row[col])
                    except Exception:
                        continue
                    if np.isfinite(u) and u > best_u:
                        best_u, best_pref = u, pref

                if best_pref is not None and np.isfinite(best_u):
                    out_rows.append(
                        {
                            "dataset": ds,
                            "index_in_dataset": idx,
                            "q": q,
                            "best_method": best_pref,
                            "best_utility": best_u,
                        }
                    )

        if not out_rows:
            print(f"⚠️  Family '{fam}': no valid selections. Skipping write.")
            continue

        out_df = pd.DataFrame(
            out_rows,
            columns=["dataset", "index_in_dataset", "q", "best_method", "best_utility"],
        )
        out_path = os.path.join(out_dir, f"{fam}.csv")
        out_df.to_csv(out_path, index=False)
        any_written = True
        print(f"✅ [{fam}] Wrote {len(out_df)} rows -> {out_path}")

    if not any_written:
        raise SystemExit("No family outputs were written. Check your input columns.")


def main():
    args = parse_args()
    df = pd.read_csv(args.answers)

    for col in ["dataset", "index_in_dataset"]:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    util_map = build_util_map(list(df.columns))
    families = autodetect_families(util_map)

    if families:
        detected = ", ".join(f"{k}({len(v)})" for k, v in sorted(families.items()))
        print(f"🔎 Detected families: {detected}")
    else:
        print("🔎 Detected families: (none)")

    select_and_write_per_family(df, util_map, families, args.out_dir)


if __name__ == "__main__":
    main()
