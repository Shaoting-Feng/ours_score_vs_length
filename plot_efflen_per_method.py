#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Average Score vs. Effective Length — per-method pages, concatenated into PDFs.

Changes vs. previous version:
- Instead of plotting all methods on one figure, we create one page per method (paired with base),
  e.g., (base + duo), (base + keydiff), ... and concatenate pages into PDFs.
- We produce TWO PDFs:
    1) --out-pdf:     method lines + oracle_best:<tag>, context_based:<tag>, query_based:<tag>
    2) --out-pdf-noc: same as #1 PLUS neighbor_or_context@{0.5,0.6,0.7,0.8,0.9}:<tag>
- On EACH page, the three points (oracle_best/context_based/query_based) are computed by choosing ONLY
  among {base, <this_page_method>} combinations (not all methods).
"""

import argparse
import os
import re
from collections import defaultdict
from typing import Dict, List, Optional, Tuple, Set

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.backends.backend_pdf import PdfPages

# Parse "base_answer7" and "duo_0p5_answer12" etc.
COL_RE = re.compile(r"^(?P<method>[A-Za-z0-9]+)(?:_(?P<rate>0p\d+))?_answer(?P<q>\d+)$")

# Duo per-row ratio mean columns
DUO_RATIO_MEAN_COL = {
    "0p25": "duo_0p25_ratio_mean",
    "0p5":  "duo_0p5_ratio_mean",
    "0p75": "duo_0p75_ratio_mean",
}

# Extract <xxx> from "test_scores.<xxx>.utility.csv"
UTIL_TAG_RE = re.compile(r"^test_scores\.(?P<tag>.+)\.utility$")

MAX_Q = 43  # safe upper bound


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Path to input answers CSV (wide)")
    ap.add_argument("--ratios", required=True, help="Path to Duo ratios CSV")
    ap.add_argument("--sims", required=True, help="Path to similarity upper-triangular CSV for queries (per-row)")
    ap.add_argument("--csv-utility", required=True, nargs="+",
                    help="One or more utility CSVs (wide; same column families as answers). Used ONLY to choose winners.")
    ap.add_argument("--out-pdf", default="avg_score_vs_efflen_core_per_method.pdf",
                    help="Output PDF (per-method pages) WITHOUT neighbor_or_context thresholds")
    ap.add_argument("--out-pdf-noc", default="avg_score_vs_efflen_with_noc_per_method.pdf",
                    help="Output PDF (per-method pages) WITH neighbor_or_context@{0.5..0.9}")
    return ap.parse_args()


def rate_token_to_float(tok: Optional[str]) -> float:
    if not tok:
        return 0.0
    return float(tok.replace("p", "."))


def build_schema(columns: List[str]):
    cols_by_combo: Dict[Tuple[str, Optional[str]], List[str]] = defaultdict(list)
    colmap_by_combo_q: Dict[Tuple[str, Optional[str]], Dict[int, str]] = defaultdict(dict)
    qs = set()
    for c in columns:
        m = COL_RE.match(c)
        if not m:
            continue
        method = m.group("method")
        rate_tok = m.group("rate")  # None for base
        q = int(m.group("q"))
        cols_by_combo[(method, rate_tok)].append(c)
        colmap_by_combo_q[(method, rate_tok)][q] = c
        qs.add(q)
    combos = sorted(cols_by_combo.keys(), key=lambda x: (x[0], str(x[1])))
    return combos, cols_by_combo, colmap_by_combo_q, sorted(qs)


def eff_length_for(ans_row: pd.Series, method: str, rate_token: Optional[str]) -> float:
    length = float(ans_row["length"])
    if method.lower() == "duo":
        if rate_token and rate_token in DUO_RATIO_MEAN_COL:
            col = DUO_RATIO_MEAN_COL[rate_token]
            if col in ans_row and pd.notna(ans_row[col]):
                rate = float(ans_row[col])
            else:
                rate = rate_token_to_float(rate_token)
        else:
            rate = 0.0
    else:
        rate = rate_token_to_float(rate_token)
    return length * (1.0 - rate)


def compute_method_points(df_ans: pd.DataFrame, allowed_methods: Set[str]) -> pd.DataFrame:
    """
    Compute x/y points for ONLY the (method,rate) combos whose 'method' is in allowed_methods.
    """
    combos_ans, cols_by_combo_ans, _, _ = build_schema(df_ans.columns)
    rows = []
    for (method, rate_token) in sorted(combos_ans, key=lambda x: (x[0], str(x[1]))):
        if method.lower() not in {m.lower() for m in allowed_methods}:
            continue
        cols = cols_by_combo_ans[(method, rate_token)]
        if not cols:
            continue
        per_row_mean_score = df_ans[cols].mean(axis=1, skipna=True)
        y_avg = float(per_row_mean_score.mean(skipna=True))
        eff_len_row = df_ans.apply(lambda r: eff_length_for(r, method, rate_token), axis=1)
        x_avg = float(eff_len_row.mean(skipna=True))
        if method.lower() == "duo" and rate_token:
            # sort by *mean* actual compression if available
            rtok = rate_token
            duo_col = DUO_RATIO_MEAN_COL.get(rtok)
            if duo_col and (duo_col in df_ans.columns):
                rate_sort = float(df_ans[duo_col].mean(skipna=True))
            else:
                rate_sort = rate_token_to_float(rate_token)
        else:
            rate_sort = rate_token_to_float(rate_token)
        rows.append({
            "method": method,
            "rate_token": rate_token or "0p0",
            "x_avg_efflen": x_avg,
            "y_avg_score": y_avg,
            "rate_sort": rate_sort,
        })
    if not rows:
        return pd.DataFrame(columns=["method", "rate_token", "x_avg_efflen", "y_avg_score", "rate_sort"])
    return pd.DataFrame(rows).sort_values(["method", "rate_sort"]).reset_index(drop=True)


def extract_utility_tag(filepath: str) -> str:
    base = os.path.basename(filepath)
    stem, _ = os.path.splitext(base)
    m = UTIL_TAG_RE.match(stem)
    if m:
        return m.group("tag")
    return stem


def sim_col_name(i: int, j: int) -> str:
    a, b = (i, j) if i < j else (j, i)
    return f"sim_q{a}_q{b}"


def argmax_neighbor_with_val(sims_row: pd.Series, q: int, qmax: int) -> Tuple[Optional[int], Optional[float]]:
    best_j, best_val = None, None
    for j in range(1, qmax + 1):
        if j == q:
            continue
        col = sim_col_name(q, j)
        v = sims_row.get(col, np.nan)
        if pd.isna(v):
            continue
        v = float(v)
        if (best_val is None) or (v > best_val):
            best_val, best_j = v, j
    return best_j, best_val


def filter_df_to_methods(df: pd.DataFrame, allowed_methods: Set[str]) -> pd.DataFrame:
    """
    Keep only columns for {base and allowed_methods} in *_answer{q} shape (for both answers & utility).
    Always keep 'dataset', 'index_in_dataset', plus any existing Duo ratio-mean columns in 'ratios' merge.
    """
    keep = []
    base_cols = {"dataset", "index_in_dataset", "length", "num_questions"}
    keep.extend([c for c in df.columns if c in base_cols])
    # keep duo ratio mean cols if present
    keep.extend([c for c in df.columns if c.startswith("duo_") and c.endswith("_ratio_mean")])

    allowed_lower = {m.lower() for m in allowed_methods}
    for c in df.columns:
        m = COL_RE.match(c)
        if not m:
            continue
        method = m.group("method")
        if method.lower() in allowed_lower:
            keep.append(c)
    keep = list(dict.fromkeys(keep))  # dedupe preserving order
    return df[[c for c in keep if c in df.columns]].copy()


def compute_oracle_and_context_points(df_util_m: pd.DataFrame, df_ans_m: pd.DataFrame):
    combos_u, _, colmap_u_by_combo_q, all_qs = build_schema(df_util_m.columns)
    _, _, colmap_a_by_combo_q, _ = build_schema(df_ans_m.columns)
    df_ans_idx = df_ans_m.set_index(["dataset", "index_in_dataset"])

    # Oracle
    oracle_scores, oracle_xs = [], []
    for _, util_row in df_util_m.iterrows():
        key = (util_row["dataset"], util_row["index_in_dataset"])
        if key not in df_ans_idx.index:
            continue
        ans_row = df_ans_idx.loc[key]
        for q in all_qs:
            best_val, best_combo = None, None
            for combo in combos_u:
                col = colmap_u_by_combo_q[combo].get(q)
                if not col:
                    continue
                v = util_row.get(col, np.nan)
                if pd.isna(v):
                    continue
                v = float(v)
                if (best_val is None) or (v > best_val):
                    best_val, best_combo = v, combo
            if best_combo is None:
                continue
            ans_col = colmap_a_by_combo_q.get(best_combo, {}).get(q)
            if not ans_col:
                continue
            score = ans_row.get(ans_col, np.nan)
            if pd.isna(score):
                continue
            oracle_scores.append(float(score))
            mth, rtok = best_combo
            oracle_xs.append(eff_length_for(ans_row, mth, rtok))

    if len(oracle_scores) == 0:
        raise ValueError("Could not compute oracle_best: no valid selections with answer scores found.")
    oracle_y = float(np.nanmean(oracle_scores))
    oracle_x = float(np.nanmean(oracle_xs))

    # Context-based (choose one combo per row)
    cb_scores_means, cb_xs = [], []
    for _, util_row in df_util_m.iterrows():
        key = (util_row["dataset"], util_row["index_in_dataset"])
        if key not in df_ans_idx.index:
            continue
        ans_row = df_ans_idx.loc[key]

        best_sum, best_combo = None, None
        for combo in combos_u:
            qmap = colmap_u_by_combo_q[combo]
            vals = [util_row.get(c, np.nan) for c in qmap.values()]
            arr = pd.to_numeric(pd.Series(vals), errors="coerce")
            if not arr.notna().any():
                continue
            s = float(arr.sum(skipna=True))
            if (best_sum is None) or (s > best_sum):
                best_sum, best_combo = s, combo
        if best_combo is None:
            continue

        a_qmap = colmap_a_by_combo_q.get(best_combo, {})
        a_cols = [c for _, c in sorted(a_qmap.items())]
        if not a_cols:
            continue
        arr_scores = pd.to_numeric(pd.Series([ans_row.get(c, np.nan) for c in a_cols]), errors="coerce")
        if not arr_scores.notna().any():
            continue
        cb_scores_means.append(float(arr_scores.mean(skipna=True)))
        mth, rtok = best_combo
        cb_xs.append(eff_length_for(ans_row, mth, rtok))

    if len(cb_scores_means) == 0:
        raise ValueError("Could not compute context_based: no valid rows with answer scores.")
    cb_y = float(np.nanmean(cb_scores_means))
    cb_x = float(np.nanmean(cb_xs))

    return (oracle_x, oracle_y), (cb_x, cb_y)


def compute_query_based_point(
    df_util_m: pd.DataFrame,
    df_ans_m: pd.DataFrame,
    df_sims: pd.DataFrame,
) -> Tuple[float, float]:
    combos_u, _, colmap_u_by_combo_q, all_qs = build_schema(df_util_m.columns)
    _, _, colmap_a_by_combo_q, _ = build_schema(df_ans_m.columns)

    df_ans_idx = df_ans_m.set_index(["dataset", "index_in_dataset"])
    df_sims_idx = df_sims.set_index(["dataset", "index_in_dataset"])

    scores, efflens = [], []

    for _, util_row in df_util_m.iterrows():
        key = (util_row["dataset"], util_row["index_in_dataset"])
        if key not in df_ans_idx.index or key not in df_sims_idx.index:
            continue
        ans_row = df_ans_idx.loc[key]
        sims_row = df_sims_idx.loc[key]

        qmax = sims_row.get("num_questions", np.nan)
        if pd.isna(qmax):
            qmax = ans_row.get("num_questions", np.nan)
        if pd.isna(qmax):
            combos_qs = [q for d in colmap_u_by_combo_q.values() for q in d.keys()]
            qmax = max(combos_qs) if combos_qs else MAX_Q
        qmax = int(min(int(qmax), MAX_Q))

        for q in range(1, qmax + 1):
            j_star, _ = argmax_neighbor_with_val(sims_row, q, qmax)
            if j_star is None:
                continue

            # Argmax method×rate on neighbor j* (restricted to df_util_m's columns)
            best_val, best_combo = None, None
            for combo in combos_u:
                col = colmap_u_by_combo_q[combo].get(j_star)
                if not col:
                    continue
                v = util_row.get(col, np.nan)
                if pd.isna(v):
                    continue
                v = float(v)
                if (best_val is None) or (v > best_val):
                    best_val, best_combo = v, combo
            if best_combo is None:
                continue

            ans_col = colmap_a_by_combo_q.get(best_combo, {}).get(q)
            if not ans_col:
                continue
            score = ans_row.get(ans_col, np.nan)
            if pd.isna(score):
                continue
            scores.append(float(score))
            mth, rtok = best_combo
            efflens.append(eff_length_for(ans_row, mth, rtok))

    if len(scores) == 0:
        raise ValueError("Could not compute query_based: no valid (row,q) after similarity + selection.")
    y_avg = float(np.nanmean(scores))
    x_avg = float(np.nanmean(efflens))
    return x_avg, y_avg


def compute_neighbor_or_context_point(
    df_util_m: pd.DataFrame,
    df_ans_m: pd.DataFrame,
    df_sims: pd.DataFrame,
    thresh: float,
) -> Tuple[float, float]:
    """For each (row,q), if max neighbor sim ≥ thresh use query_based; else use row's context_based combo.
       All choices are restricted to the combos present in df_util_m/df_ans_m (i.e., {base, this_method})."""
    combos_u, _, colmap_u_by_combo_q, _ = build_schema(df_util_m.columns)
    _, _, colmap_a_by_combo_q, _ = build_schema(df_ans_m.columns)

    df_ans_idx = df_ans_m.set_index(["dataset", "index_in_dataset"])
    df_sims_idx = df_sims.set_index(["dataset", "index_in_dataset"])

    scores, efflens = [], []

    for _, util_row in df_util_m.iterrows():
        key = (util_row["dataset"], util_row["index_in_dataset"])
        if key not in df_ans_idx.index or key not in df_sims_idx.index:
            continue
        ans_row = df_ans_idx.loc[key]
        sims_row = df_sims_idx.loc[key]

        # Precompute the row's context-based best combo (restricted set)
        best_sum, cb_combo = None, None
        for combo in combos_u:
            qmap = colmap_u_by_combo_q[combo]
            vals = [util_row.get(c, np.nan) for c in qmap.values()]
            arr = pd.to_numeric(pd.Series(vals), errors="coerce")
            if not arr.notna().any():
                continue
            s = float(arr.sum(skipna=True))
            if (best_sum is None) or (s > best_sum):
                best_sum, cb_combo = s, combo

        # Determine qmax
        qmax = sims_row.get("num_questions", np.nan)
        if pd.isna(qmax):
            qmax = ans_row.get("num_questions", np.nan)
        if pd.isna(qmax):
            combos_qs = [q for d in colmap_u_by_combo_q.values() for q in d.keys()]
            qmax = max(combos_qs) if combos_qs else MAX_Q
        qmax = int(min(int(qmax), MAX_Q))

        for q in range(1, qmax + 1):
            chosen_combo = None

            # Find neighbor and decide
            j_star, sim_val = argmax_neighbor_with_val(sims_row, q, qmax)
            if j_star is not None and (sim_val is not None) and (sim_val >= thresh):
                # Use neighbor's argmax combo at j* (restricted set)
                best_val, best_combo = None, None
                for combo in combos_u:
                    col = colmap_u_by_combo_q[combo].get(j_star)
                    if not col:
                        continue
                    v = util_row.get(col, np.nan)
                    if pd.isna(v):
                        continue
                    v = float(v)
                    if (best_val is None) or (v > best_val):
                        best_val, best_combo = v, combo
                chosen_combo = best_combo
            else:
                chosen_combo = cb_combo

            if chosen_combo is None:
                continue

            ans_col = colmap_a_by_combo_q.get(chosen_combo, {}).get(q)
            if not ans_col:
                continue
            score = ans_row.get(ans_col, np.nan)
            if pd.isna(score):
                continue
            scores.append(float(score))
            mth, rtok = chosen_combo
            efflens.append(eff_length_for(ans_row, mth, rtok))

    if len(scores) == 0:
        raise ValueError("Could not compute neighbor_or_context: no valid (row,q) after rule application.")
    y_avg = float(np.nanmean(scores))
    x_avg = float(np.nanmean(efflens))
    return x_avg, y_avg


def plot_core_page(ax, pts, csv_utility_paths, df_util_list, df_ans, df_sims):
    """Plot method lines + oracle_best/context_based/query_based (restricted to page methods)."""
    # method lines
    for method, sub in pts.groupby("method"):
        sub = sub.sort_values("rate_sort")
        ax.plot(sub["x_avg_efflen"], sub["y_avg_score"], marker="o", linestyle="-", label=method)

    # color per utility file
    cmap = cm.get_cmap("tab10")
    colors = [cmap(i % 10) for i in range(len(csv_utility_paths))]

    # small markers
    S_ORACLE = 100
    S_CONTEXT = 90
    S_QUERY = 80

    for idx, (util_path, df_util_raw) in enumerate(zip(csv_utility_paths, df_util_list)):
        tag = extract_utility_tag(util_path)
        color = colors[idx]

        # IMPORTANT: restrict utility to the same methods present in pts
        allowed = set(pts["method"].str.lower().unique().tolist())
        # build restricted dataframes
        df_util = filter_df_to_methods(df_util_raw, allowed)
        df_ans_m = filter_df_to_methods(df_ans, allowed)

        (oracle_x, oracle_y), (cb_x, cb_y) = compute_oracle_and_context_points(df_util, df_ans_m)
        ax.scatter([oracle_x], [oracle_y], marker="*", s=S_ORACLE, edgecolors="black",
                   linewidths=0.6, color=color, label=f"oracle_best: {tag}")
        ax.scatter([cb_x], [cb_y], marker="P", s=S_CONTEXT, edgecolors="black",
                   linewidths=0.6, color=color, label=f"context_based: {tag}")

        qb_x, qb_y = compute_query_based_point(df_util, df_ans_m, df_sims)
        ax.scatter([qb_x], [qb_y], marker="X", s=S_QUERY, edgecolors="black",
                   linewidths=0.6, color=color, label=f"query_based: {tag}")

    ax.set_xlabel("Average Effective Length = mean(length × (1 − rate))")
    ax.set_ylabel("Average Score (from --csv)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(title="Method / Benchmarks", fontsize=9, ncols=2)


def plot_with_noc_page(ax, pts, csv_utility_paths, df_util_list, df_ans, df_sims):
    """Same as core, plus neighbor_or_context@{0.5..0.9} (restricted to page methods)."""
    for method, sub in pts.groupby("method"):
        sub = sub.sort_values("rate_sort")
        ax.plot(sub["x_avg_efflen"], sub["y_avg_score"], marker="o", linestyle="-", label=method)

    cmap = cm.get_cmap("tab10")
    colors = [cmap(i % 10) for i in range(len(csv_utility_paths))]

    S_ORACLE = 100
    S_CONTEXT = 90
    S_QUERY = 80
    S_THRESH = 70

    thresh_values = [0.5, 0.6, 0.7, 0.8, 0.9]
    thresh_markers = {
        0.5: "d",   # thin diamond
        0.6: "v",   # triangle down
        0.7: "^",   # triangle up
        0.8: "s",   # square
        0.9: "D",   # thick diamond
    }

    for idx, (util_path, df_util_raw) in enumerate(zip(csv_utility_paths, df_util_list)):
        tag = extract_utility_tag(util_path)
        color = colors[idx]

        allowed = set(pts["method"].str.lower().unique().tolist())
        df_util = filter_df_to_methods(df_util_raw, allowed)
        df_ans_m = filter_df_to_methods(df_ans, allowed)

        (oracle_x, oracle_y), (cb_x, cb_y) = compute_oracle_and_context_points(df_util, df_ans_m)
        ax.scatter([oracle_x], [oracle_y], marker="*", s=S_ORACLE, edgecolors="black",
                   linewidths=0.6, color=color, label=f"oracle_best: {tag}")
        ax.scatter([cb_x], [cb_y], marker="P", s=S_CONTEXT, edgecolors="black",
                   linewidths=0.6, color=color, label=f"context_based: {tag}")

        qb_x, qb_y = compute_query_based_point(df_util, df_ans_m, df_sims)
        ax.scatter([qb_x], [qb_y], marker="X", s=S_QUERY, edgecolors="black",
                   linewidths=0.6, color=color, label=f"query_based: {tag}")

        for t in thresh_values:
            noc_x, noc_y = compute_neighbor_or_context_point(df_util, df_ans_m, df_sims, thresh=t)
            ax.scatter([noc_x], [noc_y], marker=thresh_markers[t], s=S_THRESH,
                       edgecolors="black", linewidths=0.6, color=color,
                       label=f"neighbor_or_context@{t:.1f}: {tag}")

    ax.set_xlabel("Average Effective Length = mean(length × (1 − rate))")
    ax.set_ylabel("Average Score (from --csv)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(title="Method / Benchmarks", fontsize=9, ncols=2)


def main():
    args = parse_args()

    # Load base CSVs
    df_ans_raw = pd.read_csv(args.csv)
    df_rat = pd.read_csv(args.ratios)
    df_sims = pd.read_csv(args.sims)

    need_ans = {"dataset", "index_in_dataset", "length"}
    if not need_ans.issubset(df_ans_raw.columns):
        raise ValueError("Answers CSV must include 'dataset', 'index_in_dataset', 'length'.")
    if not {"dataset", "index_in_dataset"}.issubset(df_rat.columns):
        raise ValueError("Ratios CSV must include 'dataset' and 'index_in_dataset'.")
    if not {"dataset", "index_in_dataset", "num_questions"}.issubset(df_sims.columns):
        raise ValueError("Sims CSV must include 'dataset', 'index_in_dataset', 'num_questions' and sim_q*_q* columns.")

    # Merge duo means into answers
    available_duo_means = [c for c in df_rat.columns if c.startswith("duo_") and c.endswith("_ratio_mean")]
    keep_cols = ["dataset", "index_in_dataset"] + available_duo_means
    df_ans = pd.merge(df_ans_raw, df_rat[keep_cols],
                      on=["dataset", "index_in_dataset"],
                      how="left", validate="one_to_one")

    # Load utility CSVs
    df_utils_raw = []
    for util_path in args.csv_utility:
        df_util_raw = pd.read_csv(util_path)
        if not {"dataset", "index_in_dataset"}.issubset(df_util_raw.columns):
            raise ValueError(f"Utility CSV '{util_path}' must include 'dataset' and 'index_in_dataset'.")
        df_utils_raw.append(df_util_raw)

    # Discover methods present in ANSWERS csv
    combos_all, _, _, _ = build_schema(df_ans.columns)
    methods_all = sorted({m for (m, _) in combos_all}, key=str.lower)
    # Normalize to lower-case set for selection checks
    methods_lc = [m.lower() for m in methods_all]

    # Require 'base' to exist
    if "base" not in {m.lower() for m in methods_all}:
        raise ValueError("Expected 'base_*_answer{q}' columns in answers CSV.")

    # Per-method pages: for each method != base, create a page with (base + method)
    targets = [m for m in methods_all if m.lower() != "base"]
    if not targets:
        raise ValueError("No non-base methods found; nothing to plot per-method.")

    # Prepare colors/tags once
    tags = [extract_utility_tag(p) for p in args.csv_utility]

    # Generate CORE PDF
    with PdfPages(args.out_pdf) as pdf_core:
        for meth in targets:
            allowed_set = {"base", meth}
            # Compute method points restricted to allowed
            pts = compute_method_points(filter_df_to_methods(df_ans, allowed_set), allowed_set)

            if pts.empty:
                # Skip if target method has no columns
                continue

            fig, ax = plt.subplots(figsize=(10, 6))
            plot_core_page(ax, pts, args.csv_utility, df_utils_raw, df_ans, df_sims)
            ax.set_title(f"Average Score vs. Effective Length — methods: base + {meth}")
            fig.tight_layout()
            pdf_core.savefig(fig)
            plt.close(fig)

    print(f"✅ Wrote per-method CORE PDF to {args.out_pdf}")

    # Generate NOC PDF
    with PdfPages(args.out_pdf_noc) as pdf_noc:
        for meth in targets:
            allowed_set = {"base", meth}
            pts = compute_method_points(filter_df_to_methods(df_ans, allowed_set), allowed_set)
            if pts.empty:
                continue

            fig, ax = plt.subplots(figsize=(10, 6))
            plot_with_noc_page(ax, pts, args.csv_utility, df_utils_raw, df_ans, df_sims)
            ax.set_title(f"Average Score vs. Effective Length (+ neighbor_or_context) — base + {meth}")
            fig.tight_layout()
            pdf_noc.savefig(fig)
            plt.close(fig)

    print(f"✅ Wrote per-method WITH-NOC PDF to {args.out_pdf_noc}")

    # Console summary for quick inspection (first page example)
    print("\nDetected methods (from --csv):", ", ".join(methods_all))
    print("Per-method pages generated for:", ", ".join(targets))


if __name__ == "__main__":
    main()
