#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Choose a question's method by copying the best_method from its most similar neighbor,
then evaluate accuracy overall, under similarity thresholds, and per-bin.

Changes in this version:
- No longer requires `num_questions` in --second.
- For each row in --second, valid question indices are inferred by scanning present (non-NaN)
  similarity columns like sim_qA_qB, unioned with any `q` seen in the --first CSV for the
  same (dataset, index_in_dataset).
- Accepts EITHER --first-dir (multiple CSVs) OR --first (a single CSV).
- CSV outputs removed. Now only writes:
    Per first CSV:
        <csvstem>_accuracy_plot.png
        <csvstem>_bin_accuracy.png
    And exactly one shared (per run):
        bin_counts.png
"""

import argparse
import os
import re
import sys
from typing import Dict, Tuple, Optional, List

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

SIM_PREFIX = "sim_q"
SIM_SEP = "_q"
_Q_RE = re.compile(r"(\d+)")
_SIM_COL_RE = re.compile(rf"^{re.escape(SIM_PREFIX)}(\d+){re.escape(SIM_SEP)}(\d+)$")

def parse_args():
    ap = argparse.ArgumentParser()
    mex = ap.add_mutually_exclusive_group(required=True)
    mex.add_argument("--first-dir",
        help="Directory of CSVs (each like the old --first). One set of plots per CSV.")
    mex.add_argument("--first",
        help="Path to a single 'first' CSV. Use this instead of --first-dir for one file.")
    ap.add_argument("--second", required=True, help="Path to second CSV (pairwise similarities).")
    ap.add_argument("--out-dir", required=True, help="Directory to write outputs.")
    ap.add_argument("--thresholds", default="0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9",
                    help="Comma-separated similarity thresholds for >= filtering.")
    # --- binning options (still used for plotting only) ---
    ap.add_argument("--bins", type=int, default=10,
                    help="Number of equal-width bins over [min(top_sim), max(top_sim)]. Ignored if --bin-edges is set.")
    ap.add_argument("--bin-edges", type=str, default=None,
                    help="Comma-separated bin edges, e.g. '0,0.2,0.4,0.6,0.8,1'. Right-closed. First bin includes lowest.")
    return ap.parse_args()

def ensure_out_dir(path: str):
    os.makedirs(path, exist_ok=True)

def parse_q_to_int(qval) -> Optional[int]:
    if pd.isna(qval):
        return None
    if isinstance(qval, (int, np.integer)):
        return int(qval)
    s = str(qval)
    m = _Q_RE.search(s)
    return int(m.group(1)) if m else None

def build_best_method_map(df_first: pd.DataFrame) -> Dict[Tuple[str, str, int], str]:
    mapping = {}
    for _, row in df_first.iterrows():
        ds = str(row["dataset"])
        idx = str(row["index_in_dataset"])
        q_idx = parse_q_to_int(row["q"])
        if q_idx is None:
            continue
        mapping[(ds, idx, q_idx)] = str(row["best_method"])
    return mapping

def get_sim_col_name(i: int, j: int) -> str:
    a, b = sorted((i, j))
    return f"{SIM_PREFIX}{a}{SIM_SEP}{b}"

def row_top_neighbor(row: pd.Series, i: int, candidates: List[int]) -> Tuple[Optional[int], float]:
    """Return (best_j, best_sim) for a given i using available sim columns among candidates."""
    best_j = None
    best_sim = float("-inf")
    for j in candidates:
        if j == i:
            continue
        col = get_sim_col_name(i, j)
        if col not in row.index:
            continue
        val = row[col]
        if pd.isna(val):
            continue
        try:
            sim = float(val)
        except Exception:
            continue
        if sim > best_sim:
            best_sim = sim
            best_j = j
    return best_j, best_sim

def infer_q_candidates_for_row(row: pd.Series,
                               ds: str,
                               idx: str,
                               best_map: Dict[Tuple[str, str, int], str]) -> List[int]:
    """
    Infer candidate question indices for this (dataset, index_in_dataset) row by:
    - Scanning this row's similarity columns (non-NaN) like sim_qA_qB → add A and B
    - Union with any 'q' present in df_first for the same (ds, idx) via best_map
    """
    qs = set()

    # From similarity columns present & non-NaN for this row
    for col, val in row.items():
        if not isinstance(col, str):
            continue
        m = _SIM_COL_RE.match(col)
        if not m:
            continue
        if pd.isna(val):
            continue
        a, b = int(m.group(1)), int(m.group(2))
        qs.add(a); qs.add(b)

    # From df_first truths available for this (ds, idx)
    for (ds2, idx2, q) in best_map.keys():
        if ds2 == ds and idx2 == idx:
            qs.add(q)

    return sorted(qs)

def compute_threshold_summary(df_pred: pd.DataFrame, thresholds: List[float]) -> pd.DataFrame:
    rows = []
    for t in thresholds:
        df_use = df_pred[df_pred["top_sim"].astype(float) >= t]
        n = int(df_use.shape[0])
        correct = int(df_use["correct"].sum()) if n > 0 else 0
        acc = (correct / n) if n > 0 else np.nan
        rows.append({"threshold": t, "n": n, "correct": correct, "accuracy": acc})
    # ALL row
    n_all = int(df_pred.shape[0])
    correct_all = int(df_pred["correct"].sum())
    acc_all = correct_all / n_all if n_all > 0 else np.nan
    rows.append({"threshold": -np.inf, "n": n_all, "correct": correct_all, "accuracy": acc_all})
    return pd.DataFrame(rows).sort_values("threshold").reset_index(drop=True)

def make_threshold_plot(df_summary: pd.DataFrame, out_path: str):
    df_plot = df_summary[df_summary["threshold"] > -1e30].copy()
    plt.figure()
    plt.plot(df_plot["threshold"], df_plot["accuracy"], marker="o")
    plt.xlabel("Similarity threshold (≥ t)")
    plt.ylabel("Accuracy")
    plt.title("Accuracy vs Similarity Threshold")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close()

def parse_bin_edges_arg(arg: Optional[str]) -> Optional[np.ndarray]:
    if not arg:
        return None
    edges = []
    for x in arg.split(","):
        x = x.strip()
        if x == "":
            continue
        edges.append(float(x))
    edges = np.array(edges, dtype=float)
    if edges.ndim != 1 or edges.size < 2:
        raise ValueError("--bin-edges must have at least 2 numbers.")
    if not np.all(np.diff(edges) > 0):
        raise ValueError("--bin-edges must be strictly increasing.")
    return edges

def compute_bin_summary(df_pred: pd.DataFrame, bins: int, bin_edges_arg: Optional[str]) -> pd.DataFrame:
    df = df_pred.dropna(subset=["top_sim"]).copy()
    if df.empty:
        return pd.DataFrame(columns=["left","right","mid","n","correct","accuracy"])

    # Decide bin edges
    custom_edges = parse_bin_edges_arg(bin_edges_arg)
    if custom_edges is not None:
        edges = custom_edges
    else:
        smin = float(df["top_sim"].min())
        smax = float(df["top_sim"].max())
        if smin == smax:  # avoid zero-width
            smin -= 1e-6
        edges = np.linspace(smin, smax, bins + 1)

    # Right-closed, include lowest in first bin
    cats = pd.cut(
        df["top_sim"].astype(float),
        bins=edges,
        right=True,
        include_lowest=True
    )
    df["sim_bin"] = cats

    g = df.groupby("sim_bin", dropna=False)
    out = g.agg(n=("correct", "size"),
                correct=("correct", "sum"),
                accuracy=("correct", "mean")).reset_index()

    lefts, rights = [], []
    for c in out["sim_bin"]:
        if pd.isna(c):
            lefts.append(np.nan); rights.append(np.nan)
        else:
            lefts.append(float(c.left)); rights.append(float(c.right))
    out["left"] = lefts
    out["right"] = rights
    out["mid"] = (out["left"] + out["right"]) / 2.0

    out = out[["left","right","mid","n","correct","accuracy"]]
    return out.sort_values("left").reset_index(drop=True)

def plot_bin_accuracy(df_bins: pd.DataFrame, out_path: str):
    labels = [f"[{l:.2f},{r:.2f})" if (pd.notna(l) and pd.notna(r)) else "NaN"
              for l, r in zip(df_bins["left"], df_bins["right"])]
    x = np.arange(len(labels))
    acc = df_bins["accuracy"].astype(float).to_numpy()

    plt.figure()
    plt.bar(x, acc)
    plt.xticks(x, labels, rotation=45, ha="right")
    plt.ylabel("Accuracy")
    plt.xlabel("Similarity bin")
    plt.title("Per-bin Accuracy")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close()

def plot_bin_counts(df_bins: pd.DataFrame, out_path: str):
    labels = [f"[{l:.2f},{r:.2f})" if (pd.notna(l) and pd.notna(r)) else "NaN"
              for l, r in zip(df_bins["left"], df_bins["right"])]
    x = np.arange(len(labels))
    n = df_bins["n"].astype(int).to_numpy()

    plt.figure()
    plt.bar(x, n)
    plt.xticks(x, labels, rotation=45, ha="right")
    plt.ylabel("Count")
    plt.xlabel("Similarity bin")
    plt.title("Per-bin Sample Count")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close()

def eval_once(df_first: pd.DataFrame,
              df_sims: pd.DataFrame,
              thresholds: List[float],
              bins: int,
              bin_edges_arg: Optional[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return (df_summary, df_bins) for this df_first against df_sims."""
    required_first = {"dataset", "index_in_dataset", "q", "best_method", "best_utility"}
    missing_first = required_first - set(df_first.columns)
    if missing_first:
        raise ValueError(f"--first CSV missing required columns: {sorted(missing_first)}")

    # Build truth map
    best_map = build_best_method_map(df_first)

    # Evaluate predictions
    records = []
    for _, row in df_sims.iterrows():
        ds = str(row["dataset"])
        idx = str(row["index_in_dataset"])

        # Infer candidate question indices for this row
        candidates = infer_q_candidates_for_row(row, ds, idx, best_map)
        if not candidates:
            # Nothing to evaluate for this (ds, idx)
            continue

        for i in candidates:
            j_star, s_star = row_top_neighbor(row, i, candidates)
            true_method = best_map.get((ds, idx, i), None)
            pred_method = best_map.get((ds, idx, j_star), None) if j_star is not None else None
            correct = (pred_method is not None and true_method is not None and pred_method == true_method)
            records.append({
                "dataset": ds,
                "index_in_dataset": idx,
                "q": i,
                "true_best_method": true_method,
                "pred_method": pred_method,
                "top_sim": (s_star if s_star != float("-inf") else np.nan),
                "top_neighbor_q": j_star,
                "correct": int(bool(correct)),
            })

    df_pred = pd.DataFrame(records)
    df_summary = compute_threshold_summary(df_pred, thresholds)
    df_bins = compute_bin_summary(df_pred, bins=bins, bin_edges_arg=bin_edges_arg)
    return df_summary, df_bins

def main():
    args = parse_args()
    ensure_out_dir(args.out_dir)

    # thresholds
    try:
        thresholds = [float(x.strip()) for x in args.thresholds.split(",") if x.strip() != ""]
    except Exception as e:
        print(f"ERROR parsing --thresholds: {e}", file=sys.stderr)
        sys.exit(2)
    thresholds = sorted(set(thresholds))

    # Load sims once
    df_sims = pd.read_csv(args.second)
    required_second = {"dataset", "index_in_dataset"}
    missing_second = required_second - set(df_sims.columns)
    if missing_second:
        raise ValueError(f"--second is missing required columns: {sorted(missing_second)}")

    # Collect CSV(s) to process
    if args.first:
        csv_paths = [args.first]
        print(f"Using single --first CSV: {args.first}")
    else:
        if not os.path.isdir(args.first_dir):
            raise NotADirectoryError(f"--first-dir is not a directory: {args.first_dir}")
        csv_paths = sorted(
            os.path.join(args.first_dir, f)
            for f in os.listdir(args.first_dir)
            if f.lower().endswith(".csv")
        )
        if not csv_paths:
            raise FileNotFoundError(f"No CSV files found in --first-dir: {args.first_dir}")
        print(f"Found {len(csv_paths)} CSV(s) in {args.first_dir}")

    wrote = []
    skipped = []
    did_counts = False  # ensure we only emit bin_counts.png once

    for csv_path in csv_paths:
        stem = os.path.splitext(os.path.basename(csv_path))[0]
        try:
            df_first = pd.read_csv(csv_path)
            df_summary, df_bins = eval_once(
                df_first=df_first,
                df_sims=df_sims,
                thresholds=thresholds,
                bins=args.bins,
                bin_edges_arg=args.bin_edges
            )

            acc_plot = os.path.join(args.out_dir, f"{stem}_accuracy_plot.png")
            bin_acc_plot = os.path.join(args.out_dir, f"{stem}_bin_accuracy.png")

            make_threshold_plot(df_summary, acc_plot)
            plot_bin_accuracy(df_bins, bin_acc_plot)

            # Only write a single shared bin_counts.png (identical across methods)
            if not did_counts:
                bin_cnt_plot = os.path.join(args.out_dir, "bin_counts.png")
                plot_bin_counts(df_bins, bin_cnt_plot)
                did_counts = True
                wrote.append(bin_cnt_plot)

            wrote.extend([acc_plot, bin_acc_plot])
            print(f"[OK] {stem}: wrote plots.")

        except Exception as e:
            skipped.append((csv_path, str(e)))
            print(f"[SKIP] {csv_path}: {e}", file=sys.stderr)

    if wrote:
        print("Wrote:")
        for p in wrote:
            print(f"  {p}")
    if skipped:
        print("Skipped due to errors:")
        for path, err in skipped:
            print(f"  {path}: {err}")

if __name__ == "__main__":
    main()
