"""
RASP-L (np_rasp) port of fix.rasp -- verified logically equivalent,
selector for selector, to the corrected majority-offset-vote DSL
script.
 
Conversion conventions used throughout every RASP-L script in this
project:
    DSL select(A, B, op)        -> rsp.select(k=A, q=B, pred=op, causal=False)
    DSL aggregate(sel, values)  -> rsp.aggr(sel, v=values, reduction="mean")
    DSL "and" / "or"            -> &  /  |          (elementwise on selectors)
    DSL `x if cond else y`      -> np.where(cond, x, y)
    DSL selector_width(sel)     -> sel.sum(axis=-1)
"""

import pandas as pd
import numpy as np
from pathlib import Path
import np_rasp as rsp
 
 
DATA_PATH = "RASP-Analogy/Datasets/eval_all_rasp.csv"
OUT_PATH = "results/fix_raspl_results.csv"
TASK = "fix_alphabetic_seq"
 
def tn(txt):
    return [ord(t) for t in txt]
 
 
def clean(x):
    return str(x).replace(" ", "")
 
 
def canonical_task(t):
    t = str(t).lower()
 
    if "fix" in t:
        return "fix_alphabetic_seq"
 
    return None
 
 
def run_fix_raspl(alphabet, A, B, C):
    alphabet = clean(alphabet)
    A = clean(A)
    B = clean(B)
    C = clean(C)
 
    s = f"{alphabet}|{A}>{B}|{C}"
 
    n = len(s)
    idx = rsp.indices(s)
 
    # === Layer 1: Find separators ===
    gtslct = rsp.select(k=tn(s), q=tn(">") * n, pred=rsp.equals, causal=False)
    y_aggr = rsp.aggr(gtslct, v=idx, reduction="mean")
 
    ppslct = rsp.select(k=tn(s), q=tn("|") * n, pred=rsp.equals, causal=False)
    p1slct = ppslct & rsp.select(k=idx, q=y_aggr, pred=rsp.lt, causal=False)
    p2slct = ppslct & rsp.select(k=idx, q=y_aggr, pred=rsp.gt, causal=False)
 
    x_aggr = rsp.aggr(p1slct, v=idx, reduction="mean")
    z_aggr = rsp.aggr(p2slct, v=idx, reduction="mean")
 
    # === Layer 2: Alphabet position mapping ===
    fstind = (
        rsp.select(k=tn(s), q=tn(s), pred=rsp.equals, causal=False)
        & rsp.select(k=idx, q=x_aggr + 1, pred=rsp.lt, causal=False)
    )
 
    yiy = rsp.aggr(fstind, v=idx, reduction="mean")
 
    is_query = idx > z_aggr
    last_pos = n - 1
 
    # ============================================
    # Fix branch 
    # Every position's implied run-offset is
    # yiy - (position - query_first_pos); in a clean consecutive run
    # every position shares the same offset, so the wrong token is
    # whichever one breaks from the majority. This is works regardless
    # of WHERE the error sits (first, middle, or last token), unlike a
    # one/two-sided neighbour check, which can be fooled when the error
    # sits on the very anchor the check relies on.
    # ============================================
    query_first_pos = z_aggr + 1
    query_length = last_pos - query_first_pos + 1
 
    key_in_query_slct = rsp.select(k=idx, q=z_aggr, pred=rsp.gt, causal=False)
 
    offset = yiy - (idx - query_first_pos)
 
    match_offset_slct = (
        rsp.select(k=offset, q=offset, pred=rsp.equals, causal=False)
        & key_in_query_slct
    )
    offset_count = match_offset_slct.sum(axis=-1)
 
    is_minority = (offset_count * 2) < query_length
 
    majority_mask_slct = rsp.select(
        k=is_minority.astype(int), q=np.zeros_like(idx), pred=rsp.equals, causal=False
    )
    majority_key_slct = key_in_query_slct & majority_mask_slct
 
    majority_offset = rsp.aggr(majority_key_slct, v=offset, reduction="mean")
 
    fix_target_alpha = np.where(
        is_query & is_minority,
        majority_offset + (idx - query_first_pos),
        yiy,
    )
 
    fix_target_ind = np.where(is_query, fix_target_alpha, -1)
 
    final_slct = rsp.select(
        k=idx,
        q=fix_target_ind,
        pred=rsp.equals,
        causal=False,
    )
 
    outnums = rsp.aggr(
        final_slct,
        v=tn(s),
        default=ord("-"),
        reduction="mean",
    )
 
    out_view = "".join(chr(int(round(float(c)))) for c in outnums)
    query_start = int(round(float(np.atleast_1d(z_aggr)[0]))) + 1
 
    return out_view[query_start:]
 
 
def main():
    Path("results").mkdir(exist_ok=True)
 
    df = pd.read_csv(DATA_PATH)
    df["task_canon"] = df["transformation"].apply(canonical_task)
 
    df = df[df["task_canon"] == TASK].copy()
 
    if len(df) == 0:
        raise ValueError("No fix_alphabetic_seq rows found.")
 
    print("Evaluating task:")
    print(df["task_canon"].value_counts().to_string())
 
    rows = []
 
    for i, row in df.iterrows():
        pred = run_fix_raspl(
            alphabet=row["alphabet"],
            A=row["A"],
            B=row["B"],
            C=row["C"],
        )
 
        gold = str(row["D"]).replace(" ", "")
 
        rows.append({
            "experiment_id": i,
            "transformation": row["transformation"],
            "task_canon": row["task_canon"],
            "testlet": row.get("testlet", ""),
            "alphabet": row["alphabet"],
            "A": row["A"],
            "B": row["B"],
            "C": row["C"],
            "D": row["D"],
            "rasp_prediction": pred,
            "rasp_correct": pred == gold,
        })
 
    results = pd.DataFrame(rows)
    results.to_csv(OUT_PATH, index=False)
 
    print("\nSaved:", OUT_PATH)
    print("\nAccuracy by task:")
    print(
        results.groupby("task_canon")
        .agg(
            n=("experiment_id", "count"),
            accuracy=("rasp_correct", "mean"),
        )
        .reset_index()
        .to_string(index=False)
    )
 
    print("\nOverall accuracy:")
    print(results["rasp_correct"].mean())
 
 
if __name__ == "__main__":
    main()