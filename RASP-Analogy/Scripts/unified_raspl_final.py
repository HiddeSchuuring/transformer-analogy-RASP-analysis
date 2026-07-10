"""
RASP-L (np_rasp) port of Unified.rasp -- verified logically equivalent,
selector for selector, to the corresponding DSL script, including the
corrected majority-offset-vote fix branch and the correct absence of
a sort branch (sort cannot be structurally detected without a task
label -- see Section 4.1.2).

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
OUT_PATH = "unfied_raspl_results.csv"


def tn(txt):
    return [ord(t) for t in txt]


def clean(x):
    return str(x).replace(" ", "")


def run_unified_raspl(alphabet, A, B, C):
    """
    Detects the transformation from the example pair (A -> B) and applies
    it to query C. No external task label is used -- mirrors Unified.rasp.
    """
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
    # Detect reverse
    # mirror_in_pos for each example_out position:
    # ex_in starts at x_aggr+1, ex_out starts at y_aggr+1
    # mirror of position p in ex_out = x_aggr + z_aggr - p
    # ============================================
    mirror_in_pos = x_aggr + z_aggr - idx
    mirror_slct = rsp.select(k=idx, q=mirror_in_pos, pred=rsp.equals, causal=False)
    mirror_alpha = rsp.aggr(mirror_slct, v=yiy, reduction="mean")

    in_ex_out = (idx > y_aggr) & (idx < z_aggr)
    is_mirror_match = (yiy == mirror_alpha) & in_ex_out

    # average mirror match over ex_out positions -- 1.0 means all match
    n_ex_out = np.sum(in_ex_out)
    reverse_score = np.sum(is_mirror_match) / max(n_ex_out, 1)
    is_reverse = bool(reverse_score == 1.0)

    # ============================================
    # Detect fix
    # ex_out is consecutive and ex_in is not
    # ============================================
    ex_out_positions = np.where(in_ex_out)[0]
    if len(ex_out_positions) > 0:
        ex_out_start_alpha = float(yiy[ex_out_positions[0]])
        expected_consec = ex_out_start_alpha + (idx - y_aggr - 1)
        is_consec_at_pos = (yiy == expected_consec) & in_ex_out
        consec_score = np.sum(is_consec_at_pos) / max(n_ex_out, 1)
        all_consec = bool(consec_score == 1.0)
    else:
        all_consec = False

    in_ex_in = (idx > x_aggr) & (idx < y_aggr)
    ex_in_positions = np.where(in_ex_in)[0]
    if len(ex_in_positions) > 0:
        ex_in_start_alpha = float(yiy[ex_in_positions[0]])
        expected_consec_in = ex_in_start_alpha + (idx - x_aggr - 1)
        is_consec_in = (yiy == expected_consec_in) & in_ex_in
        n_ex_in = np.sum(in_ex_in)
        in_consec_score = np.sum(is_consec_in) / max(n_ex_in, 1)
        in_not_consec = bool(in_consec_score < 1.0)
    else:
        in_not_consec = False

    is_fix = bool(all_consec and in_not_consec)

    # ============================================
    # Reverse branch
    # ============================================
    mirror_query_ind = z_aggr + last_pos + 1 - idx

    # ============================================
    # Fix branch (majority-offset vote -- matches fix.rasp,
    # fix_raspl_final.py, and the corrected Unified.rasp DSL script).
    # Every position's implied run-offset is
    # yiy - (position - query_first_pos); a clean run has one constant
    # offset, so the wrong token is whichever one breaks the majority.
    # Robust regardless of whether the error is the first, middle, or
    # last query token -- unlike a neighbour-chain check, which can be
    # fooled when the error sits on the very anchor the check relies on.
    # ============================================
    query_first_pos = z_aggr + 1
    query_length = last_pos - query_first_pos + 1

    key_in_query_fix = rsp.select(k=idx, q=z_aggr, pred=rsp.gt, causal=False)

    fix_offset = yiy - (idx - query_first_pos)

    match_offset_slct = (
        rsp.select(k=fix_offset, q=fix_offset, pred=rsp.equals, causal=False)
        & key_in_query_fix
    )
    offset_count = match_offset_slct.sum(axis=-1)

    is_minority = (offset_count * 2) < query_length

    majority_mask_slct = rsp.select(
        k=is_minority.astype(int), q=np.zeros_like(idx), pred=rsp.equals, causal=False
    )
    majority_key_slct = key_in_query_fix & majority_mask_slct
    majority_offset = rsp.aggr(majority_key_slct, v=fix_offset, reduction="mean")

    fix_target_alpha = np.where(
        is_query & is_minority,
        majority_offset + (idx - query_first_pos),
        yiy,
    )
    fix_target_ind = np.where(is_query, fix_target_alpha, -1)

    # ============================================
    # Shift / pred / succ branch
    # ============================================
    corresp_in_pos = idx - y_aggr + x_aggr
    ex_in_slct = rsp.select(k=idx, q=corresp_in_pos, pred=rsp.equals, causal=False)
    in_alpha_at_out = rsp.aggr(ex_in_slct, v=yiy, reduction="mean")
    per_pos_offset = yiy - in_alpha_at_out

    off_first = rsp.aggr(
        rsp.select(k=idx, q=y_aggr + 1, pred=rsp.equals, causal=False),
        v=per_pos_offset, reduction="mean",
    )
    off_last = rsp.aggr(
        rsp.select(k=idx, q=z_aggr - 1, pred=rsp.equals, causal=False),
        v=per_pos_offset, reduction="mean",
    )

    is_uniform_shift = bool(float(np.atleast_1d(off_first)[0]) ==
                            float(np.atleast_1d(off_last)[0]))

    corresp_left = idx - z_aggr + y_aggr
    valid_left = (corresp_left > y_aggr) & (corresp_left < z_aggr)
    raw_left = rsp.aggr(
        rsp.select(k=idx, q=corresp_left, pred=rsp.equals, causal=False),
        v=per_pos_offset, default=0, reduction="mean",
    )
    q_off_left = np.where(valid_left, raw_left, 0)

    corresp_right = idx + z_aggr - n
    valid_right = (corresp_right > y_aggr) & (corresp_right < z_aggr)
    raw_right = rsp.aggr(
        rsp.select(k=idx, q=corresp_right, pred=rsp.equals, causal=False),
        v=per_pos_offset, default=0, reduction="mean",
    )
    q_off_right = np.where(valid_right, raw_right, 0)

    q_off_uniform = off_first
    off_first_val = float(np.atleast_1d(off_first)[0])

    query_offset = np.where(
        is_uniform_shift,
        q_off_uniform,
        np.where(off_first_val != 0, q_off_left, q_off_right),
    )

    target_alpha = yiy + query_offset
    target_ind = np.where(is_query, target_alpha, -1)

    # ============================================
    # Final selection: detect-based routing
    # Priority: reverse > fix > shift/pred/succ
    # Sort is excluded, matching Unified.rasp -- it cannot be
    # structurally detected from the example pair alone the way
    # reverse/fix can, without a task label.
    # ============================================
    if is_reverse:
        final_target = np.where(is_query, mirror_query_ind, -1)
        final_slct = rsp.select(k=idx, q=final_target, pred=rsp.equals, causal=False)
    elif is_fix:
        final_slct = rsp.select(k=idx, q=fix_target_ind, pred=rsp.equals, causal=False)
    else:
        # shift / pred / succ -- detected via is_uniform_shift / off_first
        final_slct = rsp.select(k=idx, q=target_ind, pred=rsp.equals, causal=False)

    outnums = rsp.aggr(
        final_slct, v=tn(s), default=ord("-"), reduction="mean",
    )

    out_view = "".join(chr(int(round(float(c)))) for c in outnums)
    query_start = int(round(float(np.atleast_1d(z_aggr)[0]))) + 1

    return out_view[query_start:]


def main():
    Path("results").mkdir(exist_ok=True)

    df = pd.read_csv(DATA_PATH)

    # Sort is excluded from the unified script's detection entirely
    # (see header docstring) -- running it here would only produce a
    # meaningless, near-random "sort" row, since the algorithm never
    # even attempts to detect or compute sort. Filtered out before
    # evaluation rather than after, so it doesn't appear in the saved
    # CSV either, not just the printed summary.
    n_before = len(df)
    df = df[df["transformation"].str.lower() != "sort"].copy()
    n_skipped = n_before - len(df)

    if len(df) == 0:
        raise ValueError("No rows found in dataset.")

    print(f"Evaluating {len(df)} examples.")
    if n_skipped:
        print(f"Skipped {n_skipped} sort examples (not handled by the unified script).")

    rows = []

    for i, row in df.iterrows():
        pred = run_unified_raspl(
            alphabet=row["alphabet"],
            A=row["A"],
            B=row["B"],
            C=row["C"],
        )

        gold = str(row["D"]).replace(" ", "")

        rows.append({
            "experiment_id": i,
            "transformation": row.get("transformation", ""),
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
    print("\nAccuracy by transformation:")
    print(
        results.groupby("transformation")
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