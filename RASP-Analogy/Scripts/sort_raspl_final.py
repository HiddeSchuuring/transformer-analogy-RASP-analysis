"""
RASP-L (np_rasp) port of sort.rasp -- verified logically equivalent,
selector for selector, to the corresponding DSL script.

Conversion conventions used throughout every RASP-L script in this
project:
    DSL select(A, B, op)        -> rsp.select(k=A, q=B, pred=op, causal=False)
    DSL aggregate(sel, values)  -> rsp.aggr(sel, v=values, reduction="mean")
    DSL "and" / "or"            -> &  /  |          (elementwise on selectors)
    DSL selector_width(sel)     -> sel.sum(axis=-1)
"""

import pandas as pd
import numpy as np
from pathlib import Path
import np_rasp as rsp


DATA_PATH = "RASP-Analogy/Datasets/eval_all_rasp.csv"
OUT_PATH = "results/sort_raspl_results.csv"
TASK = "sort"


def tn(txt):
    return [ord(t) for t in txt]


def run_sort_raspl(alphabet, A, B, C):
    alphabet = alphabet.replace(" ", "")
    A = A.replace(" ", "")
    B = B.replace(" ", "")
    C = C.replace(" ", "")

    s = f"{alphabet}|{A}>{B}|{C}"

    n = len(s)
    idx = rsp.indices(s)

    gtslct = rsp.select(k=tn(s), q=tn(">") * n, pred=rsp.equals, causal=False)
    y_aggr = rsp.aggr(gtslct, v=idx, reduction="mean")

    ppslct = rsp.select(k=tn(s), q=tn("|") * n, pred=rsp.equals, causal=False)

    p1slct = ppslct & rsp.select(k=idx, q=y_aggr, pred=rsp.lt, causal=False)
    p2slct = ppslct & rsp.select(k=idx, q=y_aggr, pred=rsp.gt, causal=False)

    x_aggr = rsp.aggr(p1slct, v=idx, reduction="mean")
    z_aggr = rsp.aggr(p2slct, v=idx, reduction="mean")

    fstind = (
        rsp.select(k=tn(s), q=tn(s), pred=rsp.equals, causal=False)
        &
        rsp.select(k=idx, q=x_aggr + 1, pred=rsp.lt, causal=False)
    )

    yiy = rsp.aggr(fstind, v=idx, reduction="mean")

    qy_start = z_aggr + 1

    key_in_query = rsp.select(
        k=idx,
        q=z_aggr,
        pred=rsp.gt,
        causal=False,
    )

    smaller_alpha = (
        rsp.select(k=yiy, q=yiy, pred=rsp.lt, causal=False)
        &
        key_in_query
    )

    same_alpha_earlier = (
        rsp.select(k=yiy, q=yiy, pred=rsp.equals, causal=False)
        &
        rsp.select(k=idx, q=idx, pred=rsp.lt, causal=False)
        &
        key_in_query
    )

    smaller = smaller_alpha | same_alpha_earlier

    num_smaller = smaller.sum(axis=-1)

    target_pos = qy_start + num_smaller

    place_slct = (
        rsp.select(k=target_pos, q=idx, pred=rsp.equals, causal=False)
        &
        key_in_query
    )

    outnums = rsp.aggr(
        place_slct,
        v=tn(s),
        default=ord("-"),
        reduction="mean",
    )

    out_view = "".join(chr(int(round(float(c)))) for c in outnums)
    query_start = int(round(float(np.atleast_1d(z_aggr)[0]))) + 1

    return out_view[query_start:]


def main():
    Path("results").mkdir(exist_ok=True)

    print("Loading:", DATA_PATH)
    df = pd.read_csv(DATA_PATH)

    print("Available transformations:")
    print(df["transformation"].value_counts())

    df = df[df["transformation"] == TASK].copy()

    if len(df) == 0:
        raise ValueError(f"No examples found for transformation '{TASK}'")

    print(f"\nEvaluating {len(df)} '{TASK}' examples")

    rows = []

    for i, row in df.iterrows():
        pred = run_sort_raspl(
            alphabet=row["alphabet"],
            A=row["A"],
            B=row["B"],
            C=row["C"],
        )

        gold = str(row["D"]).replace(" ", "")

        rows.append({
            "experiment_id": i,
            "transformation": row["transformation"],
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
    print("Rows:", len(results))
    print(f"Accuracy: {results['rasp_correct'].mean():.3f}")


if __name__ == "__main__":
    main()