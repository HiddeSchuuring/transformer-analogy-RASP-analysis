"""
RASP-L (np_rasp) port of pred.rasp  
Conversion conventions used throughout every RASP-L script in this
project:
    DSL select(A, B, op)        -> rsp.select(k=A, q=B, pred=op, causal=False)
    DSL aggregate(sel, values)  -> rsp.aggr(sel, v=values, reduction="mean")
    DSL "and" / "or"            -> &  /  |          (elementwise on selectors)
    DSL `x if cond else y`      -> np.where(cond, x, y)
"""

import pandas as pd
import numpy as np
from pathlib import Path
import np_rasp as rsp


DATA_PATH = "RASP-Analogy/Datasets/eval_all_rasp.csv"
OUT_PATH = "results/pred_raspl_results.csv"


def tn(txt):
    return [ord(t) for t in txt]


def run_first_letter_pred_raspl(alphabet, A, B, C):
    alphabet = alphabet.replace(" ", "")
    A = A.replace(" ", "")
    B = B.replace(" ", "")
    C = C.replace(" ", "")

    s = f"{alphabet}|{A}>{B}|{C}"

    n = len(s)
    idx = rsp.indices(s)

    # first layer: find >
    gtslct = rsp.select(k=tn(s), q=tn(">") * n, pred=rsp.equals, causal=False)
    y_aggr = rsp.aggr(gtslct, v=idx, reduction="mean")

    # second layer: find first and second |
    ppslct = rsp.select(k=tn(s), q=tn("|") * n, pred=rsp.equals, causal=False)

    p1slct = ppslct & rsp.select(k=idx, q=y_aggr, pred=rsp.lt, causal=False)
    p2slct = ppslct & rsp.select(k=idx, q=y_aggr, pred=rsp.gt, causal=False)

    x_aggr = rsp.aggr(p1slct, v=idx, reduction="mean")
    z_aggr = rsp.aggr(p2slct, v=idx, reduction="mean")

    # third layer: alphabet index/rank of each token
    smslct = rsp.select(k=tn(s), q=tn(s), pred=rsp.equals, causal=False)

    fstind = smslct & rsp.select(k=idx, q=x_aggr, pred=rsp.lt, causal=False)
    yiy = rsp.aggr(fstind, v=idx, reduction="mean")

    # fourth layer: get first example input/output letters
    ex_in_first = rsp.aggr(
        rsp.select(k=idx, q=x_aggr + 1, pred=rsp.equals, causal=False),
        v=yiy,
        reduction="mean",
    )

    ex_out_first = rsp.aggr(
        rsp.select(k=idx, q=y_aggr + 1, pred=rsp.equals, causal=False),
        v=yiy,
        reduction="mean",
    )

    offset = ex_out_first - ex_in_first

    query_first_pos = z_aggr + 1

    query_first = rsp.aggr(
        rsp.select(k=idx, q=query_first_pos, pred=rsp.equals, causal=False),
        v=yiy,
        reduction="mean",
    )

    target_alpha = query_first + offset

    # row = first query position, key = target alphabet position
    first_out = (
        rsp.select(k=idx, q=target_alpha, pred=rsp.equals, causal=False)
        &
        rsp.select(k=query_first_pos, q=idx, pred=rsp.equals, causal=False)
    )

    identty = rsp.select(k=idx, q=idx, pred=rsp.equals, causal=False)

    rest_query_pos = rsp.select(
        k=idx,
        q=query_first_pos,
        pred=rsp.gt,
        causal=False,
    )

    rest_out = rest_query_pos & identty

    outslct = first_out | rest_out

    outnums = rsp.aggr(
        outslct,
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

    rows = []

    for i, row in df.iterrows():
        pred = run_first_letter_pred_raspl(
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

        if (i + 1) % 25 == 0:
            print(f"{i + 1}/{len(df)}")

    results = pd.DataFrame(rows)
    results.to_csv(OUT_PATH, index=False)

    print("\nSaved:", OUT_PATH)
    print("\nOverall accuracy:")
    print(results["rasp_correct"].mean())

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


if __name__ == "__main__":
    main()