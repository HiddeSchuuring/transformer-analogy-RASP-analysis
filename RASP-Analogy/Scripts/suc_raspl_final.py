"""
RASP-L (np_rasp) conversion of suc.rasp

Conversions used throughout every RASP-L script in this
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
OUT_PATH = "results/last_letter_succ_raspl_results.csv"


def tn(txt):
    return [ord(t) for t in txt]


def run_last_letter_succ_raspl(alphabet, A, B, C):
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

    # alphabet index/rank of each token
    fstind = (
        rsp.select(k=tn(s), q=tn(s), pred=rsp.equals, causal=False)
        &
        rsp.select(k=idx, q=x_aggr + 1, pred=rsp.lt, causal=False)
    )

    yiy = rsp.aggr(fstind, v=idx, reduction="mean")

    # last query position
    last_pos = n - 1

    # original suc logic:
    # ind_x = last example input letter
    # ind_y = last example output letter
    # ind_z = last query letter
    ind_x = rsp.aggr(
        rsp.select(k=idx, q=y_aggr - 1, pred=rsp.equals, causal=False),
        v=yiy,
        reduction="mean",
    )

    ind_y = rsp.aggr(
        rsp.select(k=idx, q=z_aggr - 1, pred=rsp.equals, causal=False),
        v=yiy,
        reduction="mean",
    )

    ind_z = rsp.aggr(
        rsp.select(
            k=idx,
            q=np.full(n, last_pos),
            pred=rsp.equals,
            causal=False,
        ),
        v=yiy,
        reduction="mean",
    )

    ind_ans = ind_y + ind_z - ind_x

    # if position is in query and not last: copy self
    # if position is last: use ind_ans
    # otherwise: -1
    target_ind = np.where(
        idx > z_aggr,
        np.where(idx < last_pos, idx, ind_ans),
        -1,
    )

    final_slct = rsp.select(
        k=idx,
        q=target_ind,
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

    rows = []

    for i, row in df.iterrows():
        pred = run_last_letter_succ_raspl(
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