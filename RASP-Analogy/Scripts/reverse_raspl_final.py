"""
RASP-L (np_rasp) port of reverse.rasp -- verified logically equivalent,
selector for selector, to the corresponding DSL script. Like
reverse.rasp itself, this only computes z_aggr (query start); reverse
needs no knowledge of the alphabet at all, so x_aggr/p1slct are not
computed here.

Conversion conventions used throughout every RASP-L script in this
project:
    DSL select(A, B, op)        -> rsp.select(k=A, q=B, pred=op, causal=False)
    DSL aggregate(sel, values)  -> rsp.aggr(sel, v=values, reduction="mean")
    DSL "and" / "or"            -> &  /  |          (elementwise on selectors)
"""

import pandas as pd
import numpy as np
from pathlib import Path
import np_rasp as rsp


DATA_PATH = "RASP-Analogy/Datasets/eval_all_rasp.csv"
OUT_PATH = "results/reverse_raspl_results.csv"


def tn(txt):
    return [ord(t) for t in txt]


def run_reverse_raspl(alphabet, A, B, C):
    alphabet = alphabet.replace(" ", "")
    A = A.replace(" ", "")
    B = B.replace(" ", "")
    C = C.replace(" ", "")

    s = f"{alphabet}|{A}>{B}|{C}"

    n = len(s)
    idx = rsp.indices(s)

    gtslct = rsp.select(k=tn(s), q=tn(">") * n, pred=rsp.equals, causal=False)
    y_aggr = rsp.aggr(gtslct, v=idx, reduction="mean")

    # Only the second "|" (query start, z_aggr) is needed -- reverse
    # never looks at the alphabet segment, so x_aggr/p1slct are not
    # computed here (previously dead code: computed, never used).
    ppslct = rsp.select(k=tn(s), q=tn("|") * n, pred=rsp.equals, causal=False)
    p2slct = ppslct & rsp.select(k=idx, q=y_aggr, pred=rsp.gt, causal=False)
    z_aggr = rsp.aggr(p2slct, v=idx, reduction="mean")

    qy_start = z_aggr + 1
    qy_end = n - 1

    # Mirror only valid in query range
    mirror_ind = qy_start + qy_end - idx

    # Simple selector - just attend to mirror position
    rev_slct = rsp.select(k=idx, q=mirror_ind, pred=rsp.equals, causal=False)

    outnums = rsp.aggr(
        rev_slct,
        v=tn(s),
        default=ord("-"),
        reduction="mean",
    )

    out_view = "".join(chr(int(round(float(c)))) for c in outnums)
    query_start = int(round(float(np.atleast_1d(z_aggr)[0]))) + 1

    return out_view[query_start:]


def main():
    Path("results").mkdir(exist_ok=True)

    TASK = "reverse"   # <-- change for each script

    df = pd.read_csv(DATA_PATH)

    df = df[df["transformation"] == TASK].copy()

    if len(df) == 0:
        raise ValueError(f"No examples found for transformation '{TASK}'")

    print(f"Evaluating {len(df)} '{TASK}' examples")

    rows = []

    for i, row in df.iterrows():
        pred = run_reverse_raspl(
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
    print(f"Accuracy: {results['rasp_correct'].mean():.3f}")

if __name__ == "__main__":
    main()