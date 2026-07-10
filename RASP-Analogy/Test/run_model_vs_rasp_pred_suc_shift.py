"""
Evaluates the RASP implementation and the trained transformer on
the same set of pred, succ, and shift evaluation examples. For each input,
the script runs the RASP program, runs the transformer model, compares both
predictions to the ground-truth target, and saves the per-example results.
It also reports summary accuracies per task, providing a direct
comparison between the algorithm and the learned model.
"""

from pathlib import Path
import sys
MLC_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MLC_DIR))
from checkpoint import CheckPoint
import pandas as pd
import numpy as np
import torch
import np_rasp as rsp

MODEL_PATH = (
    MLC_DIR
    / "models"
    / "num_permuted_alphabets"
    / "MLC_batchalph_dallstudy1_copy_perm200_nep20.pt"
)
EVAL_PATH = "RASP-Analogy/Datasets/eval_pred_succ_shift.csv"
OUT_PATH = "Results/model_vs_rasp_performance.csv"


def tn(txt):
    return [ord(t) for t in txt]


def run_rasp(alphabet, A, B, C):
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
    x_aggr = rsp.aggr(ppslct, v=idx, reduction="min")
    z_aggr = rsp.aggr(ppslct, v=idx, reduction="max")

    smslct = rsp.select(k=tn(s), q=tn(s), pred=rsp.equals, causal=False)
    yiy = rsp.aggr(smslct, v=idx, reduction="min")

    corresp_in_pos = idx - y_aggr + x_aggr
    ex_in_slct = rsp.select(k=idx, q=corresp_in_pos, pred=rsp.equals, causal=False)
    in_alpha_at_out = rsp.aggr(ex_in_slct, v=yiy, reduction="mean")
    per_pos_offset = yiy - in_alpha_at_out

    matchslct = rsp.select(k=tn(s), q=tn(s), pred=rsp.equals, causal=False)
    align_slct = rsp.select(k=idx, q=corresp_in_pos, pred=rsp.equals, causal=False)
    aligned_match = matchslct & align_slct

    is_matched = rsp.aggr(
        aligned_match,
        v=np.ones(n),
        default=0,
        reduction="mean",
    )

    matched_first = rsp.aggr(
        rsp.select(k=idx, q=y_aggr + 1, pred=rsp.equals, causal=False),
        v=is_matched,
        reduction="mean",
    )

    matched_last = rsp.aggr(
        rsp.select(k=idx, q=z_aggr - 1, pred=rsp.equals, causal=False),
        v=is_matched,
        reduction="mean",
    )

    is_uniform = (matched_first == 0) & (matched_last == 0)

    off_first = rsp.aggr(
        rsp.select(k=idx, q=y_aggr + 1, pred=rsp.equals, causal=False),
        v=per_pos_offset,
        reduction="mean",
    )

    q_off_uniform = off_first

    corresp_left = idx - z_aggr + y_aggr
    valid_left = (corresp_left > y_aggr) & (corresp_left < z_aggr)

    raw_left = rsp.aggr(
        rsp.select(k=idx, q=corresp_left, pred=rsp.equals, causal=False),
        v=per_pos_offset,
        default=0,
        reduction="mean",
    )

    q_off_left = np.where(valid_left, raw_left, 0)

    corresp_right = idx + z_aggr - n
    valid_right = (corresp_right > y_aggr) & (corresp_right < z_aggr)

    raw_right = rsp.aggr(
        rsp.select(k=idx, q=corresp_right, pred=rsp.equals, causal=False),
        v=per_pos_offset,
        default=0,
        reduction="mean",
    )

    q_off_right = np.where(valid_right, raw_right, 0)

    query_offset = np.where(
        is_uniform,
        q_off_uniform,
        np.where(matched_last == 1, q_off_left, q_off_right),
    )

    target_alpha = yiy + query_offset
    target_ind = np.where(idx > z_aggr, target_alpha, -1)

    final_slct = rsp.select(k=idx, q=target_ind, pred=rsp.equals, causal=False)

    out = rsp.aggr(
        final_slct,
        v=tn(s),
        default=ord("-"),
        reduction="mean",
    )

    out_view = "".join(chr(int(round(c))) for c in out)
    query_start = int(round(float(np.atleast_1d(z_aggr)[0]))) + 1

    return out_view[query_start:]


def run_model(model, batch):
    model.eval()
    with torch.no_grad():
        return model(batch["yq_io_padded"], batch)


def token_ids_from_batch(batch):
    target = batch["yq_padded"]

    if isinstance(target, list):
        target = torch.stack(target)

    if target.dim() == 1:
        target = target.unsqueeze(0)

    return target.long()


def prediction_matches_target(logits, target_ids):
    seq_len = min(logits.shape[1], target_ids.shape[1])
    pred = logits[:, :seq_len, :].argmax(dim=-1)
    target = target_ids[:, :seq_len]
    return bool(torch.equal(pred, target))


def find_example(loader, A, B, C):
    for batch in loader:
        if batch["A"][0] == A and batch["B"][0] == B and batch["C"][0] == C:
            return batch

    raise ValueError(f"Example not found: {A}>{B} | {C}")


Path("results").mkdir(exist_ok=True)

eval_df = pd.read_csv(EVAL_PATH)

cp = CheckPoint.from_pt(MODEL_PATH)
model = cp.load_model(verbose=False)
model.eval()

_, val_loader = cp.load_dataloaders(
    use_datasets=["train", "val"],
    batch_size=1,
)

rows = []

for i, row in eval_df.iterrows():
    task = row["transformation"]
    testlet = row["testlet"]

    A = row["A"]
    B = row["B"]
    C = row["C"]
    D = row["D"]

    print(f"[{i+1}/{len(eval_df)}] {task} / {testlet}: {A}>{B} | {C}>{D}")

    # RASP
    rasp_pred = run_rasp(
        alphabet=row["alphabet"],
        A=A,
        B=B,
        C=C,
    )

    rasp_correct = rasp_pred == D.replace(" ", "")

    # Transformer
    batch = find_example(val_loader, A, B, C)

    logits = run_model(model, batch)
    target_ids = token_ids_from_batch(batch)

    model_correct = prediction_matches_target(logits, target_ids)

    rows.append({
        "experiment_id": i,
        "transformation": task,
        "testlet": testlet,
        "alphabet": row["alphabet"],
        "A": A,
        "B": B,
        "C": C,
        "D": D,
        "rasp_prediction": rasp_pred,
        "rasp_correct": rasp_correct,
        "model_correct": model_correct,
    })


results = pd.DataFrame(rows)
results.to_csv(OUT_PATH, index=False)

print("\nSaved:", OUT_PATH)

print("\nPerformance by task/testlet:")
print(
    results.groupby(["transformation", "testlet"])
    .agg(
        n=("experiment_id", "count"),
        rasp_accuracy=("rasp_correct", "mean"),
        model_accuracy=("model_correct", "mean"),
    )
    .reset_index()
    .to_string(index=False)
)

print("\nOverall:")
print(
    results.agg(
        rasp_accuracy=("rasp_correct", "mean"),
        model_accuracy=("model_correct", "mean"),
    )
)
