"""
Evaluates the causal importance of individual encoder attention heads for the
fix task using head ablations. For each correctly solved evaluation example,
the script independently ablates every encoder head, reruns the model, and
records whether the ablation causes the model's argmax prediction to become
incorrect.
"""

import pandas as pd
import torch
from pathlib import Path
import sys

MLC_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MLC_DIR))

from checkpoint import CheckPoint


DATA_PATH = "RASP-Analogy/Datasets/fix_eval_100_seen_unseen.csv"
OUT_PATH = "results/fix_head_ablation_results.csv"

MODEL_PATH = (
    MLC_DIR
    / "models"
    / "num_permuted_alphabets"
    / "MLC_batchalph_dallstudy1_copy_perm200_nep20.pt"
)


def clean(x):
    return str(x).replace(" ", "")


def run_model(model, batch):
    model.eval()
    with torch.no_grad():
        return model(batch["yq_io_padded"], batch)


def get_target(batch):
    target = batch["yq_padded"]
    if isinstance(target, list):
        target = torch.stack(target)
    if target.dim() == 1:
        target = target.unsqueeze(0)
    return target.long()


def argmax_correct(logits, target_ids):
    seq_len = min(logits.shape[1], target_ids.shape[1])
    pred = logits[:, :seq_len, :].argmax(dim=-1)
    tgt = target_ids[:, :seq_len]
    return bool(torch.equal(pred, tgt))


def get_head_modules(model):
    heads = []
    for layer_idx, layer in enumerate(model.transformer.encoder.layers):
        for h in range(layer.self_attn.num_heads):
            heads.append((f"L{layer_idx}H{h}", layer.self_attn, h, layer_idx))
    return heads


def ablate_head(attn_module, head_idx):
    embed_dim = attn_module.out_proj.weight.shape[0]
    n_heads = attn_module.num_heads
    head_dim = embed_dim // n_heads

    start = head_idx * head_dim
    end = start + head_dim

    saved = attn_module.out_proj.weight.data[:, start:end].clone()
    attn_module.out_proj.weight.data[:, start:end] = 0.0

    def restore():
        attn_module.out_proj.weight.data[:, start:end] = saved

    return restore


def main():
    Path("results").mkdir(exist_ok=True)

    cp = CheckPoint.from_pt(MODEL_PATH)
    model = cp.load_model(verbose=False)
    model.eval()

    _, val_loader = cp.load_dataloaders(
        use_datasets=["train", "val"],
        batch_size=1,
    )

    print("Building val lookup...")
    val_lookup = {}
    for batch in val_loader:
        key = (
            clean(batch["A"][0]),
            clean(batch["B"][0]),
            clean(batch["C"][0]),
        )
        val_lookup[key] = batch
    print(f"Val lookup built: {len(val_lookup)} entries")

    df = pd.read_csv(DATA_PATH)
    head_list = get_head_modules(model)

    rows = []
    n_total = len(df)
    n_found = 0
    n_skipped = 0

    for exp_id, row in df.iterrows():
        A = clean(row["A"])
        B = clean(row["B"])
        C = clean(row["C"])
        D = clean(row["D"])

        batch = val_lookup.get((A, B, C))

        if batch is None:
            print(f"[{exp_id}] not found: {A}>{B}|{C}")
            n_skipped += 1
            continue

        n_found += 1
        target = get_target(batch)

        logits_base = run_model(model, batch)
        base_correct = argmax_correct(logits_base, target)

        if not base_correct:
            continue

        for head_name, attn_module, head_idx, layer_idx in head_list:
            restore = ablate_head(attn_module, head_idx)
            logits_abl = run_model(model, batch)
            restore()

            abl_correct = argmax_correct(logits_abl, target)
            argmax_change = int(not abl_correct)

            rows.append({
                "experiment_id": exp_id,
                "transformation": row.get("transformation", "fix"),
                "testlet": row.get("testlet", ""),
                "A": A,
                "B": B,
                "C": C,
                "D": D,
                "head": f"L{layer_idx + 1}H{head_idx + 1}",
                "layer": layer_idx +1,
                "head_idx": head_idx + 1,
                "argmax_change": argmax_change,
            })

        if (exp_id + 1) % 10 == 0:
            print(f"{exp_id + 1}/{n_total} | found: {n_found} | skipped: {n_skipped}")

    if not rows:
        print("\nNo results — none of the CSV examples were found in the val loader.")
        return

    results = pd.DataFrame(rows)
    results.to_csv(OUT_PATH, index=False)

    print("\nSaved:", OUT_PATH)

    print("\nArgmax change per head:")
    summary = (
        results.groupby("head")
        .agg(
            n=("experiment_id", "nunique"),
            argmax_change=("argmax_change", "mean"),
        )
        .sort_values("argmax_change", ascending=False)
        .reset_index()
    )

    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()