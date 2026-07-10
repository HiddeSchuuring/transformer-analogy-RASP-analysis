"""
Compare FIX RASP selectors against trained model attention heads.

Mirrors the pred/succ/shift head-alignment script, but uses the 
fix.rasp algorithm.
"""

import re
import pandas as pd
import numpy as np
import torch
from pathlib import Path
import matplotlib.pyplot as plt
import np_rasp as rsp
import sys
MLC_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MLC_DIR))
from checkpoint import CheckPoint
from extractor import Extractor


# ----------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------

MODEL_PATH = "models/num_permuted_alphabets/MLC_batchalph_dallstudy1_copy_perm200_nep20.pt"
EVAL_PATH = "RASP-Analogy/Datasets/fix_eval_100_seen_unseen.csv"   # fix-only eval set

OUT_DIR = Path("results/head_alignment_fix")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DUMP_DIR = OUT_DIR / "comparison_dump"
DUMP_DIR.mkdir(parents=True, exist_ok=True)

SAVE_EXAMPLE_DUMPS = True
MAX_DUMP_EXAMPLES = None


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------

def safe_name(x):
    x = str(x)
    x = re.sub(r"[^a-zA-Z0-9_\-]+", "_", x)
    return x[:80]


def tn(txt):
    return [ord(t) for t in txt]


def to_matrix(slct):
    if hasattr(slct, "matrix"):
        return np.asarray(slct.matrix, dtype=float)
    if hasattr(slct, "array"):
        return np.asarray(slct.array, dtype=float)
    return np.asarray(slct, dtype=float)


def tokens_from_string(s):
    return list(s)


# ----------------------------------------------------------------------
# RASP selectors (fix algorithm -- majority-offset vote)
# ----------------------------------------------------------------------

def run_rasp_selectors(alphabet, A, B, C):
    alphabet = alphabet.replace(" ", "")
    A = A.replace(" ", "")
    B = B.replace(" ", "")
    C = C.replace(" ", "")

    s = f"{alphabet}|{A}>{B}|{C}"
    n = len(s)
    idx = rsp.indices(s)
    last_pos = n - 1

    gtslct = rsp.select(k=tn(s), q=tn(">") * n, pred=rsp.equals, causal=False)
    y_aggr = rsp.aggr(gtslct, v=idx, reduction="mean")

    ppslct = rsp.select(k=tn(s), q=tn("|") * n, pred=rsp.equals, causal=False)
    x_aggr = rsp.aggr(ppslct, v=idx, reduction="min")
    z_aggr = rsp.aggr(ppslct, v=idx, reduction="max")

    smslct = rsp.select(k=tn(s), q=tn(s), pred=rsp.equals, causal=False)
    fstind = smslct & rsp.select(k=idx, q=x_aggr + 1, pred=rsp.lt, causal=False)
    yiy = rsp.aggr(fstind, v=idx, reduction="mean")

    # ------------------------------------------------------------
    # FIX branch
    # ------------------------------------------------------------
    query_first_pos = z_aggr + 1
    query_length = last_pos - query_first_pos + 1

    key_in_query_slct = rsp.select(k=idx, q=z_aggr, pred=rsp.gt, causal=False)
    in_query = idx > z_aggr

    fix_offset = yiy - (idx - query_first_pos)

    match_offset_slct = (
        rsp.select(k=fix_offset, q=fix_offset, pred=rsp.equals, causal=False)
        & key_in_query_slct
    )
    offset_count = match_offset_slct.sum(axis=-1)

    is_minority = (offset_count * 2) < query_length
    needs_fix = in_query & is_minority

    majority_mask_slct = rsp.select(
        k=is_minority.astype(int), q=np.zeros_like(idx), pred=rsp.equals, causal=False
    )
    majority_key_slct = key_in_query_slct & majority_mask_slct
    majority_offset = rsp.aggr(majority_key_slct, v=fix_offset, reduction="mean")

    target_alpha = np.where(
        needs_fix, majority_offset + (idx - query_first_pos), yiy
    )
    target_ind = np.where(in_query, target_alpha, -1)

    final_slct = rsp.select(k=idx, q=target_ind, pred=rsp.equals, causal=False)

    sels = {
        "separator_arrow": to_matrix(gtslct),
        "separator_pipe": to_matrix(ppslct),
        "matching": to_matrix(smslct),
        # was "prev_neighbor" / "next_neighbor" under the old algorithm.
        # match_offset: the consistency-check relation each query
        # position uses to decide if it agrees with the rest of the run.
        "match_offset": to_matrix(match_offset_slct),
        # majority_group: the consensus source actually used to
        # reconstruct the corrupted token's value.
        "majority_group": to_matrix(majority_key_slct),
        "output": to_matrix(final_slct),
    }

    return s, sels


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------

def mass_on_target(attn, sel, eps=1e-9):
    active = sel.sum(axis=1) > 0
    if not active.any():
        return np.nan
    A = attn[active]
    S = sel[active]
    return float(np.mean((A * S).sum(axis=1) / (A.sum(axis=1) + eps)))


def chance_level(sel):
    active = sel.sum(axis=1) > 0
    if not active.any():
        return np.nan
    return float(np.mean(sel[active].sum(axis=1) / sel.shape[1]))


# ----------------------------------------------------------------------
# Attention extraction
# ----------------------------------------------------------------------

def extract_attention(model, batch):
    extractor = Extractor(model)
    extractor.register()
    was_training = model.training
    model.train()

    with torch.no_grad():
        _ = model(batch["yq_io_padded"], batch)

    if not was_training:
        model.eval()

    heads = {}
    for layer_name, attn in extractor.attention.items():
        arr = attn[0].detach().cpu().numpy()
        for h in range(arr.shape[0]):
            heads[f"{layer_name}_H{h}"] = arr[h]

    extractor.remove()

    if len(heads) == 0:
        print("decoder attention keys:", extractor.decoder_attention.keys())
        raise RuntimeError("Extractor captured no encoder attention heads.")

    return heads


def find_example(loader, A, B, C):
    for batch in loader:
        if batch["A"][0] == A and batch["B"][0] == B and batch["C"][0] == C:
            return batch
    raise ValueError(f"not found: {A}>{B} | {C}")


# ----------------------------------------------------------------------
# Dump one example
# ----------------------------------------------------------------------

def dump_example(i, row, s, sels, model_heads):
    folder_name = (
        f"example_{i:03d}_"
        f"{safe_name(row['transformation'])}_"
        f"{safe_name(row['A'])}_"
        f"{safe_name(row['B'])}_"
        f"{safe_name(row['C'])}"
    )
    ex_dir = DUMP_DIR / folder_name
    ex_dir.mkdir(parents=True, exist_ok=True)

    (ex_dir / "string.txt").write_text(s)
    tokens = tokens_from_string(s)
    (ex_dir / "tokens.txt").write_text("\n".join(tokens))

    pd.DataFrame([{
        "experiment_id": i,
        "transformation": row["transformation"],
        "testlet": row["testlet"],
        "alphabet": row["alphabet"],
        "A": row["A"], "B": row["B"], "C": row["C"],
        "string": s,
    }]).to_csv(ex_dir / "meta.csv", index=False)

    for name, sel in sels.items():
        np.save(ex_dir / f"{name}.npy", sel.astype(np.float32))

    layers = sorted(set(int(k.split("_")[1]) for k in model_heads.keys()))
    for layer in layers:
        layer_items = []
        for key in sorted(model_heads.keys()):
            if key.startswith(f"layer_{layer}_H"):
                head = int(key.split("_H")[1])
                layer_items.append((head, model_heads[key]))
        layer_items = sorted(layer_items, key=lambda x: x[0])
        layer_heads = np.stack([attn.astype(np.float32) for _, attn in layer_items])
        np.save(ex_dir / f"layer_{layer}.npy", layer_heads)

    return ex_dir


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

cp = CheckPoint.from_pt(MODEL_PATH)
model = cp.load_model(verbose=False)
model.eval()

_, val_loader = cp.load_dataloaders(use_datasets=["train", "val"], batch_size=1)

eval_df = pd.read_csv(EVAL_PATH)

records = []
printed_modules = False

for i, row in eval_df.iterrows():
    s, sels = run_rasp_selectors(row["alphabet"], row["A"], row["B"], row["C"])
    n = len(s)

    batch = find_example(val_loader, row["A"], row["B"], row["C"])
    model_heads = extract_attention(model, batch)

    if not printed_modules:
        print("Captured model heads:", sorted(model_heads.keys()))
        print("Number of heads captured:", len(model_heads))
        printed_modules = True

    if SAVE_EXAMPLE_DUMPS:
        should_dump = MAX_DUMP_EXAMPLES is None or i < MAX_DUMP_EXAMPLES
        if should_dump:
            ex_dir = dump_example(i, row, s, sels, model_heads)
            if i == 0:
                print(f"Example dumps saved to: {DUMP_DIR}")
                print(f"First example dump: {ex_dir}")

    for head_name, attn_matrix in model_heads.items():
        layer = int(head_name.split("_")[1])
        head = int(head_name.split("_H")[1])

        n2 = min(n, attn_matrix.shape[0], attn_matrix.shape[1])
        A = attn_matrix[:n2, :n2]

        for sel_name, sel in sels.items():
            S = sel[:n2, :n2]
            score = mass_on_target(A, S)
            ch = chance_level(S)

            records.append({
                "experiment_id": i,
                "transformation": row["transformation"],
                "testlet": row["testlet"],
                "selector": sel_name,
                "layer": layer,
                "head": head,
                "head_name": head_name,
                "score": score,
                "chance": ch,
                "lift": score - ch,
            })

    if (i + 1) % 25 == 0:
        print(f"  {i + 1}/{len(eval_df)}")


# ----------------------------------------------------------------------
# Average + save ranked table
# ----------------------------------------------------------------------

if len(records) == 0:
    raise RuntimeError("No attention heads were scored.")

res = pd.DataFrame(records)
res.to_csv(OUT_DIR / "head_alignment_all_examples.csv", index=False)

summary = (
    res.groupby(["selector", "layer", "head", "head_name"])
    .agg(score=("score", "mean"), chance=("chance", "mean"),
         lift=("lift", "mean"), n=("experiment_id", "count"))
    .reset_index()
)

summary["rank"] = (
    summary.groupby("selector")["score"].rank(method="first", ascending=False).astype(int)
)
summary = summary.sort_values(["selector", "rank"])
summary.to_csv(OUT_DIR / "head_alignment_scores.csv", index=False)


# ----------------------------------------------------------------------
# Print report
# ----------------------------------------------------------------------

best = summary[summary["rank"] == 1]
print("\nBest-aligning head per RASP selector (fix):")
for _, sub in best.iterrows():
    print(
        f"  {sub['selector']:18s} -> {sub['head_name']}  "
        f"layer {int(sub['layer'])}  head {int(sub['head'])}  "
        f"Alignment={sub['score']:.3f}  (chance {sub['chance']:.3f}, score {sub['lift']:+.3f})"
    )


# ----------------------------------------------------------------------
# Heatmaps
# ----------------------------------------------------------------------

for sel_name in summary["selector"].unique():
    sub = summary[summary.selector == sel_name]
    layers = sorted(sub["layer"].unique())
    H = int(sub["head"].max()) + 1
    grid = np.full((len(layers), H), np.nan)

    for _, r in sub.iterrows():
        grid[layers.index(r["layer"]), int(r["head"])] = r["score"]

    fig, ax = plt.subplots(figsize=(1.1 * H + 2, 0.5 * len(layers) + 2))
    im = ax.imshow(grid, cmap="magma", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(H))
    ax.set_yticks(range(len(layers)))
    ax.set_yticklabels([f"layer {l}" for l in layers], fontsize=7)
    ax.set_xlabel("head")
    ax.set_title(f"{sel_name}  (chance {sub['chance'].mean():.2f})", fontsize=10)

    l, h = np.unravel_index(np.nanargmax(grid), grid.shape)
    ax.scatter([h], [l], s=140, facecolors="none", edgecolors="cyan", lw=2)
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.savefig(OUT_DIR / f"heatmap_{sel_name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

print("\nSaved:")
print(" ", OUT_DIR / "head_alignment_all_examples.csv")
print(" ", OUT_DIR / "head_alignment_scores.csv")
print(" ", OUT_DIR / "heatmap_*.png")
if SAVE_EXAMPLE_DUMPS:
    print(" ", DUMP_DIR)