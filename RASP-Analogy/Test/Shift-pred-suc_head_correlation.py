"""
Compare RASP selectors against trained model attention heads.

Also dumps every example to:

results/head_alignment/comparison_dump/example_000_...

Each example folder contains:
- string.txt
- tokens.txt
- meta.csv
- one .npy file per RASP selector
- layer_0.npy, layer_1.npy, layer_2.npy, ... containing all heads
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

MODEL_PATH = (
    MLC_DIR
    / "models"
    / "num_permuted_alphabets"
    / "MLC_batchalph_dallstudy1_copy_perm200_nep20.pt"
)
EVAL_PATH  = "RASP-Analogy/datasets/eval_pred_succ_shift.csv"

OUT_DIR = Path("results/head_alignment")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DUMP_DIR = OUT_DIR / "comparison_dump"
DUMP_DIR.mkdir(parents=True, exist_ok=True)

SAVE_EXAMPLE_DUMPS = True

# Set to e.g. 20 if you only want the first 20 examples dumped.
# Keep None to dump all examples.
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
# RASP selectors
# ----------------------------------------------------------------------

def run_rasp_selectors(alphabet, A, B, C):
    alphabet = alphabet.replace(" ", "")
    A = A.replace(" ", "")
    B = B.replace(" ", "")
    C = C.replace(" ", "")
 
    s = f"{alphabet}|{A}>{B}|{C}"
    n = len(s)
    idx = rsp.indices(s)

    # === Layer 1: Find operator ===
    gtslct = rsp.select(k=tn(s), q=tn(">") * n, pred=rsp.equals, causal=False)
    y_aggr = rsp.aggr(gtslct, v=idx, reduction="mean")
 
    # === Layer 2: Find separators ===
    ppslct = rsp.select(k=tn(s), q=tn("|") * n, pred=rsp.equals, causal=False)
    p1slct = ppslct & rsp.select(k=idx, q=y_aggr, pred=rsp.lt, causal=False)
    p2slct = ppslct & rsp.select(k=idx, q=y_aggr, pred=rsp.gt, causal=False)
    x_aggr = rsp.aggr(p1slct, v=idx, reduction="mean")
    z_aggr = rsp.aggr(p2slct, v=idx, reduction="mean")
 
    # === Layer 3: Alphabet position mapping ===
    # fstind restricts matches to the alphabet zone (indices < x_aggr+1),
    # exactly as in the DSL script -- matches the .rasp source 1:1.
    matchslct = rsp.select(k=tn(s), q=tn(s), pred=rsp.equals, causal=False)
    fstind = matchslct & rsp.select(k=idx, q=x_aggr + 1, pred=rsp.lt, causal=False)
    yiy = rsp.aggr(fstind, v=idx, reduction="mean")
 
    # === Layer 4: Per-position offset from the example ===
    corresp_in_pos = idx - y_aggr + x_aggr
    ex_in_slct = rsp.select(k=idx, q=corresp_in_pos, pred=rsp.equals, causal=False)
    in_alpha_at_out = rsp.aggr(ex_in_slct, v=yiy, reduction="mean")
    per_pos_offset = yiy - in_alpha_at_out
 
    # === Layer 5: Matching head; detects the transformation type ===
    aligned_match = matchslct & rsp.select(
        k=idx, q=corresp_in_pos, pred=rsp.equals, causal=False
    )
    is_matched = rsp.aggr(aligned_match, v=np.ones(n), default=0, reduction="mean")
 
    matched_first = rsp.aggr(
        rsp.select(k=idx, q=y_aggr + 1, pred=rsp.equals, causal=False),
        v=is_matched, reduction="mean",
    )
    matched_last = rsp.aggr(
        rsp.select(k=idx, q=z_aggr - 1, pred=rsp.equals, causal=False),
        v=is_matched, reduction="mean",
    )
 
    is_uniform = (matched_first == 0) & (matched_last == 0)
 
    off_first = rsp.aggr(
        rsp.select(k=idx, q=y_aggr + 1, pred=rsp.equals, causal=False),
        v=per_pos_offset, reduction="mean",
    )
 
    # === Layer 6: Three candidate query offsets ===
    q_off_uniform = off_first
 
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
 
    # === Layer 7: Pick the offset for this transformation type ===
    query_offset = np.where(
        is_uniform,
        q_off_uniform,
        np.where(matched_last == 1, q_off_left, q_off_right),
    )
 
    # === Layer 8: Apply to the query ===
    target_alpha = yiy + query_offset
    target_ind = np.where(idx > z_aggr, target_alpha, -1)
    final_slct = rsp.select(k=idx, q=target_ind, pred=rsp.equals, causal=False)
 
    same = to_matrix(matchslct)
 
    sels = {
        "separator_arrow": to_matrix(gtslct),
        "separator_pipe": to_matrix(ppslct),
        "matching": same,
        "matching_offdiag": same * (1 - np.eye(n)),
        "align_in_out": to_matrix(ex_in_slct),
        "aligned_match": to_matrix(aligned_match),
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

    # This often disables optimized transformer fast paths,
    # making attention weights available.
    model.train()

    with torch.no_grad():
        _ = model(batch["yq_io_padded"], batch)

    if not was_training:
        model.eval()

    heads = {}

    for layer_name, attn in extractor.attention.items():
        arr = attn[0].detach().cpu().numpy()  # [heads, q, k]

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
# Dump one example for manual comparison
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

    # Save readable string/tokens
    (ex_dir / "string.txt").write_text(s)

    tokens = tokens_from_string(s)
    (ex_dir / "tokens.txt").write_text("\n".join(tokens))

    # Save metadata
    pd.DataFrame([{
        "experiment_id": i,
        "transformation": row["transformation"],
        "testlet": row["testlet"],
        "alphabet": row["alphabet"],
        "A": row["A"],
        "B": row["B"],
        "C": row["C"],
        "string": s,
    }]).to_csv(ex_dir / "meta.csv", index=False)

    # Save RASP selectors
    for name, sel in sels.items():
        np.save(ex_dir / f"{name}.npy", sel.astype(np.float32))

    # Save model attention as one file per layer: [heads, query, key]
    layers = sorted(set(int(k.split("_")[1]) for k in model_heads.keys()))

    for layer in layers:
        layer_items = []

        for key in sorted(model_heads.keys()):
            if key.startswith(f"layer_{layer}_H"):
                head = int(key.split("_H")[1])
                layer_items.append((head, model_heads[key]))

        layer_items = sorted(layer_items, key=lambda x: x[0])

        layer_heads = np.stack([
            attn.astype(np.float32)
            for _, attn in layer_items
        ])

        np.save(ex_dir / f"layer_{layer}.npy", layer_heads)

    return ex_dir


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

cp = CheckPoint.from_pt(MODEL_PATH)
model = cp.load_model(verbose=False)
model.eval()

_, val_loader = cp.load_dataloaders(
    use_datasets=["train", "val"],
    batch_size=1,
)

eval_df = pd.read_csv(EVAL_PATH)

records = []
printed_modules = False

for i, row in eval_df.iterrows():
    s, sels = run_rasp_selectors(
        row["alphabet"],
        row["A"],
        row["B"],
        row["C"],
    )

    n = len(s)

    batch = find_example(
        val_loader,
        row["A"],
        row["B"],
        row["C"],
    )

    model_heads = extract_attention(model, batch)

    if not printed_modules:
        print("Captured model heads:")
        print(sorted(model_heads.keys()))
        print("Number of heads captured:", len(model_heads))
        printed_modules = True

    # Save manual comparison dump
    if SAVE_EXAMPLE_DUMPS:
        should_dump = MAX_DUMP_EXAMPLES is None or i < MAX_DUMP_EXAMPLES

        if should_dump:
            ex_dir = dump_example(i, row, s, sels, model_heads)

            if i == 0:
                print(f"Example dumps are being saved to: {DUMP_DIR}")
                print(f"First example dump: {ex_dir}")

    # Score every selector against every captured head
    for head_name, attn_matrix in model_heads.items():
        # example head_name: layer_0_H4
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
    res.groupby(["transformation", "selector", "layer", "head", "head_name"])
    .agg(
        score=("score", "mean"),
        chance=("chance", "mean"),
        lift=("lift", "mean"),
        n=("experiment_id", "count"),
    )
    .reset_index()
)

summary["rank"] = (
    summary.groupby(["transformation", "selector"])["score"]
    .rank(method="first", ascending=False)
    .astype(int)
)

summary = summary.sort_values(["transformation", "selector", "rank"])
summary.to_csv(OUT_DIR / "head_alignment_scores.csv", index=False)


# ----------------------------------------------------------------------
# Print report
# ----------------------------------------------------------------------

print("\nBest-aligning head per RASP selector:")
best = summary[summary["rank"] == 1]

print("\nBest-aligning head per RASP selector, by transformation:")
for trans in sorted(best["transformation"].unique()):
    print(f"\n=== {trans} ===")
    for _, sub in best[best.transformation == trans].iterrows():
        print(
            f"  {sub['selector']:18s} -> {sub['head_name']}  "
            f"layer {int(sub['layer'])}  head {int(sub['head'])}  "
            f"Alignment={sub['score']:.3f}  "
            f"(chance {sub['chance']:.3f}, score {sub['lift']:+.3f}, n={int(sub['n'])})"
        )


# ----------------------------------------------------------------------
# Heatmaps over layer/head
# ----------------------------------------------------------------------

for trans in summary["transformation"].unique():
    for sel_name in summary["selector"].unique():
        sub = summary[(summary.selector == sel_name) &
                      (summary.transformation == trans)]
        if sub.empty:
            continue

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
        ax.set_title(f"{trans} — {sel_name}  (chance {sub['chance'].mean():.2f})",
                     fontsize=10)

        l, h = np.unravel_index(np.nanargmax(grid), grid.shape)
        ax.scatter([h], [l], s=140, facecolors="none", edgecolors="cyan", lw=2)
        fig.colorbar(im, ax=ax, fraction=0.04)
        fig.savefig(OUT_DIR / f"heatmap_{safe_name(trans)}_{sel_name}.png",
                    dpi=150, bbox_inches="tight")
        plt.close(fig)

print("\nSaved:")
print(" ", OUT_DIR / "head_alignment_all_examples.csv")
print(" ", OUT_DIR / "head_alignment_scores.csv")
print(" ", OUT_DIR / "heatmap_*.png")

if SAVE_EXAMPLE_DUMPS:
    print(" ", DUMP_DIR)