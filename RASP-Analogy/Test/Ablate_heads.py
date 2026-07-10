"""
All-head encoder ablation,
reading examples from eval_pred_succ_shift.csv.

This version reports:
  - changed_from_baseline : ablated output != this example's own
                             (possibly-wrong) unablated output.
                             Meaningful for every task, every example.
  - changed_from_correct  : ablated output != the ground-truth target.
                             Only meaningful when the example was
                             CORRECT at baseline (base_correct == True);
                             recorded as None otherwise, since "did a
                             wrong answer become a different wrong
                             answer" is not the same claim as "did a
                             correct answer become incorrect."
"""

from pathlib import Path
import sys
MLC_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MLC_DIR))
from checkpoint import CheckPoint
import pandas as pd
import torch


MODEL_PATH = (
    MLC_DIR
    / "models"
    / "num_permuted_alphabets"
    / "MLC_batchalph_dallstudy1_copy_perm200_nep20.pt"
)
EXPERIMENTS_PATH = "RASP-Analogy/Datasets/eval_pred_succ_shift.csv"
OUT_PATH = "results/ablation_all_heads_fixed.csv"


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


def argmax_matches(logits, target_ids):
    """Sequence-level exact match against the given target tensor."""
    seq_len = min(logits.shape[1], target_ids.shape[1])
    pred = logits[:, :seq_len, :].argmax(dim=-1)
    tgt = target_ids[:, :seq_len]
    return bool(torch.equal(pred, tgt))


def find_example(loader, A, B, C):
    for batch in loader:
        if batch["A"][0] == A and batch["B"][0] == B and batch["C"][0] == C:
            return batch
    raise ValueError(f"Could not find example: {A} > {B} | {C}")

def ablate_mha_head(model, batch, attn_module, head_idx):
    """
    Ablates one head by zeroing its slice in out_proj.weight.
    Works for encoder self-attn, decoder self-attn, and decoder cross-attn.
    """
    head_dim = attn_module.embed_dim // attn_module.num_heads
    start = head_idx * head_dim
    end = start + head_dim

    old_weight = attn_module.out_proj.weight.data[:, start:end].clone()
    attn_module.out_proj.weight.data[:, start:end] = 0

    y = run_model(model, batch)

    attn_module.out_proj.weight.data[:, start:end].copy_(old_weight)

    return y


def max_logit_diff(y_normal, y_ablate):
    return float((y_normal - y_ablate).abs().max().item())


def tensor_to_string(t):
    return str(t.detach().cpu().tolist())


def run_module_sweep(model, batch, module_name, layers, get_attn, y_normal,
                      base_correct, target_ids, exp_meta, rows):
    normal_argmax = y_normal.argmax(dim=-1)

    for layer_idx, layer in enumerate(layers):
        attn = get_attn(layer)

        for head_idx in range(attn.num_heads):
            y_ablate = ablate_mha_head(model, batch, attn, head_idx)
            ablated_argmax = y_ablate.argmax(dim=-1)

            changed_from_baseline = not torch.equal(normal_argmax, ablated_argmax)

            # Only defined when the example was correct before ablation
            # otherwise "changed from correct" is not a meaningful claim.
            changed_from_correct = (
                (not argmax_matches(y_ablate, target_ids))
                if base_correct else None
            )

            rows.append({
                **exp_meta,
                "module": module_name,
                "layer": layer_idx,
                "head": head_idx,
                "base_correct": base_correct,
                "normal_argmax": tensor_to_string(normal_argmax),
                "ablated_argmax": tensor_to_string(ablated_argmax),
                "changed_from_baseline": changed_from_baseline,
                "changed_from_correct": changed_from_correct,
                "max_logit_diff": max_logit_diff(y_normal, y_ablate),
            })


Path("results").mkdir(exist_ok=True)

cp = CheckPoint.from_pt(MODEL_PATH)
model = cp.load_model(verbose=False)
model.eval()

_, val_loader = cp.load_dataloaders(use_datasets=["train", "val"], batch_size=1)

experiments = pd.read_csv(EXPERIMENTS_PATH)

rows = []

for exp_id, exp in experiments.iterrows():
    transformation = exp["transformation"]
    A, B, C, D = exp["A"], exp["B"], exp["C"], exp["D"]

    print(f"\n[{exp_id + 1}/{len(experiments)}] {transformation}: {A}>{B} | {C}>{D}")

    batch = find_example(val_loader, A, B, C)
    target_ids = get_target(batch)

    y_normal = run_model(model, batch)
    base_correct = argmax_matches(y_normal, target_ids)

    print("normal argmax:", y_normal.argmax(dim=-1), "| base_correct:", base_correct)

    exp_meta = {
        "experiment_id": exp_id,
        "transformation": transformation,
        "A": A, "B": B, "C": C, "D": D,
        "problem": batch["problem"][0],
    }

    run_module_sweep(
        model, batch, "encoder_self", model.transformer.encoder.layers,
        lambda layer: layer.self_attn,
        y_normal, base_correct, target_ids, exp_meta, rows,
    )
    run_module_sweep(
        model, batch, "decoder_self", model.transformer.decoder.layers,
        lambda layer: layer.self_attn,
        y_normal, base_correct, target_ids, exp_meta, rows,
    )
    run_module_sweep(
        model, batch, "decoder_cross", model.transformer.decoder.layers,
        lambda layer: layer.multihead_attn,
        y_normal, base_correct, target_ids, exp_meta, rows,
    )


df = pd.DataFrame(rows)
df.to_csv(OUT_PATH, index=False)

print("\nSaved:", OUT_PATH)

correct_baseline = df[df["base_correct"] == True]


# ------------------------------------------------------------------
# Per-task, encoder-only: pred/succ/fix
# ------------------------------------------------------------------
# Splits pred/succ/fix out separately and restricts to encoder_self.


print("\nENCODER-ONLY, PER-TASK: mean 'changed_from_correct'")
print("=" * 60)

encoder_correct = correct_baseline[correct_baseline["module"] == "encoder_self"]

per_task_encoder = (
    encoder_correct
    .groupby(["transformation", "layer", "head"])["changed_from_correct"]
    .mean()
    .reset_index()
    .sort_values(["transformation", "changed_from_correct"], ascending=[True, False])
)

for task in sorted(per_task_encoder["transformation"].unique()):
    print(f"\n{task}")
    print("-" * 40)
    sub = per_task_encoder[per_task_encoder["transformation"] == task]
    for _, r in sub.iterrows():
        # +1 on layer only, per thesis convention (1-indexed layers,
        # +1-indexed heads)
        print(
            f"  L{int(r['layer']) + 1}H{int(r['head']) +1}: "
            f"{r['changed_from_correct']:.3f}"
        )

per_task_encoder.to_csv(
    Path(OUT_PATH).parent / "encoder_changed_from_correct_by_task.csv",
    index=False,
)
print(
    "\nSaved:",
    Path(OUT_PATH).parent / "encoder_changed_from_correct_by_task.csv",
)


# ------------------------------------------------------------------
# Shift: mean max logit diff per head, across all modules
# ------------------------------------------------------------------
# Shift has no correct baseline to lose, so it is scored by mean
# logit perturbation instead of argmax change

print("\nSHIFT: mean max logit diff per head (all modules)")
print("=" * 60)

shift_df = df[
    (df["transformation"] == "shift")
    & (df["module"] == "encoder_self")
]

shift_summary = (
    shift_df.groupby(["layer", "head"])
    .agg(
        mean_max_logit_diff=("max_logit_diff", "mean"),
        median_max_logit_diff=("max_logit_diff", "median"),
        argmax_changed=("changed_from_baseline", "mean"),
    )
    .sort_values("mean_max_logit_diff", ascending=False)
    .reset_index()
)

for rank, (_, r) in enumerate(shift_summary.iterrows(), start=1):
    print(
        f"  #{rank:2d}  "
        f"L{int(r['layer']) + 1}H{int(r['head']) + 1}: "
        f"mean={r['mean_max_logit_diff']:.2f}  "
        f"median={r['median_max_logit_diff']:.2f}  "
        f"argmax_changed={r['argmax_changed']:.2f}"
    )

shift_summary.to_csv(
    Path(OUT_PATH).parent / "shift_mean_max_logit_diff.csv",
    index=False,
)
print("\nSaved:", Path(OUT_PATH).parent / "shift_mean_max_logit_diff.csv")