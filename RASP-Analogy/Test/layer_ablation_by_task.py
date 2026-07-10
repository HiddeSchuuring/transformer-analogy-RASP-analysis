"""
This script runs encoder layer ablations to test which encoder layers are necessary for
each task. The script evaluates pred, succ, shift, and fix examples separately,
keeps only examples the model solves correctly at baseline, then removes each
encoder layer or layer combination and measures how often the model remains
correct. It reports argmax change from correct results per task and for all tasks pooled.
"""
from pathlib import Path
import sys
MLC_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MLC_DIR))
from checkpoint import CheckPoint
import pandas as pd
import torch


MODEL_PATH = "models/num_permuted_alphabets/MLC_batchalph_dallstudy1_copy_perm200_nep20.pt"
EXPERIMENTS_PATH = "RASP-Analogy/Datasets/eval_all_rasp.csv"


LAYER_LABELS = {
    "remove_L0": "remove Layer 1",
    "remove_L1": "remove Layer 2",
    "remove_L2": "remove Layer 3",
    "remove_L0_L1": "remove Layers 1+2",
    "remove_L0_L2": "remove Layers 1+3",
    "remove_L1_L2": "remove Layers 2+3",
    "remove_L0_L1_L2": "remove Layers 1+2+3",
}

CONDITIONS = {
    "remove_L0": [0],
    "remove_L1": [1],
    "remove_L2": [2],
    "remove_L0_L1": [0, 1],
    "remove_L0_L2": [0, 2],
    "remove_L1_L2": [1, 2],
    "remove_L0_L1_L2": [0, 1, 2],
}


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
        if (
            batch["A"][0] == A
            and batch["B"][0] == B
            and batch["C"][0] == C
        ):
            return batch

    raise ValueError(f"Example not found: {A}>{B} | {C}")


def ablate_layer(attn_module):
    old_weight = attn_module.out_proj.weight.data.clone()
    old_bias = None

    if attn_module.out_proj.bias is not None:
        old_bias = attn_module.out_proj.bias.data.clone()

    attn_module.out_proj.weight.data.zero_()

    if attn_module.out_proj.bias is not None:
        attn_module.out_proj.bias.data.zero_()

    def restore():
        attn_module.out_proj.weight.data.copy_(old_weight)

        if old_bias is not None:
            attn_module.out_proj.bias.data.copy_(old_bias)

    return restore


def evaluate_condition(model, batch, target_ids, layer_indices):
    """Ablate the given (0-indexed) encoder layers, run the model, restore."""
    restores = []

    try:
        for layer_idx in layer_indices:
            restore = ablate_layer(
                model.transformer.encoder.layers[layer_idx].self_attn
            )
            restores.append(restore)

        y = run_model(model, batch)

        return prediction_matches_target(y, target_ids)

    finally:
        for restore in reversed(restores):
            restore()


def canonical_task(t):
    """
    Buckets the raw `transformation` label into one of the four tasks
    this thesis tracks (pred/succ/shift/fix). Anything else (sort,
    reverse, etc.) is skipped -- returns None.
    """
    t = str(t).lower()

    if "fix" in t:
        return "fix"
    if "predecessor" in t or "pred" in t:
        return "pred"
    if "successor" in t or "succ" in t:
        return "succ"
    if "shift" in t:
        return "shift"

    return None


cp = CheckPoint.from_pt(MODEL_PATH)

model = cp.load_model(verbose=False)

_, val_loader = cp.load_dataloaders(
    use_datasets=["train", "val"],
    batch_size=1,
)

experiments = pd.read_csv(EXPERIMENTS_PATH)
experiments["task"] = experiments["transformation"].apply(canonical_task)

TASKS = ["pred", "succ", "shift", "fix"]

# Per-task condition tracking, plus an "all" pool for the combined view.
conditions = {
    task: {"normal": [], **{c: [] for c in CONDITIONS}}
    for task in TASKS + ["all"]
}

n_skipped = 0

for _, exp in experiments.iterrows():

    task = exp["task"]

    if task is None:
        n_skipped += 1
        continue

    batch = find_example(
        val_loader,
        exp["A"],
        exp["B"],
        exp["C"],
    )

    target_ids = token_ids_from_batch(batch)

    # ------------------
    # Normal
    # ------------------

    y = run_model(model, batch)
    normal_correct = prediction_matches_target(y, target_ids)

    conditions[task]["normal"].append(normal_correct)
    conditions["all"]["normal"].append(normal_correct)

    # Only analyse ablations on examples the model originally solves.
    if not normal_correct:
        continue

    # ------------------
    # Every ablation condition, from the single source of truth above
    # ------------------
    for condition, layer_indices in CONDITIONS.items():
        result = evaluate_condition(model, batch, target_ids, layer_indices)

        conditions[task][condition].append(result)
        conditions["all"][condition].append(result)


def print_results(task_name, task_conditions):
    n_correct = sum(task_conditions["normal"])

    print(f"\n{task_name}")
    print("-" * 50)
    print(f"Originally correct: {n_correct}")

    if n_correct == 0:
        print("  (no correctly-solved examples for this task -- skipping)")
        return

    print(f"{'Condition':20s} {'Argmax change':>15s}")

    for condition in CONDITIONS:
        argmax_change = 1.0 - (
            sum(task_conditions[condition]) / n_correct
        )

        print(
            f"  {LAYER_LABELS[condition]:20s} "
            f"{argmax_change:.3f}"
        )

print("\nRESULTS BY TASK")
print("=" * 50)

if n_skipped:
    print(f"Skipped {n_skipped} rows with unrecognised transformation label.\n")

for task in TASKS:
    print_results(task, conditions[task])

print_results("ALL TASKS (pooled)", conditions["all"])