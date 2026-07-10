import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# ============================================================
# CONFIG: edit these
# ============================================================

RASP_PATH = "smslct.npy"       # e.g. "smslct.npy", "gtslct.npy", "ppslct.npy"
ATTN_PATH = "layer_0.npy"      # e.g. "layer_0.npy", "layer_1.npy", "layer_2.npy"
HEAD = 4                       # attention head index

TITLE = "smslct vs layer_0 head_4"
OUT_PATH = "comparison.png"

tokens = list("abcdefghijklmnopqrstuvwxyz") + [
    "SOS",
    "d", "e", "f",
    "IO",
    "c", "e", "f",
    "SOS",
    "h", "i", "j",
]

# ============================================================
# LOAD
# ============================================================

rasp = np.load(RASP_PATH)
attn_all = np.load(ATTN_PATH)

# Supports either [heads, q, k] or [batch, heads, q, k]
if attn_all.ndim == 4:
    attn = attn_all[0, HEAD]
elif attn_all.ndim == 3:
    attn = attn_all[HEAD]
else:
    raise ValueError(f"Unexpected attention shape: {attn_all.shape}")

n = min(rasp.shape[0], rasp.shape[1], attn.shape[0], attn.shape[1], len(tokens))

rasp = rasp[:n, :n]
attn = attn[:n, :n]
tokens = tokens[:n]

# ============================================================
# QUICK SCORES
# ============================================================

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

score = mass_on_target(attn, rasp)
chance = chance_level(rasp)
lift = score - chance

print(f"RASP:        {RASP_PATH}")
print(f"Attention:   {ATTN_PATH}")
print(f"Head:        {HEAD}")
print(f"Shape:       {n} x {n}")
print(f"Score:       {score:.4f}")
print(f"Chance:      {chance:.4f}")
print(f"Lift:        {lift:+.4f}")

# ============================================================
# PLOT
# ============================================================

fig, ax = plt.subplots(1, 3, figsize=(20, 6))

im0 = ax[0].imshow(rasp, vmin=0, vmax=1)
ax[0].set_title("RASP selector")

im1 = ax[1].imshow(attn, vmin=0, vmax=max(attn.max(), 1e-9))
ax[1].set_title(f"Transformer\n{Path(ATTN_PATH).stem}, head {HEAD}")

overlap = attn * rasp
im2 = ax[2].imshow(overlap, vmin=0, vmax=max(overlap.max(), 1e-9))
ax[2].set_title(f"Overlap\nscore={score:.3f}, lift={lift:+.3f}")

for a in ax:
    a.set_xticks(range(n))
    a.set_yticks(range(n))
    a.set_xticklabels(tokens, rotation=90, fontsize=8)
    a.set_yticklabels(tokens, fontsize=8)
    a.set_xlabel("Key")
    a.set_ylabel("Query")

fig.colorbar(im0, ax=ax[0], fraction=0.046)
fig.colorbar(im1, ax=ax[1], fraction=0.046)
fig.colorbar(im2, ax=ax[2], fraction=0.046)

plt.suptitle(TITLE)
plt.tight_layout()
plt.savefig(OUT_PATH, dpi=200)
plt.show()