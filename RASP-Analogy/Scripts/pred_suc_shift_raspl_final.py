"""
RASP-L (np_rasp) port of Shift/predecessor/successor.rasp.
a direct translation of the tech-srl version, so the selectors can be overlaid
on the trained model.

Conversions used throughout every RASP-L script in this
project:
    DSL select(A, B, op)        -> rsp.select(k=A, q=B, pred=op, causal=False)
    DSL aggregate(sel, values)  -> rsp.aggr(sel, v=values, reduction="mean")
    DSL "and" / "or"            -> &  /  |          (elementwise on selectors)
    DSL `x if cond else y`      -> np.where(cond, x, y)
    DSL `length`                -> n

Three additional substitutions specific to this file, which
change nothing about the result.
    - separators found with min/max reductions instead of AND-with-'<'
      selectors (x_aggr = min index of "|", z_aggr = max index)
    - yiy (alphabet rank) via min over same-letter occurrences (the
      alphabet copy is always the first occurrence), instead of
      restricting the match to the alphabet region explicitly
"""

import numpy as np
import matplotlib.pyplot as plt
import np_rasp as rsp
 
s = "abcdefghijklmnopqrstuvwxyz|abc>abd|hijk"
 
def tn(txt):
    return [ord(t) for t in txt]
 
n   = len(s)
idx = rsp.indices(s)
 
# Layer 1: Find operator
gtslct = rsp.select(k=tn(s), q=tn('>') * n, pred=rsp.equals, causal=False)
y_aggr = rsp.aggr(gtslct, v=idx, reduction='mean')          # single '>'
 
# Layer 2: Find separators 
ppslct = rsp.select(k=tn(s), q=tn('|') * n, pred=rsp.equals, causal=False)
x_aggr = rsp.aggr(ppslct, v=idx, reduction='min')           # first  '|'  (= p1slct)
z_aggr = rsp.aggr(ppslct, v=idx, reduction='max')           # second '|'  (= p2slct)
 
# Layer 3: Matching selector + alphabet position mapping

# min over same-letter occurrences picks the alphabet copy.
matchslct = rsp.select(k=tn(s), q=tn(s), pred=rsp.equals, causal=False)
yiy       = rsp.aggr(matchslct, v=idx, reduction='min')
 
# Layer 4: Per-position offset from the example
# ex_in_slct is computed once here and reused in Layer 5 for
# aligned_match
corresp_in_pos  = idx - y_aggr + x_aggr                                          # MLP
ex_in_slct      = rsp.select(k=idx, q=corresp_in_pos, pred=rsp.equals, causal=False)
in_alpha_at_out = rsp.aggr(ex_in_slct, v=yiy, reduction='mean')
per_pos_offset  = yiy - in_alpha_at_out                                          # MLP
 
# === Layer 5: Matching head -> detect the transformation type ===
# Intersect matching with the in->out alignment: each example_out position looks
# only at its aligned example_in position and fires only if the letters match.
aligned_match = matchslct & ex_in_slct
is_matched    = rsp.aggr(aligned_match, v=np.ones(n), default=0, reduction='mean')  # 1=unchanged, 0=changed
 
matched_first = rsp.aggr(rsp.select(k=idx, q=y_aggr + 1, pred=rsp.equals, causal=False),
                         v=is_matched, reduction='mean')
matched_last  = rsp.aggr(rsp.select(k=idx, q=z_aggr - 1, pred=rsp.equals, causal=False),
                         v=is_matched, reduction='mean')
 
#   both changed        -> uniform shift
#   last  still matches -> first changed (predecessor) -> left  align
#   first still matches -> last  changed (successor)   -> right align
is_uniform = (matched_first == 0) & (matched_last == 0)                          # MLP
 
off_first  = rsp.aggr(rsp.select(k=idx, q=y_aggr + 1, pred=rsp.equals, causal=False),
                      v=per_pos_offset, reduction='mean')
 
# Layer 6: Three candidate query offsets 
q_off_uniform = off_first
 
corresp_left = idx - z_aggr + y_aggr                                             # MLP
valid_left   = (corresp_left > y_aggr) & (corresp_left < z_aggr)                 # MLP
raw_left     = rsp.aggr(rsp.select(k=idx, q=corresp_left, pred=rsp.equals, causal=False),
                        v=per_pos_offset, default=0, reduction='mean')
q_off_left   = np.where(valid_left, raw_left, 0)                                 # MLP
 
corresp_right = idx + z_aggr - n                                                 # MLP (length = n)
valid_right   = (corresp_right > y_aggr) & (corresp_right < z_aggr)              # MLP
raw_right     = rsp.aggr(rsp.select(k=idx, q=corresp_right, pred=rsp.equals, causal=False),
                         v=per_pos_offset, default=0, reduction='mean')
q_off_right   = np.where(valid_right, raw_right, 0)                              # MLP
 
# Layer 7: Pick the offset for this transformation type 
query_offset = np.where(is_uniform, q_off_uniform,
                        np.where(matched_last == 1, q_off_left, q_off_right))    # MLP
 
# Layer 8: Apply to the query
target_alpha = yiy + query_offset                                               # MLP
target_ind   = np.where(idx > z_aggr, target_alpha, -1)                         # MLP
 
final_slct = rsp.select(k=idx, q=target_ind, pred=rsp.equals, causal=False)
out        = rsp.aggr(final_slct, v=tn(s), default=ord('-'), reduction='mean')

# ---- view ----
out_view = ''.join(chr(int(round(c))) for c in out)
print("Full output :", out_view)
print("Query answer:", out_view[int(round(float(np.atleast_1d(z_aggr)[0]))) + 1:])

# ======================================================================
# Selector overlays
# ======================================================================
def to_matrix(slct):
    if hasattr(slct, "matrix"): return np.asarray(slct.matrix, dtype=float)
    if hasattr(slct, "array"):  return np.asarray(slct.array,  dtype=float)
    return np.asarray(slct, dtype=float)
 
def panels(items, suptitle, fname, transpose=False):
    fig, axes = plt.subplots(1, len(items), figsize=(4.6 * len(items), 4.6))
    if len(items) == 1: axes = [axes]
    for ax, (slct, title) in zip(axes, items):
        M = to_matrix(slct);  M = M.T if transpose else M
        im = ax.imshow(M, cmap="viridis", vmin=0, vmax=1, aspect="equal")
        ax.set_xticks(range(n)); ax.set_xticklabels(list(s), fontsize=5)
        ax.set_yticks(range(n)); ax.set_yticklabels(list(s), fontsize=5)
        ax.set_xlabel("Source (key)"); ax.set_ylabel("Destination (query)")
        ax.set_title(title, fontsize=9)
    fig.suptitle(suptitle, fontsize=11); fig.colorbar(im, ax=axes, fraction=0.025)
    fig.savefig(fname, dpi=150, bbox_inches="tight"); print("saved", fname)
 
panels([(gtslct, "operator (gtslct)"), (ppslct, "separators (ppslct)"),
        (matchslct, "MATCHING head (matchslct)")],
       "Role + matching", "raspl_match_role.png")
panels([(ex_in_slct, "in->out align"), (aligned_match, "aligned match (detect)"),
        (final_slct, "output (final_slct)")],
       "Alignment + output", "raspl_match_align.png")
plt.show()