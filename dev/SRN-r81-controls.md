# R81 — does shared history benefit from repeated feedback?

[R80 E](SRN-r80.md) changes the second block’s local reads. Keep its
12/48 windows, older kernel memory, router and emissions fixed across arms.
Following [LastKV](https://zefan-cai.github.io/files/LastKV.pdf), expose
deep history to earlier blocks only after a chunk completes.

Train paired runs from scratch:

| Arm | History available to both blocks |
|---|---|
| E | Original layer-specific history; same chunk schedule |
| Shallow | One shared cache written from input embeddings |
| Deep, single pass | Shared deep states produced by a separate E pass with feedback disabled and weights tied |
| Deep, recurrent | Shared deep states produced by the reader itself |

Shallow controls for sharing. Deep single pass supplies contextual features
without repeated feedback. The primary contrast is recurrent minus single-pass
validation BPB over several paired seeds. Report the extra producer compute
and storage separately. Match token order, initialization, optimizer, target
count, visible history and cache width; disable blending initially.

## Proposed checks

- With identical weights, verify unchanged prefix logits under suffix edits,
  reset isolation, and streaming replay. The deep arms should agree through
  chunk two: only chunk three can read a write influenced by feedback.
- Detach the feedback edge: logits must match, and gradients through that
  edge must vanish. Retraining detached tests credit assignment; forward
  recurrence remains active.
- Report loss by chunk index and distance from boundaries. Vary chunk size
  at fixed context and test previous-chunk blending separately. A gain confined
  to the seam gives weak evidence for repeated refinement.
- Record persistent cache bytes, peak memory and throughput independently.
  Extend guarded integrity coverage before scoring; reserve CORE for evaluation.
