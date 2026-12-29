# R102: a finite causal field with one shared boundary

Order of work, fixed before scoring:

1. Replace the exponential dot product with a learned separable positive
   kernel. This is an architectural hypothesis, not an approximation
   guarantee for a trained Transformer. Use four channels, one per joint
   state, and one 32-vector value.
2. Evolve the full 4-vector b by a row-stochastic learned 4x4 transition
   conditioned on normalized h. Each incoming b modulates both positive
   source and query features via `softmax(logits)*(1+b)`. Their sums need
   not equal one; the read normalizes them. No sampling or independence
   projection. This sums internal paths given shared h, not token futures.
3. Each source adds `k outer [v,1]` to F. Query returns the first 32
   entries of `q F` divided by the last. Distributivity recovers the
   explicit causal pair sum exactly over reals. One prefix scan per
   round. No sorting, top-k or pairwise score matrix in production.
4. Keep one shared previous-chunk field. Within a 16-token chunk each
   round adds its inclusive causal prefix to the same immutable boundary.
   Commit only the final round's sources; no repeated writes from earlier
   rounds. Also retain its last six values for a learned local filter
   (dense lag one, diagonal lags two through six). This near/far design
   deliberately allows both terms to see recent positions. Total carried
   payload after a chunk: 4*33+6*32=324 FP32 words, independent of length.
   This is sufficient for this reader, not a reversible token archive.
5. Apply a learned pairwise rotation to the shared skip in each of four
   rounds via cosine and sine. Only this skip is isometric. Nonlinear
   writes and stochastic updates need not be reversible.
6. No truncation order is needed for this field. Test against explicit
   pair sums and gradients. For approximate fields with relative kernel
   error e<1 the fixed-value read error is at most 2 max|v| e/(1-e);
   this does not bound downstream BPB without stability constants.
7. Match R96-LT: separate stem, four shared rounds, widths 32 and
   331/328 SwiGLU, identical initialization on common tensors, optimizer,
   labels, validation and two vocabulary heads. The 56-column source
   projection costs 1792 MAC, lag one 1024, read 1024, vs 4096 for
   Transformer QKV+output. Field insertion and contraction add about
   264, lag filters 160, bT 16, skip 64 and initial belief 128 once.
   Compare to 4096 additional dense pair MAC/round at 64 positions.
   Separate prefix additions, softmax, normalization and dispatch.
8. Run the same 48k updates from scratch. Compare paired sequence loss,
   ablate the historical field, feedback and rotation, and test longer
   prefix scaling separately from trained-length quality. R96-LT
   reuses its pinned full checkpoint. No validation-based selection.

## Integrated SRN versus design alternatives

The primary controls are R98 and R93 SRNs. R96-LT is an external
reference. The [field](SRN-r102-field.md), [joint channel](SRN-r102-joint.md)
and [budget](SRN-r102-budget.md) notes are design alternatives. In the
integrated model, use softmax for both four-channel features, the
independent belief recurrence and **one** cross-chunk boundary instead
of five per-layer fields. The first four reads update b before reading;
the fifth uses the fourth posterior. The finite field is a form of
normalized linear attention with joint gates plus a causal local filter.
It does not retain recoverable h,b for arbitrary past tokens.

Using MAC-equivalents for the local and rotation products: 225,344
common FFN and output work + 5×(1,792+1,024+1,024+264+160)
+ 4×(16+64) + 128 = 247,112 per token, versus 266,304 for the
implemented dense LT. This estimate omits scalar scans, feature scaling,
normalizations and backward overhead. The boundary has 1,296 bytes
per sequence; training tape and within-chunk workspace are additional.
This count is not a measured speedup. `srn_r102_audit.py` compares
held-out bits, strict four-variant graphs, field reset, address feedback,
local filter and rotation, plus a stream stress test without vocabulary
projection. The latter tests state size, not long-context accuracy.

## Results

48,000 updates, 98,304,000 training targets, initial BPB 3.95714618.
834.668 training seconds (~117.8k targets/s; final interval 122.4k/s),
531.4 MiB sampled RSS. Checkpoint SHA-256
`cdca53957b3992a781f43d2531d2e5a4c1cc7e3bf7af430bc5ad2d764a5b8227`.
Fresh guarded replay on reused validation 6542 (262,007 bytes):

|Model|BPB|R102 minus model, paired 95% interval|R87 choice /2048|
|---|---:|---|---:|
|R102|2.138129|–|508|
|R98|2.136146|+.001984 [−.003707,.007057]|493|
|R93|2.107484|+.030645 [.025002,.036398]|488|
|R96 LT|2.101276|+.036854 [.031133,.042472]|494|

All four had 0/512 strict groups and 0 unrestricted hits. No reasoning
gain established. Interventions on frozen R102 (delta BPB over intact):

|Ablation|Delta|95% interval|
|---|---:|---|
|Disable belief modulation|+.000305|[.000163,.000447]|
|Reset field only, preserve local tail|+.001861|[.001284,.002523]|
|Remove six-lag branch|+.542677|[.523164,.562746]|
|Identity skip rotation|+.153408|[.148487,.158538]|

45 adjacent bootstrap blocks; single training seed. These are reliance
tests, not independent contributions, retrained ablations or evidence
that nonfactorizable correlation matters. Removing local memory also
disrupts later field writes. The field has not earned replacement of R93.
The streaming stress run at lengths 64/256/1024/4096 used
34.05/24.93/23.66/25.10 µs per token, fixed 1,296-byte boundary.
No timing comparison to LT at those lengths. Training times for older
models are historical, not contemporaneous controlled device measurements.
Audit peak RSS 448.3 MiB. Both integrity runs passed.
