# R89 — persistence, stopping and matched edits

Design proposal. Distinguish memory across chunks from refinement within
a chunk. Across K boundaries a scalar retention ρ leaves ρᴷ of an old
write; retaining half requires ρ ≥ 2^(−1/K). Count actual updates: D
writes per chunk raise the exponent to KD. Prefer one causal commit
after the chunk, with intermediate states private to refinement.

## What survives

For column memory `m' = ρ Q m + u`, orthogonal Q and identical external
writes and gates on both trajectories, `||Δm_K|| = ρᴷ ||Δm_0||`.
Rotation can still hide evidence from a fixed readout. With learned
feedback, include derivatives of ρ, Q and u in the full transition
Jacobian J. If every singular value lies in `[1−ε,1+ε]`, `0 ≤ ε < 1`,
an infinitesimal perturbation after K transitions has gain between
`(1−ε)ᴷ` and `(1+ε)ᴷ` by repeated norm bounds. Thus a fixed distortion
budget calls for ε of order 1/K. This local bound assumes fixed stop
decisions. It gives no finite-edit guarantee across threshold changes.
Track paired state distances and signed answer odds by lag; stable RMS
alone can coexist with complete replacement of the old evidence.

## Adaptive depth

After each mandatory or optional round, let a learned first-row gate
estimate the expected reduction in future loss from continuing. Continue
if that estimate exceeds the priced incremental compute, up to Dmax.
Use rollout losses only for training supervision; freeze the price on
development data. A shared chunk decision can use only the prefix through
its first input. Fuse only executed depths with renormalized prior mass,
publish the actual final LastKV and specify the [fallback](SRN-r83-stop.md)
for missing depths. Compare fixed depth and a presampled depth schedule
matched in expectation by context length. Report BPB, depth histogram,
executed work and elapsed time including dispatch.

## Matched counterfactuals

Replace [R88's unequal edits](SRN-r88.md) with two destination swaps.
From one base graph, swap a traversed edge with a distractor to change
answer A to B; separately swap two off-path destinations preserving A.
Match token lengths, changed-token counts, position and lag bins, hop
count and destination frequencies. Reject ambiguous paths. Randomize
names and order; keep each group in one split. Only the external scorer
uses graph truth, grouping or candidate identities.

For `s = log p(B) − log p(A)` at the query, report both shifts from
base and their paired difference `s(relevant) − s(irrelevant)`, plus
unrestricted accuracy on all three and joint A/B/A success. Bootstrap
by base graph. Repeat with the base depth schedule replayed across edits
to isolate routing, then reset only persistent memory at a matched
boundary while preserving LastKV. A lost advantage indicates dependence
on that channel under intervention; other caches may retain evidence.
