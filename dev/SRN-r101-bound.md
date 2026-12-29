# R101: can exact LastState fit the R98 operation budget?

**Yes with extra storage. With only 144 persistent bytes/token, the
unchanged R98 dense schedule exceeds budget on every nonempty replay.**
This is a conditional bound and a design analysis, with no new runs.

## Contract and accounting

Freeze weights, shifted inputs, positions, FP32 arithmetic and 16-token
boundaries. Require the same vocabulary probabilities and BPB reduction
order, a sufficient condition stronger than matching an aggregate score.
Retain all 32 incoming last-read h words and all four b words. The learned
historical feature `c = softmax(norm(merge(K_rot)) @ decoder)` differs
from b; keep it for all five reads. [R100-D](SRN-r100d.md) reports
2.136145707 BPB with decoder replay versus 2.136923330 with explicit b.

Count dense scalar multiply-accumulates (MACs) per sequence, separately
from normalization, gain, rotation, nonlinearities, copies and storage.
Reference: `nanochat/srn_compat.py:forward`, including its once-per-prefix
decoder. A cache hit must survive the chunk boundary; device scratch,
retained lazy tensors and offloaded copies count if live across it.
This concerns inference. Training graph retention is a different budget.

For N chunks there are R = 16 N(N−1)/2 historical row uses across
prefixes and U = 16(N−1) distinct rows ever reused (N ≥ 1). R98 already
computes K,V for current attention. It pays 128R decoder MACs.

## Bounds under the same dense projections

With raw h,b alone, each missing historical output coordinate requires
one length-32 dot in the direct projection graph. Both K and V are
consumed; replay once before the five reads costs at least 64×32 R
extra MACs, plus normalization, gain and key rotation. The literal
`srn_laststate.py:replay` requests all 96 QKV columns, hence 3072R
if the backend computes Q too. Dropping Q requires preserving the
original dot reduction. At N=4, R=96 and U=48: +196,608 MACs for KV,
or +294,912 for QKV. Even a free decoder saves only 12,288 here.

More generally let M count missing projected scalar uses over all
prefixes (cache rotated keys in complete rotation pairs), and D count
decoder row evaluations avoided by reusing exact c. Then

    extra dense MACs ≥ 32 M − 128 D,     D ≤ R − U.

This assumes unchanged remaining operations, no stored partial products,
and one decoder calculation per distinct required source at minimum.
At N=4 even perfect decoder reuse funds only 192 missing coordinates
across 96 uses, averaging two per use, before charging for c storage
and replay overhead. Without decoder reuse zero misses are affordable.
The first historical use offers no decoder savings at all.

These are graph bounds, not information-theoretic necessity for 100
words. K,V are deterministic given h and position. Any injective encoding
of S possible states needs at least ceil(log2 |S|) bits; no full-support
claim follows for a frozen model. The 36-word figure is for literal FP32
retention. Neither projecting backwards from rounded V nor reconstructing
one b coordinate by subtraction guarantees the original words.

## Practical choices

| Persistent FP32 payload per historical token | Bytes | Dense MAC delta |
|---|---:|---:|
| R98 K,V alone (loses h,b) | 256 | 0 |
| h,b plus original K,V | 400 | 0 |
| h,b plus K,V and memoized c | 416 | −128(R−U) |
| h,b plus K or V | 272 | +1024R |
| h,b only, KV-only projection | 144 | +2048R |

For the strict arithmetic guarantee, keep the original K,V references
and save h,b separately at `i==4` before the residual update. No
packing arithmetic or reader change is needed. Identical current inputs
give identical writes, hence identical prefixes by induction. Charge
extra live storage and any copies. For c memoization compute on first
future use, never eagerly for unused rows; verify shape-dependent
rounding before claiming equivalence. At N=4 this saves 6,144 MACs.
If only the final archive must be compact, release redundant K,V after
their last use. This leaves 144 bytes/token at rest while preserving the
larger working set; resuming from the archive incurs replay.

Keeping full pairs for the last w chunks and replaying older rows costs
2048 × 16 L(L+1)/2 extra MACs, L=max(N−1−w,0). At a boundary after
j chunks the payload is 16[144j + 256 min(j,w)] bytes. Every old row
is read every chunk, so recency gives no hit advantage over any equal
number of resident pairs. Host storage trades device capacity for traffic.

## Where a compact design could find compute

Changing other operations invalidates the fixed-schedule bound. For
example, skipping all strictly future within-chunk pairs in score,
compatibility and value products saves at most
`5 × 120 × (32+16+32) = 48,000` dense MACs/chunk. At four chunks
that leaves 4,608 KV replay MACs uncovered, plus scalar replay work.
Preserve masked zeros and reduction order; triangular tiling alone
does not guarantee bit equality or even actual instruction savings.

A larger opportunity is frozen stem lookup. Before the first read,
`h=E[token]`; normalized, gain-scaled stem QKV before RoPE depends
only on token identity. A 1024×96 FP32 table costs 384 KiB globally
and 3,145,728 projection MACs to build. It saves 3,072 MACs/token
after construction, exactly the KV-only replay bill at N=4, leaving
no MAC margin for table construction. With triangular savings too,
seventeen full 64-token sequences cover construction in dense MACs
(17 × 192,000 > 3,145,728). Keep position rotation online. Charge table
construction, scalar work and traffic separately; invalidate on weight
changes and preserve the original projection kernel arithmetic. This
is a candidate for amortized inference, not a cold-start guarantee.
Fixed per-token savings cannot fund quadratic replay indefinitely.

Thus the clean exact option is the 400-byte sidecar if arithmetic alone
is capped. A simultaneous compact live-cache target needs a revised
schedule and explicit budget horizon. No timing, new integrity check
or empirical parity claim is made here.
