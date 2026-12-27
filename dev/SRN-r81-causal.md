# R81 — LastKV on R80-E

Count `L` layers **including** the separately weighted stem: `L=1+R`.
For each application `l`, let `P_l=(K_l,V_l)` be the projections of its
normalized **input** (`memory` at the stem and `memory2` in the loop,
columns 8:16 and 16:48). Save the actual
`P_L` used by the final application, before any history blend. Projecting
the final residual would add a different, untrained depth.

For zero-based chunk `c=floor(t/16)`, assemble each layer's sources:

| Source chunk | Pair at layer `l` |
|---|---|
| `< c-1` | shared `P_L` |
| `c-1` | blend of retained `P_l` and `P_L` |
| `c` | fresh `P_l`, positions `j <= t` only |

Blend each pair once before scoring. Keep absolute lag `t-j`: for each
R80-E window `w=12,48`, local softmax covers `[0,w)` and the normalized
sigmoid kernel covers `[w,∞)`. Both need causal masking. The short kernel
can include current-chunk tokens. Keep the long read in the common block
and apply the final short-minus-long correction to branch 0.

Earlier chunks finish all depths first. Within a chunk, induction on depth
shows row `t` depends only on shifted inputs through `t`: every current
source comes from the preceding depth at `j <= t`. Reading current-chunk
final pairs at earlier depths would introduce a cycle.

## Incremental decode and storage

Freeze history and blend throughout a partial chunk. Append each real
token's pairs at every depth; never promote a partial chunk, count padding,
or restart lag at a call boundary. After token 16, atomically demote the
previous chunk to final pairs and retain the completed chunk at all depths.
Split calls crossing boundaries. Prefill and token decode should agree at
every prefix, including lengths 15/16/17, 31/32/33 and 47/48/49. Reset at
independent sequence boundaries.

For `c` completed chunks and `r` live tokens (before promotion, `0<=r<=16`),
raw reasoning cache per sequence is `16 max(c-1,0) + L(16 min(c,1)+r)`
pairs. Each pair has 8 keys and 32 values in scalar units. At T=64 peak
is `32+32L` pairs versus `64L` full-depth, ratio `(L+1)/(2L)`. After
promotion it is `48+16L`. For L=4 that's 25 KiB peak and 17.5 KiB retained
versus 40 KiB full in FP32. Assumes final pairs alias their depth slots;
includes the stem but excludes scratch, allocator overhead and training activations. Tying
weights alone leaves distinct per-depth pairs. The implementation replays
the unfinished chunk and stores one additional 32-scalar lag embedding.
