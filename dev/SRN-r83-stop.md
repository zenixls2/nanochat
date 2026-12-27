# R83 — causal chunk stopping

For a 16-token chunk starting at input `s`, choose one depth `D` for
all its next-token predictions. After the mandatory stem, let a learned
gate read only the first row's causal residual at each depth. Stop at
the first threshold crossing or at `L_max`. Freeze each decision before
advancing. The first row sees only inputs through `s`, so every row can
use that decision even in streaming decode. Keep both attention masks.
Chunk means, last-row confidence and target losses would leak future
information into early predictions, even with detached gate inputs.

**Cost.** For `C` chunks, executed layer applications total `sum_c D_c`
versus `C L_max`. Charge for gate evaluations, dispatch, synchronization
and batch padding. Masking already computed layers saves no work. Report
the depth histogram and measured throughput; depth alone ignores the
growing attention history.

**LastKV caveat.** Publish the actual unblended `P_D` only after the
chunk completes. For an adjacent read at depth `l > D`, no `P_l` exists;
one explicit fallback is to use `P_D` for both blend terms. Train and
decode with the same rule. This changes later chunks' inputs, so selecting
exits from a fixed full-depth trace cannot establish end-to-end quality.
Evaluate by rolling the chosen caches forward in order.
