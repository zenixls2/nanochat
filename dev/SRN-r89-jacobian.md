# R89 — Where does edit sensitivity change?

[R88](SRN-r88.md) reports one-hop NLL edit RMS .0780 → .0130 and
irrelevant RMS .1439 → .0254. `srn_fusion.forward` returns **normalized**
recurrent exits for this diagnostic. These finite differences establish
neither contraction of the raw recurrence nor loss of endpoint evidence.
The original controls also change fewer destinations. No new measurements here.

## Local derivatives at fixed weights

Use column vectors, stacking tokens for a chunk. For one width-$n$ token,
$r^2=h^\top h/n+10^{-5}$ and $N(h)=h/r$. Then

$$
B_h=DN(h)=I/r-hh^\top/(nr^3).
$$

At nonzero $h$, tangential gain is $1/r$ and radial gain is
$10^{-5}/r^3$. At zero all gains are $1/\sqrt{10^{-5}}$.
Increasing scale alone can shrink normalized differences. In particular,
with attention and MLP zero and an undamped step, $h'=h+N(h)$ preserves
direction exactly; the raw tangential gain $1+1/r$ compensates for the
larger denominator in the next normalization up to epsilon effects.

In `srn_exits.layers` and `srn_lastkv_fast.update`, write
$a=h+N(h)+A(N(h),c)$, $F=a+G(N(a))$, $h'=h+S(F-h)$.
Here $A$ includes current Q/K/V and the long read, $c$ denotes earlier
cache inputs, $G$ is the projected SwiGLU, and $S=I$ except when `step`
is present and iteration index ≥3, when it is the diagonal sigmoid gate.
With block-diagonal normalization derivatives and fixed cache,

$$
J=I-S+S(I+DG\,B_a)[I+(I+D_1A)B_h].
$$

A prompt edit also contributes $S(I+DG\,B_a)D_2A\,\delta c$ to
$\delta h'$. Propagate from the embedding and lag stem through iteration
zero, every affected token and D4 cache commit. A query-only Jacobian
misses incoming evidence. The normalized exit derivative is $B_{h'}J$
at fixed cache; the short exit normalizes $h'+A_{\rm short}-A$ separately.
Neither exit feeds the fused answer back into the recurrence.

## Measure evidence and identify the mechanism

* Construct paired on-path and disconnected two-destination swaps from
  each base graph. Match token counts, destination frequencies, edit
  positions relative to query and chunk boundaries, and hop stratum;
  counterbalance names and order. Verify the disconnected swap preserves
  the answer. Keep graph families together and reserve fresh wording.
* At each query exit record paired raw and normalized RMS, $r$, angle,
  and radial/tangential components of the raw change relative to the
  base state. Compare local directional gains for $J$ and $B_{h'}J$
  against equal-norm random directions on the same support. Separately
  propagate the actual edit including cache changes. Check finite changes
  against integrated directional derivatives along the straight embedding
  interpolation with fixed query gate and positions; intermediate points
  are diagnostic only. Report both contributions and their cancellation.
* Orient $s=\log p(a)-\log p(b)$ toward original versus edited answers,
  mixing branch probabilities first. Report $s(x)-s(x_{\rm edit})$,
  absolute disconnected drift in that same contrast, both endpoint wins
  and unrestricted accuracy. For depth attribution integrate each exit's
  chain-rule contribution to $s$, including routing: for branch weights
  $w_i$, $t_i=w_i v_i$, $H=\sum_i t_i$, the fusion differential is
  $\sum_i[1+2g(H-t_i)]\odot(w_i\,dv_i+v_i\,dw_i)$, $g=.125$.
  Include branch mass changes separately. A shrinking RMS can coexist
  with increasing signed evidence.
* To isolate the explicit normalized residual, compare R88 with its
  $+N(h)$ term removed while retaining both pre-normalizations, and with
  a scalar carry $(1+\alpha_i)h$ replacing $h+N(h)$, matching RMS per
  iteration on training data. Compare frozen interventions and separately
  retrained arms with paired seeds, initialization, data order, updates,
  D4 commits and objective held fixed. Report language BPB alongside
  graph outcomes, seed variation and paired graph-bootstrap intervals
  by hop and swap depth. Frozen dependence alone cannot establish a
  training advantage or multi-hop composition.
