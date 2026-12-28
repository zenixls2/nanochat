# R92: selective four-channel writes

Use the R91 time and depth ordering. For each token initialize
m=(log RMSε(stem),0,0,0). At read i define s=(m−c_i)/4,
u=RMSNorm(h), e=RMSNorm(attended long value after output projection).

    [q,k] = u W_qk + s B
    [v,b] = [u,e,s] W / sqrt(68)
    m' = m + sigmoid(b) * v
    h' = R h + λ (block(h,attention) − h)

The query representation u contributes before the attention projection.
Values are unchanged; s' maps to a shared 32-vector before fusion.
R is R91's shared 16-plane Cayley skip. The innovation and gate share
one packed MLX matmul. A small seeded innovation breaks channel symmetry;
the initial lift is zero. The residual memory Jacobian at fixed u,e is
I + (diag(sigmoid b) W_vm + diag(v sigmoid'(b)) W_bm)/(4 sqrt(68))
in column notation. Attention feedback adds another term. No automatic
invertibility or evidence selection follows. Retain all depth/site
mass and the same causal persistent bank.

Screen fresh matched training arms with rotation disabled, write disabled,
and gate fixed at 1/2. These are short screens only. Full-length primary
run is preselected and keeps all three. Compare frozen gate, disabled
evidence rows in the packed write, disabled write, and identity rotation.
Measure the finite-difference map through all four rounds including the
first-round key/value's later reuse. Vary the current chunk's last token
state conditional on earlier states. Report paired graph sensitivity on
the frozen model and transfer after independent NLL and paired fits.

## Results

122,775 parameters, common initial BPB 3.957146. At step 1024 full /
fixed gate / no write / no rotation trained from scratch: 2.567073 /
2.568398 / 2.573243 / 2.563834. Disabling rotation after fitting gave
2.592054 instead. Only the preselected full arm ran 48,000 steps.
98,304,000 targets, 1818.97 s training, warm 54,011 targets/s, sampled
peak RSS 1373.7 MiB. The mid-run slowdown is unexplained. Replayed
`exits.npz` SHA256 `8a3b647a473858a27db8eea7ce2810305a95d5e562827091b65d4dece3beaeae`.
Full / fixed half gate / no evidence rows in write / no write / no turn
scored 2.110918 / 2.305695 / 2.128374 / 2.197254 / 2.181906 BPB.
The evidence intervention leaves the attention residual active.

Frozen graph queries: stable rank sum(s²)/max(s²) of centered memory
fell from 1.60 to 1.14; four nonzero singular values at D4, but 87.8%
of variance in the first direction. Four-hop memory RMS swap effect
.000473→.002202 and irrelevant .000274→.001436; ratio 1.73→1.53.
One-hop irrelevant effects exceed swaps. The cumulative conditional
36D Jacobian median min/mid/max goes .035/1.226/20.08 to
.0295/1.197/27.99 (8 random sequences × 4 chunks; final median
relative change .00156 under doubled difference step). Inputs are
independent initial h,m perturbations; vector coordinates in initial
RMS units. This is not the full language-model derivative.

Frozen / NLL / paired: 513/820/825 hits of 2048, strict 0/14/13 of
512, transfer strict 0/1/4, original full vocabulary strict 0/2/2,
transfer full vocabulary strict all zero. The first graph job timed
out; these are from the complete guarded rerun with extended timeout.
Checks passed for split, gradients, causal replay, graph separation,
permutation, paired objective and reload. Single seed, reused validation
and synthetic graph protocol; no robust binding or speed claim.
