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
