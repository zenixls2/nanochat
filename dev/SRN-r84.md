# R84: persistent readout paths

For one shifted token let `u_j = RMS(h_j)`, where `h` is the shared
LastKV loop. At depth 1 the two emission heads have probabilities
`p_1 = [sigmoid(u_1 route), 1-sigmoid(u_1 route)]`. At later depths
`T_j[i,0] = sigmoid(u_j (route + path[:,i]))`, `T_j[i,1]=1-T_j[i,0]`.
`p_j=p_{j-1} T_j`. The answer distribution is the sum of the current
two normalized vocabulary heads with weights `p_j`. For any depth this
is the sum of all `2^j` path probabilities times their endpoint emissions.
The transition contrast is exactly `T_j[0,0]-T_j[1,0]`: its product
transports an initial mass difference, so a near-zero contrast would
erase history even with exact arithmetic.

Zero path weights recover R83 for *every* input and depth. Symmetry can
break because each column receives credit proportional to the previous
endpoint mass. Reset this state per token. The vector and KV trajectory
is shared and independent of path; no pruning is needed for this finite
closure. This is not an exact merger of distinct KV histories across
unobserved tokens. See [alternatives](SRN-r84-paths.md).

Keep R83's four losses, cache draws, optimizer, split and initialization.
Pack four exits in one projection and one Metal observed-log-probability
call per chunk; compare gradients against enumerating paths and computing
ordinary full log softmax. Separate training and inference (no target
argument to the readout). Compare removing path persistence at frozen
weights by using equal prior mass at each transition. The latter retains
the new projections, changing only how their rows are mixed.

## Frozen R83 control

On 103,680 validation tokens with D3 history, adjacent exits 1→2,
2→3 and 3→4 had mean RMS changes in RMS-normalized state of .004825,
.004013 and .003668. Mean output TV was .026058, .014598 and .013842;
per-row Pearson correlations were .379, .553 and .556. Movement is
neither a calibrated gain nor proof of convergence.

R83's frozen .005 bits/token price policy retained 2.117553 BPB with
21/6294/165/0 chunks selecting depths 1/2/3/4 on its own histories.
Median warm single-row 64-token prefill (64 calls, synchronized M3)
was 3.832 ms eager host break, 2.055 ms compiled masked, and
1.852/2.393/2.776 ms compiled fixed 2/3/4. Masked evaluates all rounds;
compilation and removal of host synchronization changed together.
No wall-clock advantage over fixed D2. The control has no R84 weights.

Guarded checks passed: checkpoint and split hashes, forced exit
replay, suffix changes, resident vs physical decisions on a fixture,
and for R84, D1–5 initial parity and all gradients of four supervised
exits against explicit path enumeration. One seed, reused validation.

## Matched training result

48,000 steps / 98,304,000 targets from scratch, 121,870 parameters.
Fixed D1–5 validation BPB: 2.131088 / 2.123316 / 2.122388 / 2.122513 /
2.123411. At D3, forcing an equal prior at each subsequent transition
raised BPB to 2.123226 (+.000838); this isolates dependence on the
previous mass within this checkpoint. R83 D3 was better by .006127.
The path ablation does not establish a net benefit over R83.
Training took 1,215.47 s excluding evaluations (80,918 warm targets/s,
566.4 MiB sampled RSS). Reload verified, SHA-256
`06610c7882e2b1ca6a20252a4c250a8ef533d554ccff2978e0fdeea5973ad50c`.
