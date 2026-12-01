# Adversarial harness: skip-connection forgery (end-to-end)

This harness shows that the skip-connection proof is sound only because its
challenge is bound to the commitments by Fiat-Shamir. It mirrors the zkGPT
`LASSO_ADV_TEST` harness. It is gated by an environment variable, and on the
honest path the code behaves exactly as before (the injected delta is the zero
tensor).

## The protocol being tested

`skip-connection` proves `z = x + y` (the residual add). The prover commits
`com_x`, `com_y`, `com_z`, absorbs them into the transcript, draws the
evaluation point `u` from the transcript, opens all three at `u`, and checks
`z_hat == x_hat + y_hat` (multilinear-extension linearity). The guard that
carries the weight is commit-before-challenge: `u` comes from a transcript that
has already absorbed the commitments.

## The forgery

A malicious prover certifies a false output `z' = (x + y) + e_0`, where only
coordinate 0 is wrong. Linearity at one point `u` holds exactly when
`MLE(e_0)(u) = prod_i (1 - u_i) = 0`. If the challenge is not bound to the
commitments, the prover picks `u[0] = 1`, a root of that polynomial, and the
check passes even though `z' != x + y`.

## Modes

| Variable | Binary | Effect |
|---|---|---|
| `ZKLLM_ADV_TEST=FORGE` | `skip-connection` | commits and outputs `z' = x + y + e_0`, overrides `u[0] := 1` |
| `ZKLLM_ADV_TEST=NONBINDING` | `main verify-skip` | models the released verifier: skips the transcript-binding check and the cleartext recomputation. The linearity check still runs |
| unset | both | honest behaviour, unchanged |

## Results (LLaMA-2-7B, layer 0, A100-SXM4-40GB)

| Case | Proof | Verifier | Outcome |
|---|---|---|---|
| 1 | honest | binding (corrected) | PASS: `skip-connection OK (\|u\|=23, \|com\|=2048, \|opx\|=37)` |
| 2 | forged | binding (corrected) | REJECT: `transcript divergence at u[0] (commit-before-challenge FAILED)` |
| 3 | forged | non-binding (released model) | ACCEPT: the false output is certified |
| 0 | honest | non-binding | PASS (so non-binding mode does not accept everything) |

The forged proof is internally consistent: `com_z' = commit(z')`, and the three
openings are real openings at `u'`. The only check that separates it from an
honest proof is the Fiat-Shamir binding.

## Reproduce

First produce an honest layer-0 run (`LAYER_LIMIT=1` in the reproduction
notebook, with intermediates kept). Pass absolute paths: the verifier absorbs
the file names into the transcript, so it must see the same paths the prover
used.

```bash
R=$(pwd)
GEN=$R/zkllm-workdir/Llama-2-7b/input_layernorm.weight-pp.bin
IN=$R/work/7b-layer000-input.bin
OUT=$R/work/7b-layer000-attn-out.bin

./main verify-skip $R/work/7b-layer000-post-attn.bin.proof $IN $OUT $GEN               # 1: PASS
ZKLLM_ADV_TEST=FORGE ./skip-connection $IN $OUT $R/work/forge-postattn.bin $GEN
./main verify-skip $R/work/forge-postattn.bin.proof $IN $OUT $GEN                      # 2: REJECT
ZKLLM_ADV_TEST=NONBINDING ./main verify-skip $R/work/forge-postattn.bin.proof $IN $OUT $GEN   # 3: ACCEPT
ZKLLM_ADV_TEST=NONBINDING ./main verify-skip $R/work/7b-layer000-post-attn.bin.proof $IN $OUT $GEN  # 0: PASS
```

The binary's verdict is in the log text. Read the log, not the exit code.

## Scope

The demonstration covers the skip-connection stage, which is the stage with a
standalone verifier (`verify-skip`) and a stable on-disk proof format. The
self-attention, FFN and RMSNorm stages expose no equivalent standalone verifier
in this fork, so the findings for those stages stay at the protocol level.
