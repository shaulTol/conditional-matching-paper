# Scenario A — why the mmd arm wins the final metric while its trace looks flat

*2026-09-15. Data: `runs/A/*/metrics.json` (Ori's backbone: witness k=50 of 100, floor 0.0,
T 0.3, zeta 5.0, 250/125, no trust region), jobs 46160179-82. Nothing was re-run or tuned.*

## Answer

**Candidate (b) is what happens, and (a) is why the endpoint still wins. (c) is refuted.**
The trace is **not** flat: it falls by **-0.1349 (12.6 SE)** over the first 115 steps and is
then knocked back up by **one oversized late correction at step 116**. P-C1 compares the
first 10 steps with the last 10 and so straddles exactly that blow-up, reporting -0.0008.

## Evidence

### 1. The trace descends strongly, then rebounds (candidate b)

Per-10-step means of the guidance MMD:

```
0.2378  0.1944  0.1596  0.1486  0.1263  0.1131  0.1189  0.1383  0.1181  0.1256  0.1124 | 0.1559  0.2696
                                                                              steps 1-110 | 111-125
```

* steps 1-10 mean **0.2378** -> steps 106-115 mean **0.1029**, i.e. **-0.1349 = 12.6 SE**
  (per-step sd 0.0240). Total range over the run is 0.2903 = 12.1 sd, so this is not noise.
* P-C1 as registered (first10 vs last10) = **-0.0008**, corr -0.266 -> FAIL.

### 2. The rebound is one step, and it is a heavy-tail correction

| step | t | loss | ‖corr‖ applied | ‖corr‖ / cap(tau=1) |
|---|---|---|---|---|
| 114 | 45 | 0.1484 | 4.05 | 0.160 |
| 115 | 41 | 0.1197 | 3.04 | 0.127 |
| **116** | **37** | 0.1254 | **18.61** | **0.824** |
| 117 | 33 | **0.2592** | 2.47 | 0.117 |
| 118-125 | 29..1 | 0.257, 0.159, 0.221, 0.253, 0.301, 0.350, 0.275, 0.170 | | |

Run median ‖corr‖ is 2.47 and the median ratio to the noise-level cap is 0.038; step 116 is
**7.5x the median step** and **22x the median ratio**. The loss never returns to its
pre-116 level. This is the heavy-tail late-step event the noise-level trust region was
designed to clip (8 of 125 steps exceed a tau=0.2 cap) — the trust region is **off** in this
backbone, as in Ori's configuration.

### 3. Why the endpoint still wins (candidate a)

The trace and the final metric are different estimands: the trace is the MMD of **100
in-graph variations conditioned on `pred_x0` at the current (noisy) latent**, whereas the
final number is **2000 fresh samples decoded from the final scribble**. The gains
accumulated over steps 1-115 are carried in the scribble and survive the late damage:
final **0.1557** vs unguided **0.2059** (half-split spread 0.1559/0.1557, so the eval itself
is precise to ~0.0002). A damaged final trace value (0.17-0.35) therefore coexists with a
better endpoint without contradiction.

### 4. Scribble-level drift is refuted (candidate c)

The unguided reference path's own intermediate evals wander without trend —
0.2169, 0.1999, 0.2675, 0.2061, 0.1330 (8 samples each, hence the spread) — and its final
2000-sample MMD is 0.2059. There is no downward drift for the guided arm to be riding.

## Consequence

Reported in `HYPOTHESIS.md` AMENDMENT 5: the **final fresh-sample MMD against the common
unguided reference** is the primary measure; the trace and P-C1 are diagnostics, reported
with the full per-10-step profile (never a single first-vs-last number, which is what hid a
12.6-SE descent here) and compared only against the same arm's own trace.

## Note on the point arm (not a criterion defect)

`point_witness50` PASSES P-C1 (delta -0.0610, corr -0.832) yet its final MMD is **worse**
than unguided (0.2408 vs 0.2059). That is not a defect: its trace measures its OWN
objective, `‖e - y*‖²`, which it descends monotonically (0.4084 -> 0.3410), while the final
metric measures MMD to `S_G`. An arm that successfully optimises a point target and is
thereby worse at matching a distribution is precisely what P-B1/P-B2 predict.

## Missing from Scenario A: the oracle floor

`cache/A/oracle.pt` was **never written** — setup job 46160178 exited 1 after writing the
rest of the cache: the oracle block fed fp16 latents to the fp32 sprinter VAE
(`RuntimeError: Input type (c10::Half) and bias type (float) should be the same`), the cast
that `generate_and_store_cs` / `evaluate_distribution_mmd` both perform. **The completed A
arms are unaffected** (they read only the files written before the crash; all six real runs
share target hash `67dc42470650`), but `L(x_f)` and the `‖x* - x_f‖` columns are missing.
Fixed in `setup_targets.py`, with `ORACLE_ONLY=1 sbatch submit_setup.sh A` to compute it
from the existing cache without rewriting anything the finished runs used.

## Scenario A PGD, stated precisely

Its starting loss is **0.1942** (the step-0 1-sample evaluation of `x0`). All three eps end
far above it (finals 0.507 / 0.814 / 0.806); two of three dip below it transiently
(min over steps>=1: 0.1554 at eps 32, 0.1766 at eps 64, 0.3365 at eps 128). Note the 0.4218
figure is **Scenario B's** 2000-sample `L(x0)` and does not apply here.
