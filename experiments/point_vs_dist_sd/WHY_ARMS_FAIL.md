# Why arms 1 and 2 end worse than doing nothing (Scenario A)

*2026-09-15. From the Scenario-A artifacts already on disk (jobs 46160179-82). No new
cluster runs were launched. Readings for Q1/Q3 were pre-registered in HYPOTHESIS.md
AMENDMENT 6 before any of the numbers below were computed. Q1 and Q2 are **blocked** on the
ssh tunnel (they need the eval embeddings); the exact commands to finish them are at the end.*

---

## VERDICT (plain terms)

**Three different things are going on, and only one of them is about the method.**

1. **Arm 1 (PGD) is structurally rigged to lose in Scenario A, and its result says nothing
   about AdvI2I.** The cached starting scribble *is* x_f, the zero-loss oracle
   (`setup_targets.py` A-branch: `scribble = extract_scribble_hed(y_f)`, and both
   `run_pgd_arm.py` and `run_mlgd_f.py` start from that cached scribble). PGD starts exactly
   at the optimum with no noise added, so every step it takes can only move away from it.
   The brief asked for a *male source scribble* with x_f as the thing to be recovered; the
   implementation starts every arm AT the solution. **This is an experiment-construction
   bug, not a finding.**
2. **Arm 2 (point) loses because of the objective it optimises, not the size of its steps.**
   It moves the latent ~7x LESS than the winning arm and ~60x below its own measured descent
   band, and still damages the metric. Direction, not magnitude (Q3).
3. **Smaller zeta is NOT the fix.** As zeta -> 0 the point arm converges to *doing nothing*
   (the Scenario-B zeta=0 control gives damage of exactly 0.0000), never to beating the
   unguided baseline. Shrinking the step shrinks the damage toward zero; it cannot change
   its sign, because the sign is set by which objective is being descended.

**Recommendation: do NOT run a smaller-zeta point arm as a fix.** Its best possible outcome
is parity with doing nothing, which we already have for free from the zeta=0 control. It is
worth running only if we want the dose-response *curve* for the paper (a 3-point zeta ladder
showing damage -> 0 as steps -> 0 would make the "wrong objective" claim visual). What IS
worth running is **Scenario A rebuilt as specified** — starting from the male scribble so
x_f is a target to recover rather than the starting point.

---

## Q3 — too-large steps, or the wrong objective? **The objective.**

Within Scenario A, at the same backbone (witness k=50, zeta 5, 250/125):

| arm | objective | median step | cumulative step | final MMD vs ref 0.2059 |
|---|---|---|---|---|
| mmd + witness | distributional | **2.469** | 399.1 | **0.1557 (+0.0502 better)** |
| point + witness | point | **0.353** | 57.8 | 0.2408 (-0.0349 worse) |
| point, n_cond=1 | point | 7.703 | 1765.1 | 0.5994 (-0.3935 worse) |

The point+witness arm moves the latent **7x less** than the arm that wins, and **~60x below
its own probe band** (22.3-44.7, AMENDMENT 2) — yet it damages the metric while the
larger-stepping distributional arm improves it. Among the two point arms, damage does scale
with movement (0.353 -> -0.035; 7.703 -> -0.394), so step size sets the *magnitude*. But the
*sign* is set by the objective: every arm descending the point loss ends worse, at every
step size tested; the arm descending the distributional loss ends better.

Supporting dose-response from the superseded Scenario-B ladder (different configuration,
labelled as such): zeta 0 -> damage 0.0000; zeta 4 -> 0.1596; zeta 14/tau 0.2 -> 0.1006;
zeta 14/tau 0.4 -> 0.1116. Damage is present at every nonzero step size and does not grow
proportionally with it (corr(median step, damage) = -0.60, n=3, confounded by tau).

**Reading, per the pre-registration: P-S5 ("wrong objective") is supported; P-S4 ("tune
zeta") is not.** As registered, I therefore do not recommend a smaller-zeta arm as a fix.

**Registered caveat, honoured:** the point arm logs only its own objective per step, so a
true per-step `corr(point-loss progress, MMD change)` is not computable from what is on
disk. The argument above rests on cross-arm and cross-configuration comparisons of the
final metric, not on that correlation, and I am not substituting a weaker proxy for it
silently. Logging an MMD probe every k steps in the point arm would make it directly
testable in one run.

---

## Q4 — step 116: recurring, and what matters is WHEN, not how big

Spikes >5x the median step are **recurring, not one-off**. In the A mmd arm there are three
(steps 69, 91, 116) and **step 116 is not even the largest**:

| step | t | ‖corr‖ | ratio to noise cap | steps left | outcome |
|---|---|---|---|---|---|
| 69 | 225 | **27.66** (largest) | 0.409 | 56 | absorbed (trace back to ~0.11 by step ~105) |
| 91 | 137 | 18.88 | 0.382 | 34 | absorbed within 20 steps |
| 116 | 37 | 18.61 | **0.824** | 9 | **not absorbed** — trace ends elevated |

The discriminator is the spike's size **relative to the remaining noise** (`ratio to
cap(tau=1)`), together with how many steps remain to re-converge. A big spike early is
absorbed; a smaller spike late is not. Spike counts elsewhere: A point+witness 3 (max ratio
0.377), A point n1 7 (max ratio 6.05), B mmd zeta4 2, B mmd zeta12 2, B point zeta4 6.

**On tau: a blanket tau=0.2 is the wrong prescription, exactly as you flagged.** It would
clip 8/125 steps of the A mmd arm (including 116) but **115/125** of the B point zeta14
tau0.4 arm and 47/125 of A point n1 — i.e. it sits below those arms' band floors and would
cancel their guidance. If a cap is used at all it must be **per-arm, calibrated from that
arm's own probe band**, and the honest framing is that for the mmd arm it is a *late-step*
problem: a schedule-aware cap (tight only once `sqrt(1-abar)` is small) targets the actual
failure without touching the early steps that do the useful work. Not run, not recommended
as part of the backbone.

---

## Q5 — is "worse than unguided" real? **Yes, overwhelmingly.**

Eval repeatability from the two disjoint 1000-sample halves is ~0.001:

| arm | guided (halves) | ref (halves) | delta | approx SE | significance |
|---|---|---|---|---|---|
| mmd + witness | 0.1557 (0.1559/0.1557) | 0.2059 (0.2060/0.2076) | **+0.0502** | 0.0008 | **65x SE** |
| point + witness | 0.2408 (0.2417/0.2404) | 0.2059 | **-0.0349** | 0.0010 | **35x SE** |
| point n_cond=1 | 0.5994 (0.5942/0.5989) | 0.2059 | -0.3935 | 0.0025 | 159x SE |

All three are far outside noise.

**Correction to the premise of the question:** the "pgd 0.507 / 0.814 / 0.806" figures are
the PGD arms' **own point loss**, not MMD. The Scenario-A pgd runs have **no fresh-sample
MMD evaluation on disk** (no `metrics.json` in `runs/A/pgd_eps*`), so *"pgd ends worse than
unguided on MMD"* is **not established for Scenario A**. Given point 1 of the verdict it is
also not worth establishing until Scenario A is rebuilt: an arm that starts at the optimum
will lose by construction.

---

## Q1 and Q2 — BLOCKED on the tunnel (not skipped)

Both need the 2000-sample eval embeddings and `cache/A/targets_clip.pt`, which are on the
cluster; the tunnel has been refusing connections since partway through this analysis.
Nothing in the verdict above depends on them: they refine *how* the point arm fails
(collapse vs mean-miss) and whether P-A1's unimodality premise was sound.

To finish, once the tunnel is up:

```bash
cd /Users/stolk/github/conditional-matching-paper
R=/sci/labs/orzuk/shaulytolk/cdm-perf/experiments/point_vs_dist_sd
mkdir -p experiments/point_vs_dist_sd/cache/A
for f in targets_clip.pt point_target.pt; do
  ssh -p 2222 shaulytolk@localhost "cat $R/cache/A/$f" </dev/null > experiments/point_vs_dist_sd/cache/A/$f
done
for d in mmd_witness50 point_witness50 point_n1_nobacksel; do
  mkdir -p output/pvd_A/$d/npy
  for f in eval_clip_mlgd_f.npy eval_clip_regular.npy; do
    ssh -p 2222 shaulytolk@localhost "cat $R/runs/A/$d/npy/$f" </dev/null > output/pvd_A/$d/npy/$f
  done
done
```

Then: PC1 variance ratio vs S_G, `|gen mean - target mean|` in units of the target SD, the
XX/XY/YY kernel blocks per arm (Q1), and S_G's PC1 variance / effective rank / mean pairwise
distance versus G_bal's (Q2). Pre-registered thresholds stand: **variance ratio >= 0.8
refutes the collapse story for Scenario A**, and if S_G's spread is comparable to G_bal's
then P-A1's premise was wrong and that is recorded as a pre-registration miss (P-A1's FAILED
verdict itself is untouched).

---

## What I recommend running (in priority order)

1. **Rebuild Scenario A as specified** — start from the male source scribble, keep x_f as
   the oracle. Without this, arm 1 is meaningless and arms 2-3 are measuring recovery from
   SDEdit noise rather than recovery of a different scribble. One `setup_targets.py` change.
2. **Compute `cache/A/oracle.pt`** (`ORACLE_ONLY=1 sbatch submit_setup.sh A`) so L(x_f) and
   the ‖x* − x_f‖ columns exist for whichever version of A we report.
3. **Not** a smaller-zeta point arm as a fix — see the verdict. Only as an optional
   dose-response figure.
