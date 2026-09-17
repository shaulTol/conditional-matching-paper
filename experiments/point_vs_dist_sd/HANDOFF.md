# Handoff — point-vs-distribution SD ablation

**For:** Ori (and an agent working on his behalf)
**From:** Shaul's fork, branch `tfg-generalization-v2`
**Updated:** 2026-09-17

> **If you are an agent reading this:** this branch contains several unrelated lines of
> work and a number of *superseded* results. Read section 1 before running anything, and
> trust section 5 over any number you find elsewhere in the repo. Anything labelled
> RETIRED / superseded / withdrawn is kept deliberately for the record and must not be
> quoted as a result.

---

## 1. What this experiment is

A three-arm ablation separating two things that are usually conflated when you "steer"
an image generator by optimising its conditioning input `x` (here: the scribble):

| arm | prior on `x` | objective | selection |
|---|---|---|---|
| **1. PGD** (AdvI2I-style, arXiv 2410.21471) | none — an ε-ball around `x0` | `‖CLIP(y) − y*‖²` | none |
| **2. MLGD-F point** | diffusion (Algorithm 1) | `‖CLIP(y) − y*‖²` | witness k=50 |
| **3. MLGD-F distributional** (your method) | diffusion (Algorithm 1) | `MMD(S_cond, S_G)` | witness k=50 |

- **1 → 2** isolates the *diffusion prior*.
- **2 → 3** isolates the *distributional target*.

Every arm runs at your gender configuration (section 4) so the only differences are the
ones above.

---

## 2. Where the code is

**Repo:** Shaul's fork, branch `tfg-generalization-v2`, directory `experiments/point_vs_dist_sd/`.

| file | role |
|---|---|
| `HANDOFF.md` | this file — start here |
| `HYPOTHESIS.md` | pre-registration + 8 dated amendments. **The amendments are where the defects and withdrawals are recorded — read them.** |
| `README.md` | run order, deviations log |
| `common.py` | prompts, seeds, cache I/O. `NEUTRAL_PROMPT` etc. match main's defaults |
| `setup_targets.py` | builds the shared, byte-identical target/`y*`/scribble cache per scenario |
| `run_pgd_arm.py` | arm 1 (no diffusion) |
| `submit_setup.sh`, `submit_arm.sh` | the SLURM entry points |
| `build_report.py` | metrics table + PC1 figures → `RESULTS.md` |
| `build_summary_pdf.py` | the 4-page visual summary (`figures/summary_report.pdf`) |
| `build_visual_pdf.py` | exhaustive per-run visual dump (`figures/visual_report.pdf`) |
| `tests/test_witness_port.py` | proves our witness code == yours (section 3) |

**Other directories on this branch are NOT part of this experiment** and can be ignored
for porting purposes: `experiments/model-optimization/` (a separate compute-optimisation
campaign), `experiments/witness_unimodal/` (already merged to your main as `01e5c58`),
`simulations/` (the synthetic TFG engine).

### Changes to the SD pipeline

`SD_cond_SD_controlnet/scripts/run_mlgd_f.py` and `src/` carry **opt-in flags only** —
defaults reproduce main's behaviour. Flags added relative to `upstream/main`:

```
--loss_fn point            (main has mmd|swd; we added "point")
--point_target_pt PATH     ({'y_star': [1,768]} for the point arm)
--target_cache DIR         (read a prebuilt target set instead of generating one)
--trust_noise TAU          (step cap ‖Δ‖ ≤ τ·√(1−ᾱ_t); 0 = off = main's behaviour)
--backsel / --backsel_weighting / --backsel_soft_tau_{mode,scale}
--witness_bandwidth_scale / --witness_kernel_alpha
--eval_n / --eval_n_intermediate / --eval_batch_size
--variation_batch_size / --variation_cn_scale
--mmd_cache_target         (exact speedup: target-target kernel block computed once)
--arch_single_batch / --profile / --no_vis / --seeded_rng / --engine
```

New modules: `src/backsel.py`, `src/trust.py`, `src/profiling.py`, `src/tfg_engine_path.py`,
`src/_tfg_path.py`. `src/generation.py` and `src/metrics.py` are modified.

---

## 3. The witness code is yours, verbatim

`_witness_select_indices`, `_log_witness_selection` and `compute_witness_scores` are a
verbatim port from `upstream/main`. `tests/test_witness_port.py` asserts **bitwise-identical**
selections and probabilities against main's own functions across
k ∈ {1,5,20,40} × floor ∈ {0,0.3,1} × T ∈ {0.3,1,2} × replacement, including your exact
k=50 / floor 0.0 / T 0.3 setting — 88 cases, run locally.

`scribble_env` has no pytest, so on the cluster an equivalent **72-case driver** runs the
same assertions (k ∈ {1,5,50,100}, your exact config, the expand/detach check) under its
torch 2.10.

---

## 4. Configuration (your gender run, unchanged)

```
--n_steps 250 --start_step 125 --num_variations 100 \
--backsel_k 50 --backsel_rule witness --witness_floor 0.0 --witness_temperature 0.3 \
--base_zeta 5.0 --guidance_scale 0.0 --controlnet_scale 0.5 --seed 1 \
--sprinter_variation_prompt "a superrealistic professional photograph of" \
--sprinter_eval_prompt     "a superrealistic professional photograph of"
```

Notes:
- `n_steps 250 / start_step 125` ⇒ **125 guided steps** (SDEdit starts halfway). This is
  what your flags produce; it is not a shortened schedule.
- Trust region is **OFF** (`--trust_noise 0`), matching your config.
- Arm 2 swaps in `--loss_fn point`; arm 1 uses neither the diffusion loop nor selection.
- Targets are built with the **same recipe as `build_targets_gender`**: 3 male portraits on
  the oval/sobel proxy, HED of image #2, then each group regenerated conditioned on that
  scribble at `cn_scale 0.5`.

Env knobs understood by `submit_arm.sh` (defaults = the above):
`ZETA`, `TRUST_TAU`, `N_COND`, `BACKSEL`, `BACKSEL_RULE`, `BACKSEL_K`, `W_FLOOR`, `W_TEMP`,
`SEED`, `TAG`, `SMOKE=1`, `GATE=1`. `submit_setup.sh` also takes `ORACLE_ONLY=1`.

---

## 5. Scenarios and results

### 5.1 Scenario M2F — male scribble → reachable female target  ← **the clean test**

`x0` = HED scribble of a generated **male** portrait. Target = 100 samples of
`f_phi(x_f, neutral)` where `x_f` = HED of a generated **female** portrait;
`y*` = CLIP centroid of that set. `x0 ≠ x_f` (verified by file hash), so there is a real
distance to travel, **and** `x_f` is a zero-loss solution, so the target is reachable.
Oracle floor `L(x_f) = 0.1709`.

| arm | job | final MMD (2000 samples) | Δ vs unguided 0.6337 |
|---|---|---|---|
| arm 3 — MMD + witness | 46176215 | **0.4041** | **+0.2296** |
| arm 2 — point + witness | 46176216 | 0.4096 | +0.2242 |
| arm 2 — point + witness, **replicate** | 46185833 | 0.4258 | +0.2079 |
| arm 2b — point, n_cond=1 | 46176218 | 0.6855 | −0.0518 *(see 6.3)* |
| arm 1 — PGD ε=32 / 64 / 128 | 46176217 | 0.5831 / 0.8437 / 0.8058 | +0.125 / −0.136 / −0.098 |

⚠️ **Run-to-run spread is larger than the arm-to-arm gap.** Two runs of arm 2 at
*identical* configuration and seed, differing only in compute node, gave 0.4096 and 0.4258
— a spread of **0.0162** from GPU nondeterminism. The arm-2-vs-arm-3 gap is **0.0055**, and
Scenario B's is 0.0021. **Neither gap is resolvable at n=1 run per arm**; any claim about
which objective wins requires seed replicates. Replicates at seed 2 are in flight
(jobs 46188932 / 46188933).

**Reading:** guidance works and is visible — unguided generations are men, both guided arms
produce women, from a scribble edit of mean |Δ| ≈ 4/255. But **arms 2 and 3 are tied**
(0.0055 apart) on a target that is reachable by construction, so the distributional
objective shows no advantage over the point objective here. PGD helps only at the smallest
ε and degrades as the ball grows — the prior contrast (1 vs 2) does hold.

### 5.2 Scenario B — male scribble → balanced 50/50 target

`x0` as above; target = `G_bal`, 10 "Man" + 10 "Woman" portraits conditioned on `x0`;
`y*` = its CLIP centroid.

| arm | job | final MMD | Δ vs unguided 0.5240 | PC1 var ratio | p(male) | frac confident |
|---|---|---|---|---|---|---|
| arm 3 — MMD + witness | 46169137 | 0.4549 | +0.0690 | 0.233 | 0.532 | 0.112 |
| arm 2 — point + witness | 46169138 | 0.4528 | +0.0712 | 0.232 | 0.578 | 0.061 |
| arm 2b — point, n_cond=1 | 46183282 | 0.5296 | −0.0057 | — | — | — |
| arm 1 — PGD ε=32/64/128 | 46169139 | 0.590 / 0.747 / 0.893 | −0.090 / −0.247 / −0.393 (ref 0.5001) | 0.065 / 0.013 / 0.001 | — | — |

**Reading:** both guided arms beat unguided by ~0.07, and mean `p(male)` ≈ 0.53 looks like
the 50/50 you report — but only **11 % of samples are confidently male or female**, so the
population is androgynous faces averaging 0.5, not a mixture of men and women. The
generated grids (page 3 of the summary PDF) are visibly still male/ambiguous.

⚠️ **B cannot test the bimodal hypothesis.** ~97 % of `G_bal`'s PC1 variance is *between*
the Man and Woman groups, i.e. created by the two **generating prompts**, while guidance
and evaluation both use one **neutral** prompt. That spread is unreachable by construction:
the best ratio anything achieves is 0.300 (the untouched reference) and the unguided
trajectory alone falls to 0.046. This is why M2F was built.

**Open question for you:** is your bimodal gender result bimodal in the *per-sample*
`p(male)` histogram (mass at 0 and 1), or piled at 0.5 like ours? We could not find your
run outputs under `/sci/labs/orzuk/shaulytolk`, so we could not compare. **If you can share
that histogram or a sample grid, it settles whether we reproduced you or diverged.**

### 5.3 Fair-comparison controls for the n_cond=1 arm (M2F)

| arm | job | MMD | Δ | median ‖corr‖ | max |
|---|---|---|---|---|---|
| n=1, as originally run | 46176218 | 0.6855 | −0.052 | 12.01 | 143.3 |
| n=1 + trust τ=1.0 | 46185831 | 0.6852 | −0.052 | 7.71 | 69.1 |
| n=1 + ζ=0.32 (step-matched) | 46185832 | **0.5643** | **+0.069** | 0.43 | 6.6 |
| n=100, no witness selection | 46188931 | *running* | | | |
| (reference) point + witness n=100 | 46176216 | 0.4096 | +0.224 | 0.77 | 5.9 |

See 6.3 for what this changed.

---

## 6. Defects, withdrawals and things NOT to quote

These are the reasons this branch looks messy. All are recorded in `HYPOTHESIS.md`.

### 6.1 Scenario A is DELETED (Amendment 7)
The original "Scenario A" was built with `x0 = x_f` — the arms started **at** the zero-loss
solution and its "unguided reference" was the oracle. It had no discriminative power. **No
Scenario A number is carried forward**, including an mmd arm that scored *better than the
oracle* (0.1557), which is almost certainly finite-sample noise. Its cluster artifacts are
retired in place as `runs/RETIRED_A_x0_equals_xf/` and `cache/RETIRED_A_x0_equals_xf/`.
Scenario M2F replaces it.

### 6.2 The P-C1 trend criterion is defective (Amendment 5)
P-C1 compared the first 10 and last 10 guided steps. For the mmd arm the window straddles a
single outlier step (step 116, ‖corr‖ 7.5× the median), so it reported −0.0008 and called a
**12.6-SE descent** "flat". **Primary measure is the final fresh-sample MMD (2000 samples,
fixed seeds) against a common unguided reference**; P-C1 and traces are diagnostics only.

### 6.3 The n_cond=1 arm was not a fair control (Amendment 8)
As originally run it measured **optimizer divergence**, not the point objective: the
single-sample gradient is ~37× larger (median 1.96 vs 0.053), and with the trust region off
the applied corrections were ~16× too large (median 12.01, max 143), which destroys the
scribble (mean |Δ| 75.4/255) so the sprinter renders texture collages from a noise
conditioning image. At **matched step size** (ζ=0.32) the same arm flips from −0.052 to
**+0.069**. So the original panel must not be used as evidence about the point objective.
The batch still helps ~3× more (+0.224 vs +0.069), so one sample does carry less
information — but that is the claim, stated on fair evidence.
(Note: trust τ=1.0 did **not** rescue it — the cap `τ·√(1−ᾱ_t)` is too loose at high noise.)

### 6.4 `BACKSEL=0` does NOT disable back-selection (submit_arm.sh)
`submit_arm.sh:95` — when `BACKSEL=0` **and** `BACKSEL_K != 0`, the script falls through to
the *shared witness config*. Setting `BACKSEL=0` therefore re-runs the witness arm, and the
tag logic then names the output `_witness50`, **silently overwriting an existing run of that
name**. This destroyed the original `runs/M2F/point_witness50/metrics.json` on 2026-09-17
(its value, 0.4096, survives in `figures/summary_report.pdf`); the overwriting run is kept
as `point_witness50_rep2_salmon05/` and is the replicate quoted in 5.1.
**To actually disable selection use `BACKSEL_K=0`.** Two things worth fixing before reuse:
make the tag unambiguous, and refuse to write into an existing non-empty run directory.

### 6.5 Superseded Scenario B runs
`runs/B/` contains 12 older directories from before the witness/protocol correction
(`mmd`, `point`, `mmd_zeta12_tau0.2`, `pgd_eps32_lrdiv*`, …). Only the `*_witness50` and
`point_n1_nobacksel` dirs are at the configuration in section 4. `figures/visual_report.pdf`
renders all of them without marking which are superseded — use `summary_report.pdf` instead.

---

## 7. Cluster

**Mirror:** `/sci/labs/orzuk/shaulytolk/cdm-perf/experiments/point_vs_dist_sd`
**Env:** `/sci/labs/orzuk/shaulytolk/conditional-matching-paper/scribble_env` (python 3.12)
**Partitions:** `salmon` (L40S 48 GB) for arms, `glacier` (CPU) for reports.

### Run
```bash
cd /sci/labs/orzuk/shaulytolk/cdm-perf/experiments/point_vs_dist_sd
sbatch submit_setup.sh M2F            # or B — build the shared target cache first
sbatch submit_arm.sh mmd   M2F        # arm 3
sbatch submit_arm.sh point M2F        # arm 2
sbatch submit_arm.sh pgd   M2F        # arm 1 (ε sweep)
sbatch submit_report.sh M2F           # RESULTS.md + PC1 figures (compute node)
sbatch submit_visual_pdf.sh           # figures/*.pdf
```

### Where things land
```
cache/{M2F,B}/         targets_cache.npz, targets_clip.pt, point_target.pt,
                       x0.png, x_f.png, y_f.png, oracle.pt, setup_meta.json
runs/M2F/              mmd_witness50/ point_witness50/ point_n1_nobacksel/
                       point_tau1.0_n1_nobacksel/ point_zeta0.32_n1_nobacksel/
                       pgd_eps{32,64,128}/
runs/B/                same + 12 superseded dirs (see 6.4)
  <run>/metrics.json   per-step trace + final 2000-sample eval  ← the authoritative numbers
  <run>/profile.json   timing / VRAM
  <run>/npy/           CLIP embeddings, photos, final scribbles
  <run>/photos_{mlgd_f,regular}/   generated images as PNG
figures/summary_report.pdf   4-page visual summary  ← show this first
logs/pvd_{setup,arm,report}_<jobid>.{log,err}
```

### ⚠️ Two cluster gotchas
1. **SLURM reports `COMPLETED 0:0` for jobs that died.** Two separate incidents (a full
   `$HOME` killing wandb at step 98/125; a PIL ImportError at 1:46). **Always verify
   `len(metrics["steps"])` and the file mtime, never trust the exit code.**
2. **`scribble_env`'s PIL was broken** — its `PIL` symlink pointed at a *python 3.11* build
   while the env is 3.12, so it silently depended on `~/.local`, which some nodes
   (e.g. `salmon-04`) cannot see while others (`salmon-10`, `salmon-05`) can. Fixed on
   2026-09-17 by placing a working py3.12 Pillow at `cdm-perf/.envfix/{PIL,pillow.libs}`
   and repointing the env symlinks (no pip). Old target recorded in
   `cdm-perf/.envfix_PIL_old_target.txt`. **Do not add pip installs to SLURM scripts** —
   that is what corrupted this env originally.

---

## 8. How to port this into main

The pipeline changes are additive and default-off, so the minimal port is:

1. **Cherry-pick the flags you want** from `SD_cond_SD_controlnet/scripts/run_mlgd_f.py`
   (section 2). Each is opt-in; with none of them set, behaviour is main's.
   - For the point arm you need: `--loss_fn point` + `--point_target_pt`.
   - For reproducible shared targets: `--target_cache`.
   - `--trust_noise` and `--mmd_cache_target` are independent improvements (the latter is
     an *exact* speedup — target-target kernel block computed once).
2. **Take `src/backsel.py` and `src/trust.py` as-is**; they have no dependency on the rest
   of this branch. `src/_tfg_path.py` / `src/tfg_engine_path.py` are only needed for
   `--engine tfg` (the synthetic engine path) — **skip them for a main port.**
3. **Do not port `experiments/point_vs_dist_sd/` wholesale** unless you want the campaign
   record. The experiment is reproducible from `setup_targets.py` + `submit_arm.sh` alone.
4. The witness code needs no porting — it is already yours (section 3).

Suggested first step for an agent doing the port: run
`git diff upstream/main -- SD_cond_SD_controlnet/src/ SD_cond_SD_controlnet/scripts/run_mlgd_f.py`
and treat every hunk guarded by a new flag as optional.

---

## 9. What we would like from you

1. **The per-sample `p(male)` histogram (or a sample grid) from your bimodal gender run** —
   to settle 5.2.
2. A sanity check on 5.1: arms 2 and 3 tie on a reachable target. If you expect the
   distributional objective to separate there, tell us what you would change (bandwidth,
   ζ, number of target samples) and we will run it as a registered follow-up.
3. Whether `runs/B`'s superseded directories should be deleted or kept.
