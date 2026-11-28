# Method V2 Stage 2 Report

Selected variant: V3_wide_angvel_kappa. New independent training seeds 201-220; P0 comparison seeds 201-212.

STAGE2_PREREGISTRATION SHA-256: `6e96e8e8e58c799c6ae32945d831a1991a6a66286fad4acc83370dcacceeb950`

H1 supported. All outcomes are retained regardless of direction or significance.

Two-sided independent-label Monte Carlo permutation tests, B=1,000,000, RNG seed 20261122 reset for each hypothesis, p=(b+1)/(B+1), alpha=0.05. H1 uses its raw p; H2/H3 use Holm family size 2. Support additionally requires a negative mean difference. H3 uses all 20 selected-variant runs and 12 P0 runs, following the previous preregistration's unpaired analysis.

| Hypothesis | Condition | Comparator | n selected / comparator | Selected mean +/- SD | Comparator mean +/- SD | Difference | Welch 95% CI | Hedges g | b / B | Raw p | Holm p | Supported |
| --- | --- | --- | --- | --- | --- | ---: | --- | ---: | --- | ---: | ---: | --- |
| H1 | low_friction | C0_cooperative | 20 / 20 | 4.44399 +/- 7.10254 | 23.2068 +/- 12.5713 | -18.7628 | [-25.3566, -12.1691] | -1.80116 | 2 / 1000000 | 2.999997e-06 | not adjusted | True |
| H2 | push_x1.5 | C0_cooperative | 20 / 20 | 43.4073 +/- 34.8034 | 49.9612 +/- 37.662 | -6.55395 | [-29.7718, 16.6639] | -0.177149 | 569302 / 1000000 | 0.56930243 | 0.569302 | False |
| H3 | low_friction | P0_default | 20 / 12 | 4.44399 +/- 7.10254 | 30.9368 +/- 28.4633 | -26.4928 | [-44.7562, -8.22942] | -1.42371 | 48 / 1000000 | 4.8999951e-05 | 9.79999e-05 | True |

## Per-Seed Raw Values

| Variant | Seed | Low friction falls / episodes | Low friction falls/100ep | Push x1.5 falls / episodes | Push x1.5 falls/100ep | Sum score | Nominal falls / episodes | Nominal falls/100ep | Nominal tracking (m/s) |
| --- | ---: | --- | ---: | --- | ---: | ---: | --- | ---: | ---: |
| C0_cooperative | 201 | 248 / 760 | 32.631579 | 99 / 611 | 16.202946 | 48.834525 | 0 / 512 | 0 | 0.033988738 |
| C0_cooperative | 202 | 361 / 873 | 41.351661 | 2051 / 2563 | 80.02341 | 121.37507 | 0 / 512 | 0 | 0.037488941 |
| C0_cooperative | 203 | 234 / 746 | 31.367292 | 1 / 513 | 0.19493177 | 31.562224 | 0 / 512 | 0 | 0.031874566 |
| C0_cooperative | 204 | 116 / 628 | 18.471338 | 2640 / 3152 | 83.756345 | 102.22768 | 0 / 512 | 0 | 0.042677288 |
| C0_cooperative | 205 | 35 / 547 | 6.3985375 | 0 / 512 | 0 | 6.3985375 | 0 / 512 | 0 | 0.032439576 |
| C0_cooperative | 206 | 26 / 538 | 4.8327138 | 1280 / 1792 | 71.428571 | 76.261285 | 0 / 512 | 0 | 0.034733308 |
| C0_cooperative | 207 | 129 / 641 | 20.124805 | 31 / 543 | 5.7090239 | 25.833829 | 0 / 512 | 0 | 0.031394703 |
| C0_cooperative | 208 | 138 / 650 | 21.230769 | 3939 / 4451 | 88.496967 | 109.72774 | 0 / 512 | 0 | 0.034079095 |
| C0_cooperative | 209 | 164 / 676 | 24.260355 | 1796 / 2308 | 77.816291 | 102.07665 | 0 / 512 | 0 | 0.032334133 |
| C0_cooperative | 210 | 209 / 721 | 28.987517 | 2754 / 3265 | 84.349158 | 113.33668 | 0 / 512 | 0 | 0.03171713 |
| C0_cooperative | 211 | 35 / 547 | 6.3985375 | 748 / 1260 | 59.365079 | 65.763617 | 0 / 512 | 0 | 0.035080098 |
| C0_cooperative | 212 | 44 / 556 | 7.9136691 | 3962 / 4474 | 88.556102 | 96.469771 | 0 / 512 | 0 | 0.031127895 |
| C0_cooperative | 213 | 119 / 631 | 18.858954 | 0 / 512 | 0 | 18.858954 | 0 / 512 | 0 | 0.033763377 |
| C0_cooperative | 214 | 40 / 552 | 7.2463768 | 1532 / 2044 | 74.951076 | 82.197453 | 0 / 512 | 0 | 0.034959734 |
| C0_cooperative | 215 | 84 / 596 | 14.09396 | 1475 / 1987 | 74.232511 | 88.326471 | 0 / 512 | 0 | 0.035631431 |
| C0_cooperative | 216 | 396 / 908 | 43.612335 | 1883 / 2395 | 78.622129 | 122.23446 | 0 / 512 | 0 | 0.033849327 |
| C0_cooperative | 217 | 289 / 801 | 36.0799 | 3417 / 3929 | 86.968694 | 123.04859 | 0 / 512 | 0 | 0.033630385 |
| C0_cooperative | 218 | 226 / 738 | 30.623306 | 0 / 512 | 0 | 30.623306 | 0 / 512 | 0 | 0.03309814 |
| C0_cooperative | 219 | 337 / 849 | 39.693757 | 203 / 711 | 28.551336 | 68.245094 | 0 / 512 | 0 | 0.029090771 |
| C0_cooperative | 220 | 219 / 731 | 29.95896 | 0 / 512 | 0 | 29.95896 | 0 / 512 | 0 | 0.034655047 |
| P0_default | 201 | 40 / 552 | 7.2463768 | 239 / 751 | 31.824234 | 39.070611 | 0 / 512 | 0 | 0.029524204 |
| P0_default | 202 | 5084 / 5591 | 90.931855 | 0 / 512 | 0 | 90.931855 | 0 / 512 | 0 | 0.030942078 |
| P0_default | 203 | 116 / 628 | 18.471338 | 1789 / 2301 | 77.748805 | 96.220142 | 0 / 512 | 0 | 0.027582568 |
| P0_default | 204 | 13 / 525 | 2.4761905 | 1427 / 1939 | 73.594636 | 76.070827 | 0 / 512 | 0 | 0.030287739 |
| P0_default | 205 | 396 / 908 | 43.612335 | 1548 / 2060 | 75.145631 | 118.75797 | 0 / 512 | 0 | 0.029295956 |
| P0_default | 206 | 108 / 620 | 17.419355 | 5270 / 5782 | 91.144933 | 108.56429 | 0 / 512 | 0 | 0.039993928 |
| P0_default | 207 | 116 / 628 | 18.471338 | 0 / 512 | 0 | 18.471338 | 0 / 512 | 0 | 0.033552367 |
| P0_default | 208 | 193 / 705 | 27.375887 | 0 / 512 | 0 | 27.375887 | 0 / 512 | 0 | 0.025645738 |
| P0_default | 209 | 31 / 543 | 5.7090239 | 3457 / 3969 | 87.100025 | 92.809049 | 0 / 512 | 0 | 0.038674942 |
| P0_default | 210 | 174 / 686 | 25.364431 | 704 / 1216 | 57.894737 | 83.259168 | 0 / 512 | 0 | 0.028796825 |
| P0_default | 211 | 2329 / 2841 | 81.978177 | 2775 / 3287 | 84.423486 | 166.40166 | 0 / 512 | 0 | 0.040720805 |
| P0_default | 212 | 243 / 755 | 32.18543 | 1385 / 1897 | 73.010016 | 105.19545 | 0 / 512 | 0 | 0.033436369 |
| V3_wide_angvel_kappa | 201 | 31 / 543 | 5.7090239 | 1102 / 1614 | 68.277571 | 73.986595 | 0 / 512 | 0 | 0.033291088 |
| V3_wide_angvel_kappa | 202 | 19 / 531 | 3.5781544 | 2 / 514 | 0.38910506 | 3.9672595 | 0 / 512 | 0 | 0.032633539 |
| V3_wide_angvel_kappa | 203 | 3 / 515 | 0.58252427 | 1634 / 2146 | 76.141659 | 76.724183 | 0 / 512 | 0 | 0.031485882 |
| V3_wide_angvel_kappa | 204 | 135 / 647 | 20.865533 | 81 / 593 | 13.659359 | 34.524892 | 0 / 512 | 0 | 0.039691321 |
| V3_wide_angvel_kappa | 205 | 0 / 512 | 0 | 849 / 1361 | 62.380602 | 62.380602 | 0 / 512 | 0 | 0.029111489 |
| V3_wide_angvel_kappa | 206 | 41 / 553 | 7.4141049 | 1765 / 2277 | 77.514273 | 84.928378 | 0 / 512 | 0 | 0.035546832 |
| V3_wide_angvel_kappa | 207 | 177 / 689 | 25.689405 | 0 / 512 | 0 | 25.689405 | 0 / 512 | 0 | 0.027549683 |
| V3_wide_angvel_kappa | 208 | 13 / 525 | 2.4761905 | 1807 / 2319 | 77.921518 | 80.397708 | 0 / 512 | 0 | 0.034224337 |
| V3_wide_angvel_kappa | 209 | 3 / 515 | 0.58252427 | 619 / 1131 | 54.730327 | 55.312851 | 0 / 512 | 0 | 0.028770637 |
| V3_wide_angvel_kappa | 210 | 1 / 513 | 0.19493177 | 0 / 512 | 0 | 0.19493177 | 0 / 512 | 0 | 0.030016097 |
| V3_wide_angvel_kappa | 211 | 1 / 513 | 0.19493177 | 0 / 512 | 0 | 0.19493177 | 0 / 512 | 0 | 0.032732175 |
| V3_wide_angvel_kappa | 212 | 2 / 514 | 0.38910506 | 3182 / 3694 | 86.139686 | 86.528791 | 0 / 512 | 0 | 0.030406249 |
| V3_wide_angvel_kappa | 213 | 56 / 568 | 9.8591549 | 1914 / 2426 | 78.895301 | 88.754456 | 0 / 512 | 0 | 0.028200646 |
| V3_wide_angvel_kappa | 214 | 0 / 512 | 0 | 836 / 1348 | 62.017804 | 62.017804 | 0 / 512 | 0 | 0.028347061 |
| V3_wide_angvel_kappa | 215 | 13 / 525 | 2.4761905 | 1889 / 2401 | 78.675552 | 81.151742 | 0 / 512 | 0 | 0.030015112 |
| V3_wide_angvel_kappa | 216 | 1 / 513 | 0.19493177 | 0 / 512 | 0 | 0.19493177 | 0 / 512 | 0 | 0.028372626 |
| V3_wide_angvel_kappa | 217 | 4 / 516 | 0.7751938 | 513 / 1025 | 50.04878 | 50.823974 | 0 / 512 | 0 | 0.029499545 |
| V3_wide_angvel_kappa | 218 | 37 / 549 | 6.7395264 | 1133 / 1645 | 68.87538 | 75.614906 | 0 / 512 | 0 | 0.031655085 |
| V3_wide_angvel_kappa | 219 | 6 / 518 | 1.1583012 | 73 / 585 | 12.478632 | 13.636934 | 0 / 512 | 0 | 0.02624747 |
| V3_wide_angvel_kappa | 220 | 0 / 512 | 0 | 0 / 512 | 0 | 0 | 0 / 512 | 0 | 0.031186344 |

## Descriptive Summaries

| Variant | Condition | Falls/100ep mean +/- SD | Tracking mean +/- SD (m/s) |
| --- | --- | --- | --- |
| C0_cooperative | low_friction | 23.2068 +/- 12.5713 | 0.0755395 +/- 0.0443605 |
| C0_cooperative | nominal | 0 +/- 0 | 0.0338807 +/- 0.00279106 |
| C0_cooperative | push_x1.5 | 49.9612 +/- 37.662 | 0.322972 +/- 0.0454125 |
| P0_default | low_friction | 30.9368 +/- 28.4633 | 0.122059 +/- 0.101558 |
| P0_default | nominal | 0 +/- 0 | 0.0323711 +/- 0.00499976 |
| P0_default | push_x1.5 | 54.3239 +/- 36.1953 | 0.318175 +/- 0.0463446 |
| V3_wide_angvel_kappa | low_friction | 4.44399 +/- 7.10254 | 0.0676025 +/- 0.0389976 |
| V3_wide_angvel_kappa | nominal | 0 +/- 0 | 0.0309492 +/- 0.00314159 |
| V3_wide_angvel_kappa | push_x1.5 | 43.4073 +/- 34.8034 | 0.261971 +/- 0.0364581 |

## Deviations

# Deviations and implementation notes

2026-11-22T21:08:24+08:00: Seed guards widened in memory; reward-only overlays audited for every run. sigma_angvel not found; actual frozen field sigma_omega=0.5. No frozen files changed. P0-selection/H3 identity handling fixed before training.

## 2026-11-22 - User-authorized pilot admission correction

At 22:26:12 Asia/Shanghai, P0_default seed 101 had reached iteration 2775,
with 4453.86 seconds elapsed, 2045 resource samples and a measured peak of
4182 MiB. pilot.calibrated was still false because the scheduler set it only
inside finish(), after all 3000 iterations and completion validation. Its
single-active-task pilot gate therefore kept GPU 4 idle despite sufficient
resource measurements. There was no training failure or missing memory sample.

The user explicitly requested immediate use of GPU 4 without interrupting the
running training or editing the registered plan. The scheduler now calibrates
resource admission after at least 180 active seconds, 100 completed iterations,
3 observations and a positive measured memory peak. Full-run duration remains
unmeasured until the original run completes naturally; partial-run ETA is
explicitly labelled an extrapolation. The full completion branch still records
the actual 3000-iteration duration, even after early resource calibration.
This resource gate also avoids the same unnecessary serialization in stage 2.

This is an authorized deviation from the plan's complete-pilot scheduling
sentence, not an amendment to that immutable file. STAGE1_PLAN.md, all frozen
training source, launcher, reward/configuration overlays, seed/run order,
training hyperparameters, evaluation and selection/statistical rules are
unchanged. Only GPUs 1 and 4 remain authorized, one of our tasks per card;
memory/utilization admission and /data 10 GiB guard remain in force.

The previous supervisor and implementation manifest are preserved in
_revisions/20261122_pilot_calibration/. The implementation manifest is updated
with the corrected scheduler hash and a separate regression-test hash.
Applying the correction restarts only the workflow and supervisor control
processes by individually verified PIDs; training process groups receive no
signals. The new supervisor adopts the existing training PID/start identity.
The restart audit and pre-restart queue state are stored in the same revision
directory. No checkpoint, result, prior report or prior run is overwritten.

### 2026-11-22T23:31:00+08:00 - Verified application and exact timeline

The correction passed all 33 CPU tests, including 7 new pilot regression tests.
The first control-restart attempt rejected a relative workflow script path
during PID identity checks, before sending any signals. The maintenance helper
was corrected to resolve script paths against each process's actual cwd.

While the sandbox-external control restart awaited approval, the original pilot
completed naturally at 22:32:32, after 4833.360440731049 seconds (80.556 minutes),
with a measured GPU peak of 4182 MiB. The old resident scheduler launched
V1_wide seed 101 on GPU 1 at 22:32:34 (PID 4180699), then V2_wide_angvel seed 101
on GPU 4 at 22:33:24 (PID 4183734). Thus GPU 4's initial launch preceded the
corrected scheduler takeover and must not be attributed to early calibration.
Those launch records hash the already-updated on-disk supervisor; the resident
process still executed the original scheduler until the restart below. This
timing distinction is recorded here without rewriting either run's provenance.

At 23:30:20, only control PIDs 4033700 and 4034020 were individually terminated.
Replacement workflow PID 107948 and supervisor PID 107949 adopted both training
processes with unchanged start identities 838972670 and 838977666. By 23:31:00,
their progress advanced from 2225 to 2250 and 1850 to 1875 iterations,
respectively. Queue status is running, pause_reason is null, and pilot.calibrated
is true. No training process was signalled or restarted; attempt counts remain 1.

Old supervisor SHA-256: 7c0ec1b7f3b158bfed7cbf219f82acdc00095d21ff6ab12e3428233f87f23134.
New supervisor SHA-256: b20bb6ea52bb295a5e0741530becfe5a862c80bce16aee177d7d9e3ecb3b8e3e.
Stage 1 plan SHA-256 remains 8beba7b0478488559c328a4229bcb189115a58a25d6c0cb739d11cc40b212eb3.
Frozen code and all active implementation hashes passed verification after takeover.

## 2026-11-23T03:28:30+08:00 - User-authorized pre-evaluation push amendment and GPU 0 admission

Before any method_v2 checkpoint was evaluated, the user supplied independent
supplementary results from seeds 1-8 showing that push_x2.0 and push_x2.5 were
saturated across eight unrelated methods (91-96 falls/100 episodes), while
push_x1.5 separated Proposed 61, Cooperative 42, PPO 86, and Same sign 84.
No method_v2 evaluation process, eval plan, eval state, eval output directory,
or Stage 1 report existed at the time of this amendment; the training queue
remains the only active method_v2 work.

The immutable STAGE1_PLAN.md was not edited. A new read-only
STAGE1_PLAN_v2.md was created before evaluation, changing the Stage 1 push
condition and score from push_x2.0 (vx +/-2.4, vy +/-1.2) to push_x1.5
(vx +/-1.8, vy +/-0.9), while retaining the exact existing supplement
inject_push implementation, all other conditions, the tracking gate, and the
exploratory selection rule. Its SHA-256 is
45bf243bf776e1ffceb55977c371013be9dcab4a1b2aa504ba98e19ce296bfa3.
The future Stage 2 H2 template was changed correspondingly to push_x1.5;
H1/H3, sample sizes, RNG, permutation, Holm, CI, effect-size and reporting
rules were unchanged. The original plan SHA-256 remains
8beba7b0478488559c328a4229bcb189115a58a25d6c0cb739d11cc40b212eb3.

The user also authorized GPU 0 after the unrelated 384-task supplementary
evaluation released it. The scheduler and future evaluation queue now allow
only GPUs 0, 1, and 4; GPUs 2, 3, 5, 6, and 7 remain forbidden. Existing
training processes are not interrupted. On control-process takeover, the
running state allowlist is migrated from ['1', '4'] to ['0', '1', '4']; the
registered run_plan.json is preserved and not rewritten. GPU 0 was verified by
nvidia-smi before admission; a stale accounting PID was observed but was not
ours and was not touched.

The control restart was performed at 2026-11-23T11:20:56+08:00. Only workflow
PID 107948 (identity 839319228) and supervisor PID 107949 (identity 839319233)
received SIGTERM. Training PID 902895 (V2_wide_angvel, seed 104, GPU 1,
identity 843224243) and PID 926731 (V3_wide_angvel_kappa, seed 104, GPU 4,
identity 843357481) were checked before and after the restart and received no
signal. Replacement workflow PID 977534 and supervisor PID 977536 adopted the
same training identities. At takeover, 20 runs were complete, two were
running, and two remained pending; no Stage 1 checkpoint had been evaluated.

GPU 0 was healthy at the authorization check, but the first post-takeover
resource samples showed a non-method_v2 PID 929204 and utilization above the
30% admission threshold. The scheduler therefore correctly left GPU 0 idle
until it is available; it does not kill or suspend that unrelated process.

- 2026-11-23T11:20:56+08:00 [stage 1]: User-authorized GPU 0 admission migrated running state.allowed_gpus from ['1', '4'] to ['0', '1', '4']; registered run_plan remains unchanged.

## 2026-11-24T10:27:30+08:00 - User-authorized GPU 2/3/4 migration

The user withdrew GPU 0/1 from new dispatch because unrelated workloads occupy
them, and authorized GPUs 2/3/4 instead. GPU 5/6/7 remain forbidden. During
maintenance an operator PAUSE file blocks new launches only. Existing training
continues. At this live checkpoint, Stage 2 has 27 completed runs and retains
V3 seed 210 on GPU 0 (PID 3174160, identity 851292417) and C0 seed 210 on GPU 1
(PID 3237508, identity 851608838). This differs from the earlier GPU 0/4
snapshot: both currently live training processes must be preserved. Prior
host-query approval delays left the old controller active; this migration is
recorded at its actual execution time, not backdated to the request.

The new dispatcher permits only GPU 3 while a retained GPU 0 job is active;
GPU 2/3/4 become candidates once GPU 0 exits. GPU 1 receives no new work, and
its existing run also finishes naturally. Running and interrupted-launch jobs
across both stage states count toward the hard limit of three training tasks
and three occupied cards, with one task per card. These guards apply both in
the queue loop and immediately before launch. Monitoring includes retained
GPU 0/1 identities without authorizing new work on them. Future evaluation
dispatch also uses GPU 2/3/4 and a three-task cap.

The old calibrated free-memory floor of 16384 MiB would reject GPU 2 despite
the user reporting about 13 GiB free. With the observed experiment peak of
4184 MiB, calibrated admission now requires strictly more than
max(8192 MiB, observed peak + 2048 MiB). Uncalibrated admission remains 20480
MiB; utilization and the 10 GiB /data reserve gates remain unchanged. This is
a resource-admission change only, with no training configuration change.

Only verified workflow/supervisor control PIDs will be restarted. Earlier
implementation files and manifest are preserved under
`_revisions/20261124_gpu234_migration/`. No registered document, run plan,
training source, checkpoint, or evaluation result is modified. Stage 2
evaluation results are not inspected during this operation.

Verification: all 42 CPU tests passed in the unitree_rl environment. The
default shell Python lacked torch; that test-discovery attempt did not execute
evaluation tests, and the complete suite was rerun in the project environment.
Stage 2 registration, the full implementation manifest, and frozen source
verification passed before restart. New supervisor SHA-256:
4a8294671d041dc9c3e8079003a8657c8a2f04aac198a98f063ff767aa214ef0.

The host-side control operation executed at 12:31 on 2026-11-24 after its
approval wait. During the wait, the maintenance PAUSE prevented new launches;
GPU 0 PID 3174160 completed naturally at 10:35:00 and GPU 1 PID 3237508
completed naturally at 10:56:39. Consequently no training PID needed adoption
when the controllers were replaced. At 12:31:34, GPU 2 started P0_default
seed 210, PID 3517530, attempt 1. GPU 3/4 were no longer idle: resource
samples showed unrelated compute processes and utilization near 100%, so
the unchanged utilization admission gate deferred those cards. They remain
authorized for subsequent dispatch when available. /data had about 60.7 GiB
free. Only the two recorded controller PIDs were signalled; no training or
unrelated process received any signal.

- 2026-11-24T12:31:31+08:00 [stage 2]: User-authorized dispatch GPU migration ['0', '1', '4'] -> ['2', '3', '4']; retained processes unchanged: []. Maximum 3 concurrent training jobs/GPUs across stages; while GPU 0 is active, only GPU 3 may receive new work. Registered plans unchanged.

- 2026-11-24T12:32:02.212811+08:00: GPU 2/3/4 controller takeover completed. Stopped controls [977534, 1382352]; replacement workflow 3517481, supervisor 3517485. Retained training checks: {}. Audit: `_revisions/20261124_gpu234_migration/execution_1795494691297014518/restart_audit.json`. No training process was signalled.

## 2026-11-24T12:35:07+08:00 - User-authorized fourth GPU

The user expanded dispatch authorization to GPU 2/3/4/5, at most four training
jobs and four occupied cards, one job per card. This supersedes the prior
three-card capacity and the temporary GPU-0-dependent GPU-3-only dispatch
restriction. Any retained GPU 0 training counts against the four-job cap and
finishes naturally; GPU 0 receives no new work afterwards. GPU 1/6/7 receive
no new work. Future evaluation dispatch follows the same four-card list/cap.

The current Stage 2 state records the user-mentioned GPU 0 V3 seed 201 as
already completed at 2026-11-23T18:25:22+08:00. At inspection, the active run
is P0 seed 210 on GPU 2, PID 3517530, identity 852646645. The host-side
takeover will re-read current state and preserve every live training identity;
it does not assume an old user or agent process snapshot is current.

The previous GPU 2/3/4 controller restart had already completed before this
new instruction arrived. This update therefore performs one additional
workflow/supervisor restart to install the combined latest policy. Only those
two individually verified control PIDs receive signals. The maintenance PAUSE
is created inside the host-side operation, so an approval wait alone does not
pause dispatch. Resource admission, /data reserve, training code/configuration,
registered documents, and registered run plans remain unchanged. Earlier
implementation files and manifest are preserved in
`_revisions/20261124_gpu2345_migration/`. No Stage 2 evaluation results are read.

- 2026-11-24T12:35:19+08:00 [stage 2]: Paused new launches after monitoring/validation error: AssertionError: Implementation changed: eval_queue.py

- 2026-11-24T15:30:43+08:00 [stage 2]: User-authorized dispatch GPU migration ['2', '3', '4'] -> ['2', '3', '4', '5']; retained processes unchanged: [{'order': 32, 'gpu': '4', 'pid': 3696108, 'process_identity': '853185773'}, {'order': 33, 'gpu': '2', 'pid': 3812845, 'process_identity': '853466010'}]. Maximum 4 concurrent training jobs/GPUs across stages, including any retained GPU 0 training until natural completion. No new GPU 0/1/6/7 work. Registered plans unchanged.

- 2026-11-24T15:30:47.008697+08:00: GPU 2/3/4/5 controller takeover completed with a four-task/four-card cap. Stopped controls [3517481, 3517485]; replacement workflow 3906025, supervisor 3906037. Retained training: {'3696108': 'same_process_identity', '3812845': 'same_process_identity'}. Audit: `_revisions/20261124_gpu2345_migration/execution_1795505439159781680/restart_audit.json`. No training process was signalled.

- 2026-11-24T21:03:27+08:00 [stage 2]: User-authorized dispatch GPU migration ['2', '3', '4', '5'] -> ['0', '1', '2', '5']; retained processes unchanged: [{'order': 38, 'gpu': '3', 'pid': 48673, 'process_identity': '854433325'}]. Maximum 4 concurrent training jobs/GPUs across stages, including the retained GPU 3 training until natural completion. New work is limited to GPU 0/1/2/5; GPU 3 drains and GPU 4/6/7 are forbidden. Registered plans unchanged.

- 2026-11-24T21:03:30.767481+08:00: User-authorized GPU migration installed: new dispatch GPUs 0/1/2/5, cap 4. Retained GPU3 training was preserved; only controls [3906025, 3906037] were signalled. Replacement workflow 410171, supervisor 410173. Audit: `_revisions/20261124_gpu0125_migration/execution_1795525406942418286/restart_audit.json`; no training or foreign process was signalled.

