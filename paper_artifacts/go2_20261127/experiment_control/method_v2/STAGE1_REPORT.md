# Method V2 Stage 1 Report

Exploratory tuning only, n=4 training seeds per variant (101-104). No significance tests or inferential claims.

Selected variant: V3_wide_angvel_kappa

Tracking eligibility: mean nominal velocity_tracking_error <= 1.15 times C0. Score is the seed mean of low-friction falls/100ep plus push_x1.5 falls/100ep; strict improvement over C0 is required.

STAGE1_PLAN_v2 SHA-256: `45bf243bf776e1ffceb55977c371013be9dcab4a1b2aa504ba98e19ce296bfa3`

## Mean and Sample SD

| Variant | Low friction | Push x1.5 | Sum score | Nominal tracking (m/s) | Tracking eligible | Strict improvement |
| --- | --- | --- | --- | --- | --- | --- |
| P0_default | 22.8705 +/- 21.1428 | 52.2825 +/- 35.4343 | 75.153 +/- 48.3317 | 0.0309183 +/- 0.00293186 | True | True |
| V1_wide | 13.5363 +/- 13.4942 | 60.2268 +/- 38.9695 | 73.7631 +/- 46.6804 | 0.0352123 +/- 0.00367025 | True | True |
| V2_wide_angvel | 7.93646 +/- 8.45785 | 73.489 +/- 16.6646 | 81.4254 +/- 21.1945 | 0.0378953 +/- 0.00326803 | True | True |
| V3_wide_angvel_kappa | 5.3916 +/- 5.33722 | 29.1459 +/- 38.9859 | 34.5375 +/- 44.2676 | 0.0311995 +/- 0.00288022 | True | True |
| V4_wide_angvel_scale | 9.98314 +/- 9.06764 | 26.6888 +/- 37.7576 | 36.672 +/- 31.3829 | 0.031707 +/- 0.00267505 | True | True |
| C0_cooperative | 32.9888 +/- 14.1182 | 56.08 +/- 38.0111 | 89.0689 +/- 32.9104 | 0.0363195 +/- 0.00326748 | reference | reference |

## Per-Seed Raw Values

| Variant | Seed | Low friction falls / episodes | Low friction falls/100ep | Push x1.5 falls / episodes | Push x1.5 falls/100ep | Sum score | Nominal falls / episodes | Nominal falls/100ep | Nominal tracking (m/s) |
| --- | ---: | --- | ---: | --- | ---: | ---: | --- | ---: | ---: |
| C0_cooperative | 101 | 299 / 811 | 36.868064 | 1694 / 2206 | 76.790571 | 113.65864 | 0 / 512 | 0 | 0.040106784 |
| C0_cooperative | 102 | 273 / 785 | 34.77707 | 2330 / 2842 | 81.984518 | 116.76159 | 0 / 512 | 0 | 0.032463244 |
| C0_cooperative | 103 | 79 / 591 | 13.367174 | 974 / 1486 | 65.545087 | 78.912262 | 0 / 512 | 0 | 0.037539852 |
| C0_cooperative | 104 | 453 / 965 | 46.943005 | 0 / 512 | 0 | 46.943005 | 0 / 512 | 0 | 0.035168093 |
| P0_default | 101 | 55 / 567 | 9.7001764 | 0 / 512 | 0 | 9.7001764 | 0 / 512 | 0 | 0.035023643 |
| P0_default | 102 | 59 / 571 | 10.33275 | 842 / 1354 | 62.186115 | 72.518865 | 0 / 512 | 0 | 0.02979558 |
| P0_default | 103 | 107 / 619 | 17.285945 | 1793 / 2305 | 77.787419 | 95.073364 | 0 / 512 | 0 | 0.028157124 |
| P0_default | 104 | 605 / 1117 | 54.162936 | 1148 / 1660 | 69.156627 | 123.31956 | 0 / 512 | 0 | 0.0306969 |
| V1_wide | 101 | 37 / 549 | 6.7395264 | 12 / 524 | 2.2900763 | 9.0296027 | 0 / 512 | 0 | 0.036831134 |
| V1_wide | 102 | 261 / 773 | 33.764554 | 3299 / 3809 | 86.610659 | 120.37521 | 0 / 512 | 0 | 0.038658521 |
| V1_wide | 103 | 34 / 546 | 6.2271062 | 1486 / 1998 | 74.374374 | 80.601481 | 0 / 512 | 0 | 0.030121665 |
| V1_wide | 104 | 41 / 553 | 7.4141049 | 1777 / 2289 | 77.632154 | 85.046259 | 0 / 512 | 0 | 0.035237972 |
| V2_wide_angvel | 101 | 8 / 520 | 1.5384615 | 1094 / 1606 | 68.119552 | 69.658013 | 0 / 512 | 0 | 0.034732464 |
| V2_wide_angvel | 102 | 23 / 535 | 4.2990654 | 4499 / 5011 | 89.782479 | 94.081544 | 0 / 512 | 0 | 0.036694588 |
| V2_wide_angvel | 103 | 131 / 643 | 20.37325 | 2592 / 3104 | 83.505155 | 103.87841 | 0 / 512 | 0 | 0.042430212 |
| V2_wide_angvel | 104 | 30 / 542 | 5.5350554 | 567 / 1079 | 52.548656 | 58.083712 | 0 / 512 | 0 | 0.037723876 |
| V3_wide_angvel_kappa | 101 | 9 / 521 | 1.7274472 | 0 / 512 | 0 | 1.7274472 | 0 / 512 | 0 | 0.03484116 |
| V3_wide_angvel_kappa | 102 | 39 / 551 | 7.0780399 | 266 / 778 | 34.190231 | 41.268271 | 0 / 512 | 0 | 0.028121541 |
| V3_wide_angvel_kappa | 103 | 71 / 583 | 12.178388 | 2396 / 2908 | 82.393398 | 94.571785 | 0 / 512 | 0 | 0.029919461 |
| V3_wide_angvel_kappa | 104 | 3 / 515 | 0.58252427 | 0 / 512 | 0 | 0.58252427 | 0 / 512 | 0 | 0.0319157 |
| V4_wide_angvel_scale | 101 | 12 / 524 | 2.2900763 | 178 / 690 | 25.797101 | 28.087178 | 0 / 512 | 0 | 0.031185914 |
| V4_wide_angvel_scale | 102 | 85 / 597 | 14.237856 | 3 / 515 | 0.58252427 | 14.82038 | 0 / 512 | 0 | 0.031750365 |
| V4_wide_angvel_scale | 103 | 14 / 526 | 2.661597 | 2097 / 2609 | 80.375623 | 83.03722 | 0 / 512 | 0 | 0.028699353 |
| V4_wide_angvel_scale | 104 | 134 / 646 | 20.743034 | 0 / 512 | 0 | 20.743034 | 0 / 512 | 0 | 0.03519245 |

## Training q_t diagnostics

Deterministic training samples: all 4096 environments every 100 environment steps. These measurements are descriptive. C0 may compute a latent q_t but applies zero stance/swing q contributions.

| Variant | Seed | q_t mean abs | q_t SD | q_t p01 / p50 / p99 | clip fraction | strict clip fraction | expected scale ratio | observed ratio min / max |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| C0_cooperative | 101 | 0.000551297 | 0.00133742 | -0.00836544 / 0.000212416 / 0.00109375 | 0 | 0 | 1 | 1 / 1 |
| C0_cooperative | 102 | 0.000565159 | 0.00135081 | -0.00850005 / 0.000211148 / 0.00113451 | 0 | 0 | 1 | 1 / 1 |
| C0_cooperative | 103 | 0.000550997 | 0.00134302 | -0.00847058 / 0.000208027 / 0.00110374 | 0 | 0 | 1 | 1 / 1 |
| C0_cooperative | 104 | 0.000553598 | 0.0013428 | -0.00848464 / 0.00020133 / 0.00112625 | 0 | 0 | 1 | 1 / 1 |
| P0_default | 101 | 0.00060117 | 0.00144295 | -0.00926352 / 0.000253845 / 0.00113405 | 0 | 0 | 1 | 1 / 1 |
| P0_default | 102 | 0.00061784 | 0.00148041 | -0.00944108 / 0.000274027 / 0.00111846 | 0 | 0 | 1 | 1 / 1 |
| P0_default | 103 | 0.000607591 | 0.00146405 | -0.00933119 / 0.000266494 / 0.00111973 | 0 | 0 | 1 | 1 / 1 |
| P0_default | 104 | 0.00061021 | 0.00147092 | -0.00942516 / 0.000257575 / 0.00113673 | 0 | 0 | 1 | 1 / 1 |
| V1_wide | 101 | 0.000601219 | 0.00145726 | -0.00929536 / 0.000263283 / 0.00109438 | 0 | 0 | 1 | 1 / 1 |
| V1_wide | 102 | 0.000619007 | 0.00150062 | -0.00953544 / 0.000296167 / 0.00105436 | 0 | 0 | 1 | 1 / 1 |
| V1_wide | 103 | 0.000612897 | 0.00147779 | -0.0094109 / 0.000268019 / 0.00111171 | 0 | 0 | 1 | 1 / 1 |
| V1_wide | 104 | 0.000617355 | 0.00149764 | -0.00959043 / 0.000284038 / 0.00107199 | 0 | 0 | 1 | 1 / 1 |
| V2_wide_angvel | 101 | 0.000604718 | 0.00144239 | -0.00923008 / 0.000249412 / 0.00114505 | 0 | 0 | 1 | 1 / 1 |
| V2_wide_angvel | 102 | 0.000616033 | 0.00148448 | -0.00947129 / 0.000278392 / 0.0010894 | 0 | 0 | 1 | 1 / 1 |
| V2_wide_angvel | 103 | 0.000617793 | 0.00147996 | -0.00941456 / 0.000267246 / 0.00111447 | 0 | 0 | 1 | 1 / 1 |
| V2_wide_angvel | 104 | 0.000609503 | 0.00146853 | -0.00941618 / 0.000262625 / 0.00111748 | 0 | 0 | 1 | 1 / 1 |
| V3_wide_angvel_kappa | 101 | 0.000773258 | 0.0016514 | -0.00971248 / 0.000301154 / 0.00151088 | 0 | 0 | 1 | 1 / 1 |
| V3_wide_angvel_kappa | 102 | 0.000784319 | 0.00165974 | -0.00964391 / 0.000312185 / 0.00154182 | 0 | 0 | 1 | 1 / 1 |
| V3_wide_angvel_kappa | 103 | 0.000784513 | 0.00167152 | -0.0096467 / 0.000307675 / 0.00153841 | 0 | 0 | 1 | 1 / 1 |
| V3_wide_angvel_kappa | 104 | 0.000782735 | 0.00168211 | -0.00971375 / 0.000311662 / 0.00151842 | 0 | 0 | 1 | 1 / 1 |
| V4_wide_angvel_scale | 101 | 0.00210491 | 0.00431335 | -0.03 / 0.000919178 / 0.00423914 | 0.0123298 | 0.0123298 | 4 | 4 / 4 |
| V4_wide_angvel_scale | 102 | 0.0021187 | 0.00433557 | -0.03 / 0.000946753 / 0.00422762 | 0.0127051 | 0.0127048 | 4 | 4 / 4 |
| V4_wide_angvel_scale | 103 | 0.00211084 | 0.00429393 | -0.03 / 0.000927794 / 0.00426063 | 0.0121528 | 0.0121528 | 4 | 4 / 4 |
| V4_wide_angvel_scale | 104 | 0.00213831 | 0.00435742 | -0.03 / 0.000953156 / 0.0042787 | 0.0127838 | 0.0127835 | 4 | 4 / 4 |

V4 preclip amplification by 4: verified from observed schedule scales.
Actual q_t distributions may differ across learned trajectories; observed amplification refers to the multiplier on the same raw q signal.

The preceding table pools all training phases. The following table separates warmup (alpha=0), ramp (0<alpha<1), and full schedule (alpha=1). Phase statistics are aggregated from the logged deterministic samples; no training steps or seeds are excluded.

| Variant | Seed | Phase | Count | q_t mean abs | q_t SD | clip fraction |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| C0_cooperative | 101 | warmup | 77824 | 0 | 0 | 0 |
| C0_cooperative | 101 | ramp | 57344 | 0.000411182 | 0.00036538 | 0 |
| C0_cooperative | 101 | full | 2813952 | 0.000569399 | 0.00136739 | 0 |
| C0_cooperative | 102 | warmup | 77824 | 0 | 0 | 0 |
| C0_cooperative | 102 | ramp | 57344 | 0.000454058 | 0.000382865 | 0 |
| C0_cooperative | 102 | full | 2813952 | 0.000583053 | 0.0013808 | 0 |
| C0_cooperative | 103 | warmup | 77824 | 0 | 0 | 0 |
| C0_cooperative | 103 | ramp | 57344 | 0.000429126 | 0.000359625 | 0 |
| C0_cooperative | 103 | full | 2813952 | 0.000568719 | 0.00137304 | 0 |
| C0_cooperative | 104 | warmup | 77824 | 0 | 0 | 0 |
| C0_cooperative | 104 | ramp | 57344 | 0.000409286 | 0.000446459 | 0 |
| C0_cooperative | 104 | full | 2813952 | 0.000571849 | 0.00137258 | 0 |
| P0_default | 101 | warmup | 77824 | 0 | 0 | 0 |
| P0_default | 101 | ramp | 57344 | 0.000422665 | 0.000358894 | 0 |
| P0_default | 101 | full | 2813952 | 0.000621434 | 0.00147556 | 0 |
| P0_default | 102 | warmup | 77824 | 0 | 0 | 0 |
| P0_default | 102 | ramp | 57344 | 0.000474577 | 0.000383464 | 0 |
| P0_default | 102 | full | 2813952 | 0.000637847 | 0.00151358 | 0 |
| P0_default | 103 | warmup | 77824 | 0 | 0 | 0 |
| P0_default | 103 | ramp | 57344 | 0.000422528 | 0.000352404 | 0 |
| P0_default | 103 | full | 2813952 | 0.000628166 | 0.00149722 | 0 |
| P0_default | 104 | warmup | 77824 | 0 | 0 | 0 |
| P0_default | 104 | ramp | 57344 | 0.000415994 | 0.000445622 | 0 |
| P0_default | 104 | full | 2813952 | 0.000631045 | 0.00150393 | 0 |
| V1_wide | 101 | warmup | 77824 | 0 | 0 | 0 |
| V1_wide | 101 | ramp | 57344 | 0.000438432 | 0.000371895 | 0 |
| V1_wide | 101 | full | 2813952 | 0.000621164 | 0.00149011 | 0 |
| V1_wide | 102 | warmup | 77824 | 0 | 0 | 0 |
| V1_wide | 102 | ramp | 57344 | 0.000463306 | 0.000378831 | 0 |
| V1_wide | 102 | full | 2813952 | 0.000639299 | 0.00153442 | 0 |
| V1_wide | 103 | warmup | 77824 | 0 | 0 | 0 |
| V1_wide | 103 | ramp | 57344 | 0.0004214 | 0.000350722 | 0 |
| V1_wide | 103 | full | 2813952 | 0.00063375 | 0.00151131 | 0 |
| V1_wide | 104 | warmup | 77824 | 0 | 0 | 0 |
| V1_wide | 104 | ramp | 57344 | 0.000411951 | 0.000443208 | 0 |
| V1_wide | 104 | full | 2813952 | 0.000638615 | 0.00153134 | 0 |
| V2_wide_angvel | 101 | warmup | 77824 | 0 | 0 | 0 |
| V2_wide_angvel | 101 | ramp | 57344 | 0.000438652 | 0.000370236 | 0 |
| V2_wide_angvel | 101 | full | 2813952 | 0.000624827 | 0.00147486 | 0 |
| V2_wide_angvel | 102 | warmup | 77824 | 0 | 0 | 0 |
| V2_wide_angvel | 102 | ramp | 57344 | 0.000472871 | 0.000394824 | 0 |
| V2_wide_angvel | 102 | full | 2813952 | 0.000635988 | 0.00151773 | 0 |
| V2_wide_angvel | 103 | warmup | 77824 | 0 | 0 | 0 |
| V2_wide_angvel | 103 | ramp | 57344 | 0.000431668 | 0.000347463 | 0 |
| V2_wide_angvel | 103 | full | 2813952 | 0.000638672 | 0.00151346 | 0 |
| V2_wide_angvel | 104 | warmup | 77824 | 0 | 0 | 0 |
| V2_wide_angvel | 104 | ramp | 57344 | 0.000414846 | 0.000457081 | 0 |
| V2_wide_angvel | 104 | full | 2813952 | 0.000630327 | 0.00150144 | 0 |
| V3_wide_angvel_kappa | 101 | warmup | 77824 | 0 | 0 | 0 |
| V3_wide_angvel_kappa | 101 | ramp | 57344 | 0.000377917 | 0.00041667 | 0 |
| V3_wide_angvel_kappa | 101 | full | 2813952 | 0.0008027 | 0.00168915 | 0 |
| V3_wide_angvel_kappa | 102 | warmup | 77824 | 0 | 0 | 0 |
| V3_wide_angvel_kappa | 102 | ramp | 57344 | 0.000419111 | 0.000430842 | 0 |
| V3_wide_angvel_kappa | 102 | full | 2813952 | 0.000813453 | 0.00169747 | 0 |
| V3_wide_angvel_kappa | 103 | warmup | 77824 | 0 | 0 | 0 |
| V3_wide_angvel_kappa | 103 | ramp | 57344 | 0.000347723 | 0.000377163 | 0 |
| V3_wide_angvel_kappa | 103 | full | 2813952 | 0.00081511 | 0.00171001 | 0 |
| V3_wide_angvel_kappa | 104 | warmup | 77824 | 0 | 0 | 0 |
| V3_wide_angvel_kappa | 104 | ramp | 57344 | 0.000345868 | 0.000455696 | 0 |
| V3_wide_angvel_kappa | 104 | full | 2813952 | 0.000813285 | 0.00172058 | 0 |
| V4_wide_angvel_scale | 101 | warmup | 77824 | 0 | 0 | 0 |
| V4_wide_angvel_scale | 101 | ramp | 57344 | 0.00192706 | 0.00156647 | 0 |
| V4_wide_angvel_scale | 101 | full | 2813952 | 0.00216675 | 0.0044056 | 0.012922 |
| V4_wide_angvel_scale | 102 | warmup | 77824 | 0 | 0 | 0 |
| V4_wide_angvel_scale | 102 | ramp | 57344 | 0.00187235 | 0.00154079 | 0 |
| V4_wide_angvel_scale | 102 | full | 2813952 | 0.00218232 | 0.00442905 | 0.0133154 |
| V4_wide_angvel_scale | 103 | warmup | 77824 | 0 | 0 | 0 |
| V4_wide_angvel_scale | 103 | ramp | 57344 | 0.00172992 | 0.00141505 | 0 |
| V4_wide_angvel_scale | 103 | full | 2813952 | 0.00217698 | 0.00438786 | 0.0127365 |
| V4_wide_angvel_scale | 104 | warmup | 77824 | 0 | 0 | 0 |
| V4_wide_angvel_scale | 104 | ramp | 57344 | 0.00174831 | 0.00183094 | 0 |
| V4_wide_angvel_scale | 104 | full | 2813952 | 0.0022054 | 0.00445053 | 0.0133979 |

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

