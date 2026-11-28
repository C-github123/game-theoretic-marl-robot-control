# Frozen evaluator and statistics

The reported experiments share one evaluator and one set of statistics functions. Both were frozen before the
selection stage. On the server they live in the directory of the evaluation campaign in which they were frozen
(`runs/unified_retrain/_confirm_lowfric_v1/`), and the analysis plans refer to them by that name
(`confirm_lowfric_v1` evaluator, `confirm_lowfric_v1` analysis implementation).

- `eval_snapshot_scripts/`: the frozen evaluation scripts. `EVAL_SOURCE_MANIFEST.json` lists the SHA-256 digests of
  the evaluator source. The later evaluators (`../method_v2/evaluate.py`, `../paper_v3/evaluate_*.py`) load these
  scripts unchanged and check the digests before every run.
- `registered_statistics.py`: the statistics functions (two-sided Monte Carlo permutation test with
  `p = (b + 1) / (B + 1)`, Welch 95% interval, Hedges g with the exact small-sample correction, Holm adjustment for
  two tests). The analysis scripts import these functions from the server module. `../../analysis/stats_local.py`
  re-implements them, and `../../analysis/verify_claims.py` checks that the re-implementation reproduces the
  permutation counts printed in the reports.
