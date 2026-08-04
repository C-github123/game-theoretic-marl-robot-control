# Paper result files

## Robustness

`robustness/robustness_eval.csv` is the canonical raw table: 18 evaluations formed by three
scenarios, two methods and three training seeds. `scripts/summarize_robustness.py` regenerates the
compact raw table and the two summary files consumed by `scripts/plot_robustness_final_main.py`.

The historical launchers that produced this table omitted explicit allocation CLI flags. This
does not affect checkpoint actions or action-derived metrics, but the paper-final parameter
provenance of the reward-derived `role_gap_std` rows is uncertain. The release evaluation launcher
uses explicit paper-final flags for new runs; see `docs/REPRODUCIBILITY_NOTES.md`.

The checked-in PDF/PNG files are the final three-seed figure candidates found in the experiment
tree. Formal Figure 2 numbering could not be verified because the paper's master LaTeX source was
not present.

## Nominal

The files in `nominal/` are sanitized copies of retained provenance summaries. Their local absolute
paths have been replaced with repository-relative run paths. Their T90 fields are unresolved, and
the stored reward-ratio field includes a known seed-pairing error. See
`docs/REPRODUCIBILITY_NOTES.md` before using them.
