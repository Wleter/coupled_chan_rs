# RM-8: resume scans

Goal: a run that was interrupted, or had failed points, is run again and calculates only what is
missing. Started from the author's request: "failed or non finished calculations to resume".

## Subtasks

1. Reader of parts in `cc_dataset` (`open_part`, `PartReader`: header, batches as written, `is_finished`) — done.
2. The points already calculated, from the parts of a dataset with the same input (`cc_calculations::resume`), skipped
   by `DependenceCalc::run`; option `--resume` — done.
3. Merging a dataset into one Parquet file (from the original idea, independent) — idea.

## Decisions

- A point is skipped if it has at least one row without `error`: the simplest rule, chosen by the author over a mark of
  the end of each point. A point with several results (bound states) that failed or was interrupted after some of them
  therefore stays incomplete; to complete it, calculate it again without `--resume`.
- The same calculation: `input` in the header equal except for `save_filepath`, `grid`, `parallelism`. A different
  `code_version` is accepted with a warning.
- Points are compared by value with a relative tolerance of 1e-10, as in Python, so a changed grid of the same parameters reuses common points.
- Option `--resume`, not allowed together with `--replace`.
- Rows are written one by one, not collected per point, so that nothing calculated is lost.

## Constraints

- The share of a worker is taken from the full grid by index first, then its finished points are skipped. In the other
  order, workers that start at different times see different sets of finished points, and points would be lost or repeated.
- Nothing is appended to an old part: a resumed run writes a new one.
