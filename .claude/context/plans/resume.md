# RM-8: resume scans

Goal: a run that was interrupted, or had failed points, is run again and calculates only what is
missing. Started from the author's request: "failed or non finished calculations to resume".

## Subtasks

1. Reader of parts in `cc_dataset` (`open_part`, `PartReader`: header, batches as written, `is_finished`) — done.
2. Mark of the end of a point in the parts, written by `DependenceCalc`, read by Python (open question) — open.
3. The points already calculated, from the parts of a dataset with the same input; matching a grid point to
   them — open.
4. `DependenceCalc::run` skips these points, option of the CLI — open.
5. Merging a dataset into one Parquet file (from the original idea, independent) — idea.

## Decisions

- The same calculation: `input` in the header equal except for `save_filepath`, `grid`, `parallelism` and the
  inputs overridden by the grid (as `_IGNORED_INPUTS` and `_join` in Python). A different `code_version` is accepted with a warning.
- Points are compared by value with a relative tolerance of 1e-10, as in Python, so a changed grid reuses common points.
- Points with `error` are always calculated again; the Python reader already prefers the successful rows.
- Option `--resume`, not allowed together with `--replace`.
- Results already calculated must not be lost by an interruption, so rows are written one by one and not collected per point.

## Open question

A point with several rows (bound states) in an unfinished part: the rows of threads are interleaved, so nothing tells
whether a point is complete. Proposal: a column that marks the end of a point. After the last result, a closing row with the
parameters and without results is written; a point where nothing was found has only this row. The readers drop the closing rows of points
with results. Files without the column: complete if finished, otherwise only calculations with one row per point can be used.
A resumed run calculates an incomplete point from its start. Continuing a search after the states already saved would be a
separate step in the bound-state calculations.

## Constraints

- The share of a worker is taken from the full grid by index first, then its finished points are skipped. In the other
  order, workers that start at different times see different sets of finished points, and points would be lost or repeated.
- Nothing is appended to an old part: a resumed run writes a new one.
