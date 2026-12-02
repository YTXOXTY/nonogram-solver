# Nonogram solver

[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/YTXOXTY/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/YTXOXTY/nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

A nonogram solver for the [make.fun bounty](https://make.fun/bounty/nonogram-solver-01-run-20261202): one program answers 10 nonogram instances in a single run.

## How it works

- Exact line solving by dynamic programming (forward/backward tables), memoized so identical lines are solved once.
- Propagation to a fixed point with dirty-line tracking.
- Full cell probing: try each unknown cell both ways; contradictions force values, agreed cells are kept.
- Depth-first search branching on the whole line with the fewest consistent placements (enumerated when the count is small), falling back to a single cell of that line.
- Fair-share budget allocation: each puzzle may spend at most the remaining work budget divided by the puzzles still to go, so no two hard puzzles can starve the rest of the set.
- Deterministic: fixed orders and tie-breaks, work counted in line solves (global budget 1.2M), no clock reads, no randomness. Unsolved instances fall back to a well-formed propagated grid, so every answer is always in the stated format.

## Run

```sh
node main.ts
```

Reads `/input/<id>/puzzle.txt`, writes `/output/<id>/solution.txt` (`#` filled, `.` empty, one line per row). `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR` override the paths for local testing.

## Practice results

600,000 / 1,000,000 on the practice set (6 of 10 instances solved; the house baseline scores 200,000). On a freshly drawn set from the kit's generator it scores 800,000 where the previous version scored 600,000. A full run takes about 20 seconds, inside the 60-second wall budget, and two runs produce byte-identical output.
