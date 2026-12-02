// Nonogram solver: exact line solving by DP, propagation to a fixed point,
// full cell probing, then depth-first search that branches on a single cell
// (first unknown cell of the line with the fewest unknown cells).
//
// Deterministic: fixed orders and tie-breaks everywhere, work counted in
// line solves, no clock reads, no randomness, no environment reads beyond
// the input/output directories the kit's own starter uses.
//
// puzzle.txt: "<width> <height>", then one line of block lengths per row,
// then per column ("0" for an empty line). solution.txt: one line per row,
// '#' filled, '.' empty. One run answers all 10 instances in /input,
// writing /output/<id>/solution.txt.
//
// Local run on the practice set:
//   mkdir -p out && MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Work budget, counted in line solves over the whole set. The wall is 60 s
// on 1 CPU; the numbers below are calibrated on the practice set and two
// fresh drawn sets (see the debug log) to keep a full run well inside it on
// a slower grader machine. Small/medium instances need ~85k work together;
// each large one gets up to 300k, so a hopeless one cannot starve the rest.
const GLOBAL_WORK_BUDGET = 800000;
const PER_PUZZLE_WORK_BUDGET = 200000;
// Probe (try every unknown cell both ways) at DFS nodes up to this depth;
// deeper nodes use plain line solving.
const PROBE_DEPTH = 1000000;

let workSpent = 0;
let nodesVisited = 0;
let probesRun = 0;

function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

/**
 * Exact line solver. `line` holds UNKNOWN/FILLED/EMPTY per cell, `clue` the
 * block lengths. Writes every cell all consistent arrangements agree on into
 * `out` (cells that may vary stay UNKNOWN) and returns true, or false when no
 * arrangement fits the known cells. Uses forward/backward DP tables:
 * fwd[j][i] = blocks 0..j-1 fit in [0, i); bwd[j][i] = blocks j..k-1 fit in
 * [i, L). Scratch buffers are reused across calls.
 */
class LineSolver {
  constructor(maxLen) {
    this.L = 0;
    this.k = 0;
    this.fwd = new Uint8Array(0);
    this.bwd = new Uint8Array(0);
    this.emptyBefore = new Int32Array(maxLen + 1);
    this.filledBefore = new Int32Array(maxLen + 1);
    this.canEmpty = new Uint8Array(maxLen);
    this.fillMark = new Int32Array(maxLen + 1);
    // Memo of solved lines: probing re-solves the same line contents
    // thousands of times, so a hit skips the whole DP. Keyed by the line's
    // identity (its row/column index, which fixes its clue) plus its cells;
    // a solve is a pure function of those, so hits are exact. Cleared when
    // it grows past its cap, to bound memory.
    this.cache = new Map();
  }

  // Build the DP tables for `line`/`clue`; returns false when inconsistent.
  build(line, clue) {
    const L = line.length;
    const k = clue.length;
    this.L = L;
    this.k = k;
    const W1 = L + 1;
    const W2 = L + 2;
    if (this.fwd.length < (k + 1) * W1) this.fwd = new Uint8Array((k + 1) * W1);
    if (this.bwd.length < (k + 1) * W2) this.bwd = new Uint8Array((k + 1) * W2);
    const { emptyBefore, filledBefore } = this;
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    }
    const { fwd, bwd } = this;
    // The tables are reused across calls: zero the ranges this call uses, so
    // entries no recurrence writes (fwd[j][0], bwd[j][L]) read as false.
    fwd.fill(0, 0, (k + 1) * W1);
    bwd.fill(0, 0, (k + 1) * W2);
    // Prefix sums, inlined below as emptyBefore[b]-emptyBefore[a]===0 (no
    // EMPTY in [a,b)) and filledBefore[b]-filledBefore[a]===0 (no FILLED).
    for (let i = 0; i <= L; i++) fwd[i] = filledBefore[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      for (let i = 1; i <= L; i++) {
        let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== FILLED;
        const s = i - len;
        if (!ok && s >= 0 && emptyBefore[i] - emptyBefore[s] === 0) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W1 + s - 1] === 1;
        }
        fwd[j * W1 + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = filledBefore[L] - filledBefore[i] === 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && emptyBefore[e] - emptyBefore[i] === 0) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        }
        bwd[j * W2 + i] = ok ? 1 : 0;
      }
    }
    return true;
  }

  // `id` identifies the line (its row/column index, which fixes its clue)
  // for the memo. A cache hit still counts as work: it bounds wall time.
  solveLine(line, clue, out, id) {
    workSpent++;
    const key = id + ':' + String.fromCharCode(...line);
    const hit = this.cache.get(key);
    if (hit !== undefined) {
      if (!hit) return false;
      out.set(hit);
      return true;
    }
    if (!this.build(line, clue)) {
      if (this.cache.size > 200000) this.cache.clear();
      this.cache.set(key, null);
      return false;
    }
    const L = this.L;
    const k = this.k;
    const W1 = L + 1;
    const W2 = L + 2;
    const { fwd, bwd, canEmpty, fillMark, emptyBefore } = this;
    canEmpty.fill(0, 0, L);
    fillMark.fill(0, 0, L + 1);
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
          canEmpty[c] = 1;
          break;
        }
      }
    }
    // Block j may start at s: cells [s, s+len) free of EMPTY, and the parts
    // left and right of it feasible (blockFits, inlined).
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        const e = s + len;
        if (emptyBefore[e] - emptyBefore[s] !== 0) continue;
        const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        fillMark[s]++;
        fillMark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillMark[c];
      const f = run > 0;
      const e = canEmpty[c] === 1;
      if (!f && !e) {
        if (this.cache.size > 200000) this.cache.clear();
        this.cache.set(key, null);
        return false;
      }
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    if (this.cache.size > 200000) this.cache.clear();
    this.cache.set(key, out.slice(0, L));
    return true;
  }
}

// ---- grid helpers ----

function sameClue(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

function lineClueOf(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function verify(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  for (let y = 0; y < H; y++) {
    if (!sameClue(lineClueOf(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    const col = new Int8Array(H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!sameClue(lineClueOf(col), cols[x])) return false;
  }
  return true;
}

// ---- propagation ----

// Line solving to a fixed point on `grid` (changed in place). Only the
// lines flagged in `dirtyRows`/`dirtyCols` are solved at first (null = all
// lines); a line that gains a cell flags the crossing lines dirty. Returns
// 'solved' | 'stuck' | 'contradiction' | 'budget'. `limit` is an absolute
// cap on workSpent; hitting it returns 'budget' with the grid left in a
// consistent-so-far state (never a false contradiction).
function propagate(puzzle, grid, ls, bufs, dirtyRows, dirtyCols, limit) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowDirty = dirtyRows ?? bufs.allRows;
  const colDirty = dirtyCols ?? bufs.allCols;
  if (!dirtyRows) rowDirty.fill(1);
  if (!dirtyCols) colDirty.fill(1);
  const { rowBuf, rowOut, colBuf, colOut } = bufs;
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (workSpent >= limit) return 'budget';
      if (!ls.solveLine(rowBuf, rows[y], rowOut, y)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (workSpent >= limit) return 'budget';
      if (!ls.solveLine(colBuf, cols[x], colOut, H + x)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(puzzle, grid) ? 'solved' : 'contradiction';
}

// Mark, in `dr`/`dc`, the rows and columns holding any cell of `cells`.
function dirtyFromCells(cells, W, H, dr, dc) {
  dr.fill(0);
  dc.fill(0);
  for (const c of cells) {
    dr[(c / W) | 0] = 1;
    dc[c % W] = 1;
  }
}

// ---- probing ----

// One cell tried one way, on a copy: the copy and its propagation status.
// Only the trial cell's row and column start dirty, so the trial is cheap.
function tryCell(puzzle, grid, cell, value, ls, bufs, limit) {
  const g = grid.slice();
  g[cell] = value;
  const { width: W, height: H } = puzzle;
  const dr = bufs.trialDr;
  const dc = bufs.trialDc;
  dr.fill(0);
  dc.fill(0);
  dr[(cell / W) | 0] = 1;
  dc[cell % W] = 1;
  const status = propagate(puzzle, g, ls, bufs, dr, dc, limit);
  return { grid: g, status };
}

// Unknown cells ordered for probing: cells on lines with few unknown cells
// first (they contradict most often), row-major within that order.
function orderCells(puzzle, grid) {
  const { width: W, height: H } = puzzle;
  const rowN = new Int32Array(H);
  const colN = new Int32Array(W);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) rowN[y]++;
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) colN[x]++;
  }
  const cells = [];
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== UNKNOWN) continue;
    const y = (i / W) | 0;
    const x = i % W;
    cells.push([rowN[y] < colN[x] ? rowN[y] : colN[x], i]);
  }
  cells.sort((a, b) => (a[0] - b[0]) || (a[1] - b[1]));
  return cells.map((c) => c[1]);
}

// Probing on `grid` (changed in place): line solving, then each unknown
// cell tried filled and empty; a value that contradicts is ruled out (the
// other value, with everything that trial forced, is kept), the cells both
// trials agree on are set, and it goes on until a full pass moves nothing.
function probe(puzzle, grid, ls, bufs, limit, dirtyRows, dirtyCols) {
  probesRun++;
  let st = propagate(puzzle, grid, ls, bufs, dirtyRows, dirtyCols, limit);
  if (st !== 'stuck') return st;
  const { width: W, height: H } = puzzle;
  for (let moved = true; moved; ) {
    moved = false;
    if (workSpent >= limit) return 'budget';
    for (const cell of orderCells(puzzle, grid)) {
      if (grid[cell] !== UNKNOWN) continue;
      if (workSpent >= limit) return 'budget';
      const a = tryCell(puzzle, grid, cell, FILLED, ls, bufs, limit);
      if (a.status === 'solved') {
        grid.set(a.grid);
        return 'solved';
      }
      const b = tryCell(puzzle, grid, cell, EMPTY, ls, bufs, limit);
      if (b.status === 'solved' && a.status === 'contradiction') {
        grid.set(b.grid);
        return 'solved';
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      if (a.status === 'budget' || b.status === 'budget') return 'budget';
      let changed = false;
      const changedCells = [];
      if (a.status === 'contradiction') {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] !== b.grid[i]) {
            grid[i] = b.grid[i];
            changedCells.push(i);
          }
        }
        changed = true;
      } else if (b.status === 'contradiction') {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] !== a.grid[i]) {
            grid[i] = a.grid[i];
            changedCells.push(i);
          }
        }
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            changedCells.push(i);
          }
        }
        if (changedCells.length > 0) changed = true;
      }
      if (changed) {
        moved = true;
        dirtyFromCells(changedCells, W, H, bufs.probeDr, bufs.probeDc);
        const s2 = propagate(puzzle, grid, ls, bufs, bufs.probeDr, bufs.probeDc, limit);
        if (s2 !== 'stuck') return s2;
      }
    }
  }
  return 'stuck';
}

// ---- search ----

// The unknown cell to branch on: the first unknown cell of the line (row or
// column) with the fewest unknown cells. Returns -1 when the grid is full.
function branchCell(puzzle, grid) {
  const { width: W, height: H } = puzzle;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  return best;
}

// Depth-first search for one solution. `limit` is an absolute cap on
// workSpent. Deterministic: fixed branch cell and value order, no clock.
function search(puzzle, ls, bufs, limit) {
  const { width: W, height: H } = puzzle;
  const visit = (grid, depth, dirtyRows, dirtyCols) => {
    nodesVisited++;
    if (workSpent >= limit) return null;
    const status =
      depth <= PROBE_DEPTH
        ? probe(puzzle, grid, ls, bufs, limit, dirtyRows, dirtyCols)
        : propagate(puzzle, grid, ls, bufs, dirtyRows, dirtyCols, limit);
    if (status === 'solved') return grid;
    if (status !== 'stuck') return null;
    const cell = branchCell(puzzle, grid);
    if (cell < 0) return null;
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      bufs.branchDr.fill(0);
      bufs.branchDc.fill(0);
      bufs.branchDr[(cell / W) | 0] = 1;
      bufs.branchDc[cell % W] = 1;
      const r = visit(g, depth + 1, bufs.branchDr, bufs.branchDc);
      if (r) return r;
      if (workSpent >= limit) return null;
    }
    return null;
  };
  return visit(new Int8Array(W * H), 0, null, null);
}

// ---- driver ----

function gridText(puzzle, grid) {
  const out = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

function solveOne(puzzle) {
  const maxLen = Math.max(puzzle.width, puzzle.height);
  const ls = new LineSolver(maxLen);
  const bufs = {
    rowBuf: new Int8Array(puzzle.width),
    rowOut: new Int8Array(puzzle.width),
    colBuf: new Int8Array(puzzle.height),
    colOut: new Int8Array(puzzle.height),
    allRows: new Uint8Array(puzzle.height),
    allCols: new Uint8Array(puzzle.width),
    trialDr: new Uint8Array(puzzle.height),
    trialDc: new Uint8Array(puzzle.width),
    probeDr: new Uint8Array(puzzle.height),
    probeDc: new Uint8Array(puzzle.width),
    branchDr: new Uint8Array(puzzle.height),
    branchDc: new Uint8Array(puzzle.width),
  };
  const remaining = GLOBAL_WORK_BUDGET - workSpent;
  const limit = workSpent + Math.min(PER_PUZZLE_WORK_BUDGET, Math.max(0, remaining));
  const solved = search(puzzle, ls, bufs, limit);
  if (solved) return solved;
  // Unsolved within budget: fall back to the propagated partial grid
  // (unknowns written as empty) so the answer is at least well-formed.
  const grid = new Int8Array(puzzle.width * puzzle.height);
  propagate(puzzle, grid, ls, bufs, null, null, workSpent + 100000);
  return grid;
}

for (const id of readdirSync(INPUT).sort()) {
  const puzzle = readPuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
  const w0 = workSpent;
  const n0 = nodesVisited;
  const p0 = probesRun;
  const grid = solveOne(puzzle);
  if (process.env.NONO_DEBUG) {
    console.error(`${id}: solved=${verify(puzzle, grid)} nodes=${nodesVisited - n0} probes=${probesRun - p0} work=${workSpent - w0}`);
  }
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), gridText(puzzle, grid));
}
