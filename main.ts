// Nonogram solver v2: exact DP line solving + propagation to a fixed point,
// then depth-first search that branches on whole-line placements (the line
// with the fewest consistent placements), falling back to a single-cell
// branch on that line when every line still has many placements.
//
// Why this beats the v1 solver: v1 branched on one cell and ran full cell
// probing at every node, so a large puzzle burned its whole work budget in
// a handful of nodes. One placement fixes a whole line (60-70 cells), so
// propagation cascades and the tree stays small where placement counts are
// small. Full probing is kept: it is the inference that cracks the medium
// puzzles (on the practice set it drives i005 from 1874 unknown cells to
// 26), and the fair-share work budget keeps its cost bounded.
//
// Deterministic: fixed orders and tie-breaks everywhere, work counted in
// line solves / placement counts / enumerated placements, no clock reads,
// no randomness, no environment reads beyond the input/output directories.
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

// Work budget, counted in line solves + placement counts + enumerated
// placements over the whole set. The wall is 60 s on 1 CPU; the numbers
// below keep a full run well inside it even on a slower grader machine.
// Allocation is a single pass with a fair-share cap: each puzzle may spend
// at most the remaining budget divided by the puzzles still to go, so a
// hard puzzle cannot starve the rest and no work is spent re-solving a
// puzzle from scratch.
const GLOBAL_WORK_BUDGET = 1200000;
// Placement counts above this read as COUNT_CAP + 1; branch over placements
// only when the count is at most ENUM_CAP.
const COUNT_CAP = 64;
const ENUM_CAP = 64;

let workSpent = 0;
let nodesVisited = 0;
let enumCalls = 0;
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
 * [i, L). Scratch buffers are reused across calls. Also counts and
 * enumerates the consistent placements of a line.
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
    this.cntA = new Int32Array(maxLen + 1);
    this.cntB = new Int32Array(maxLen + 1);
    // Memo of solved lines: probing re-solves the same line contents
    // thousands of times, so a hit skips the whole DP. Keyed by the line's
    // identity (its row/column index, which fixes its clue) plus its cells;
    // a solve is a pure function of those, so hits are exact. Cleared when
    // it grows past its cap, to bound memory.
    this.cache = new Map();
  }

  prefix(line) {
    const { emptyBefore, filledBefore } = this;
    for (let i = 0; i < line.length; i++) {
      emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    }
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
    this.prefix(line);
    const { emptyBefore, filledBefore } = this;
    const { fwd, bwd } = this;
    // The tables are reused across calls: zero the ranges this call uses, so
    // entries no recurrence writes (fwd[j][0], bwd[j][L]) read as false.
    fwd.fill(0, 0, (k + 1) * W1);
    bwd.fill(0, 0, (k + 1) * W2);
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

  // Number of placements of `clue` consistent with `line`'s known cells,
  // capped at cap + 1 (so a return of cap + 1 means "more than cap").
  // Counting DP with two rolling rows, same recurrence as build().
  countPlacements(line, clue, cap) {
    workSpent++;
    const L = line.length;
    const k = clue.length;
    this.prefix(line);
    const { emptyBefore, filledBefore } = this;
    const cap1 = cap + 1;
    let a = this.cntA;
    let b = this.cntB;
    for (let i = 0; i <= L; i++) a[i] = filledBefore[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      b[0] = 0;
      for (let i = 1; i <= L; i++) {
        let v = line[i - 1] !== FILLED ? b[i - 1] : 0;
        const s = i - len;
        if (s >= 0 && emptyBefore[i] - emptyBefore[s] === 0) {
          const add = j === 1 ? (filledBefore[s] === 0 ? 1 : 0) : s >= 1 && line[s - 1] !== FILLED ? a[s - 1] : 0;
          v += add;
          if (v > cap1) v = cap1;
        }
        b[i] = v;
      }
      const t = a;
      a = b;
      b = t;
    }
    return a[L];
  }

  // All placements of `clue` consistent with `line`'s known cells, each an
  // Int8Array of FILLED/EMPTY. Returns null when the search for them is
  // aborted (step cap, or more than maxOut placements). Generation walks
  // block starts left to right, pruned by the backward table from build():
  // the gap before a block must hold no FILLED cell, the block no EMPTY
  // cell, and the suffix after it must still be completable.
  enumeratePlacements(line, clue, maxOut) {
    enumCalls++;
    if (!this.build(line, clue)) return [];
    const L = this.L;
    const k = this.k;
    const W2 = L + 2;
    const { bwd, emptyBefore, filledBefore } = this;
    const out = [];
    const cur = new Int8Array(L).fill(EMPTY);
    let steps = 0;
    const maxSteps = 100000;
    let aborted = false;
    const gen = (j, minStart) => {
      if (aborted) return;
      // The block after the last one may end exactly at L, so minStart can
      // be L + 1; past the end there are no cells left to check.
      if (minStart > L) minStart = L;
      if (j === k) {
        if (filledBefore[L] - filledBefore[minStart] === 0) {
          out.push(cur.slice());
          if (out.length > maxOut) aborted = true;
        }
        return;
      }
      const len = clue[j];
      for (let s = minStart; s + len <= L; s++) {
        if (aborted) return;
        steps++;
        if (steps > maxSteps) {
          aborted = true;
          return;
        }
        // Gap [minStart, s) must hold no FILLED cell; once it does, every
        // later start keeps that cell in the gap, so stop.
        if (filledBefore[s] - filledBefore[minStart] > 0) break;
        const e = s + len;
        if (emptyBefore[e] - emptyBefore[s] > 0) continue;
        if (j === k - 1) {
          if (filledBefore[L] - filledBefore[e] > 0) continue;
        } else {
          if (e >= L || line[e] === FILLED) continue;
          if (bwd[(j + 1) * W2 + e + 1] !== 1) continue;
        }
        for (let c = s; c < e; c++) cur[c] = FILLED;
        gen(j + 1, e + 1);
        for (let c = s; c < e; c++) cur[c] = EMPTY;
        if (aborted) return;
      }
    };
    gen(0, 0);
    workSpent += 1 + (steps >> 6) + out.length;
    return aborted ? null : out;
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

// Mark, in `dr`/`dc`, the rows and columns holding any cell of `cells`.
function dirtyFromCells(cells, W, H, dr, dc) {
  dr.fill(0);
  dc.fill(0);
  for (const c of cells) {
    dr[(c / W) | 0] = 1;
    dc[c % W] = 1;
  }
}

// Probing on `grid` (changed in place): line solving, then each unknown
// cell tried filled and empty; a value that contradicts is ruled out (the
// other value, with everything that trial forced, is kept), the cells both
// trials agree on are set, and it goes on until a full pass moves nothing.
// Expensive (a pass tries every unknown cell both ways) but it is the
// inference that cracks the medium puzzles: on the practice set it drives
// i005 from 1874 unknown cells to 26. Capping the cells tried per pass
// kills that cascade, so there is no cap here; the work budget and the
// two-pass allocation bound its cost instead.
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

// ---- branching ----

// The line (row or column) with the fewest consistent placements, among
// lines that still hold unknown cells. Counts are capped at COUNT_CAP + 1.
// A stuck grid always has such a line with at least 2 placements: a line
// with exactly 1 placement would have had all its cells forced by the
// line solver. Rows are scanned first; a count of 2 is the best possible,
// so the scan stops there.
function chooseBranch(puzzle, grid, ls, bufs) {
  const { width: W, height: H, rows, cols } = puzzle;
  let best = null;
  for (let y = 0; y < H; y++) {
    let unknown = 0;
    for (let x = 0; x < W; x++) {
      bufs.rowBuf[x] = grid[y * W + x];
      if (grid[y * W + x] === UNKNOWN) unknown++;
    }
    if (!unknown) continue;
    const c = ls.countPlacements(bufs.rowBuf, rows[y], COUNT_CAP);
    if (c >= 2 && (!best || c < best.count)) {
      best = { isRow: true, idx: y, count: c, line: bufs.rowBuf.slice() };
      if (c === 2) break;
    }
  }
  if (!best || best.count > 2) {
    for (let x = 0; x < W; x++) {
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        bufs.colBuf[y] = grid[y * W + x];
        if (grid[y * W + x] === UNKNOWN) unknown++;
      }
      if (!unknown) continue;
      const c = ls.countPlacements(bufs.colBuf, cols[x], COUNT_CAP);
      if (c >= 2 && (!best || c < best.count)) {
        best = { isRow: false, idx: x, count: c, line: bufs.colBuf.slice() };
        if (c === 2) break;
      }
    }
  }
  return best;
}

// First unknown cell of the chosen line, for the fallback branch when the
// line has too many placements to enumerate.
function firstUnknownCell(puzzle, grid, choice) {
  const { width: W, height: H } = puzzle;
  if (choice.isRow) {
    const y = choice.idx;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) return y * W + x;
  } else {
    const x = choice.idx;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) return y * W + x;
  }
  return -1;
}

// ---- search ----

// Depth-first search for one solution. `limit` is an absolute cap on
// workSpent. When `useProbe` is set, every node runs full cell probing
// (the inference that cracks the medium puzzles); otherwise nodes run
// plain propagation (cheap, so many more nodes fit in the budget).
// Deterministic: fixed branch line, placement order and value order, no
// clock.
function search(puzzle, ls, bufs, limit, useProbe) {
  const { width: W, height: H } = puzzle;
  const visit = (grid, depth, dirtyRows, dirtyCols) => {
    nodesVisited++;
    if (workSpent >= limit) return null;
    const status = useProbe
      ? probe(puzzle, grid, ls, bufs, limit, dirtyRows, dirtyCols)
      : propagate(puzzle, grid, ls, bufs, dirtyRows, dirtyCols, limit);
    if (status === 'solved') return grid;
    if (status !== 'stuck') return null;
    const choice = chooseBranch(puzzle, grid, ls, bufs);
    if (!choice) return null;
    const clue = choice.isRow ? puzzle.rows[choice.idx] : puzzle.cols[choice.idx];
    if (choice.count <= ENUM_CAP) {
      const placements = ls.enumeratePlacements(choice.line, clue, ENUM_CAP);
      if (placements) {
        if (process.env.NONO_DEBUG && placements.length !== choice.count) {
          console.error(`count/enumerate mismatch: ${choice.count} vs ${placements.length}`);
        }
        for (const p of placements) {
          const g = grid.slice();
          if (choice.isRow) {
            const y = choice.idx;
            for (let x = 0; x < W; x++) g[y * W + x] = p[x];
            bufs.branchDr.fill(0);
            bufs.branchDc.fill(1);
          } else {
            const x = choice.idx;
            for (let y = 0; y < H; y++) g[y * W + x] = p[y];
            bufs.branchDr.fill(1);
            bufs.branchDc.fill(0);
          }
          const r = visit(g, depth + 1, bufs.branchDr, bufs.branchDc);
          if (r) return r;
          if (workSpent >= limit) return null;
        }
        return null;
      }
      // Enumeration aborted: fall through to the single-cell branch.
    }
    const cell = firstUnknownCell(puzzle, grid, choice);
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

function makeBufs(puzzle) {
  return {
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
}

// Solve one puzzle with at most `cap` more work. Returns { grid, solved }.
// An unsolved puzzle falls back to the propagated partial grid (unknowns
// written as empty) so the answer is at least well-formed.
function solveOne(puzzle, cap, useProbe) {
  const maxLen = Math.max(puzzle.width, puzzle.height);
  const ls = new LineSolver(maxLen);
  const bufs = makeBufs(puzzle);
  const limit = Math.min(workSpent + cap, GLOBAL_WORK_BUDGET);
  const solved = search(puzzle, ls, bufs, limit, useProbe);
  if (solved) return { grid: solved, solved: true };
  const grid = new Int8Array(puzzle.width * puzzle.height);
  propagate(puzzle, grid, ls, bufs, null, null, Math.min(workSpent + 5000, GLOBAL_WORK_BUDGET));
  return { grid, solved: false };
}

const ids = readdirSync(INPUT).sort();
const puzzles = ids.map((id) => ({ id, puzzle: readPuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8')) }));
const out = new Map();

// Single pass: each puzzle may spend at most the remaining budget divided
// by the puzzles still to go (fair share), so a hard puzzle cannot starve
// the rest and no work is spent re-solving a puzzle from scratch.
for (let i = 0; i < puzzles.length; i++) {
  const { id, puzzle } = puzzles[i];
  const remaining = GLOBAL_WORK_BUDGET - workSpent;
  const cap = Math.floor(remaining / (puzzles.length - i));
  const w0 = workSpent;
  const n0 = nodesVisited;
  const r = cap > 0 ? solveOne(puzzle, cap, true) : { grid: new Int8Array(puzzle.width * puzzle.height), solved: false };
  out.set(id, r);
  if (process.env.NONO_DEBUG) {
    console.error(`${id}: solved=${r.solved} nodes=${nodesVisited - n0} work=${workSpent - w0} cap=${cap}`);
  }
}
for (const { id, puzzle } of puzzles) {
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), gridText(puzzle, out.get(id).grid));
}
if (process.env.NONO_DEBUG) {
  console.error(`total work=${workSpent} nodes=${nodesVisited} enums=${enumCalls}`);
}
