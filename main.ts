// Nonogram solver for nonogram-solver-01-run-20261202 (@jawir).
//
// One run answers every puzzle under the input directory: exact line solving
// (forward/backward placement tables) propagated to a fixed point, then an
// iterative depth-first search that always branches on the first unknown cell
// of the most constrained line. The search is bounded by counted work (line
// deductions), never by the clock, so two runs write identical bytes.
// Only Node built-ins are used; nothing is read outside the input directory.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const OPEN = 0; // cell not yet decided
const DARK = 1; // cell filled
const BLANK = 2; // cell empty

// Counted-work allowance for one puzzle, by its longer side: probing plus
// search together. Medium puzzles get the most, since probing settles them
// almost fully; large ones get one probe pass plus a short search.
function allowance(side) {
  if (side <= 30) return 60000;
  if (side <= 50) return 160000;
  return 65000;
}

/** puzzle.txt -> { w, h, rows, cols }; a clue of `0` means an empty line. */
function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].split(/\s+/).map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return { w, h, rows: lines.slice(1, 1 + h).map(clue), cols: lines.slice(1 + h, 1 + h + w).map(clue) };
}

/** Block lengths of one finished line. */
function blocksOf(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === DARK) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

function sameBlocks(a, b) {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}

/** True when a finished grid satisfies every clue. */
function gridFits(p, grid) {
  for (let y = 0; y < p.h; y++) {
    if (!sameBlocks(blocksOf(grid.subarray(y * p.w, (y + 1) * p.w)), p.rows[y])) return false;
  }
  for (let x = 0; x < p.w; x++) {
    const col = new Int8Array(p.h);
    for (let y = 0; y < p.h; y++) col[y] = grid[y * p.w + x];
    if (!sameBlocks(blocksOf(col), p.cols[x])) return false;
  }
  return true;
}

/**
 * Deduce one line exactly: `cells` against `clue`. Writes every cell all
 * consistent placements agree on into `out` (OPEN where they disagree).
 * False when no placement fits.
 */
function deduceLine(cells, clue, out) {
  const L = cells.length;
  const k = clue.length;
  const emptyBefore = new Int32Array(L + 1);
  const darkBefore = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (cells[i] === BLANK ? 1 : 0);
    darkBefore[i + 1] = darkBefore[i] + (cells[i] === DARK ? 1 : 0);
  }
  const clearOfEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const clearOfDark = (a, b) => darkBefore[b] - darkBefore[a] === 0;

  // fwd[j][i]: blocks 0..j-1 fit inside cells [0, i).
  const W1 = L + 1;
  const fwd = new Uint8Array((k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = clearOfDark(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && cells[i - 1] !== DARK;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && clearOfEmpty(s, i)) {
          ok = s === 0
            ? fwd[(j - 1) * W1] === 1
            : cells[s - 1] !== DARK && fwd[(j - 1) * W1 + s - 1] === 1;
        }
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;

  // bwd[j][i]: blocks j..k-1 fit inside cells [i, L).
  const W2 = L + 2;
  const bwd = new Uint8Array((k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = clearOfDark(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = cells[i] !== DARK && bwd[j * W2 + i + 1] === 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && clearOfEmpty(i, e)) {
          ok = e === L
            ? bwd[(j + 1) * W2 + L] === 1
            : cells[e] !== DARK && bwd[(j + 1) * W2 + e + 1] === 1;
        }
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }

  const mayBlank = new Uint8Array(L);
  for (let c = 0; c < L; c++) {
    if (cells[c] === DARK) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { mayBlank[c] = 1; break; }
    }
  }
  const cover = new Int32Array(L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!clearOfEmpty(s, s + len)) continue;
      const left = s === 0
        ? fwd[j * W1] === 1
        : cells[s - 1] !== DARK && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = e === L
        ? bwd[(j + 1) * W2 + L] === 1
        : cells[e] !== DARK && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      cover[s]++;
      cover[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += cover[c];
    const mayDark = run > 0;
    const mayEmpty = mayBlank[c] === 1;
    if (!mayDark && !mayEmpty) return false;
    out[c] = mayDark && mayEmpty ? OPEN : mayDark ? DARK : BLANK;
  }
  return true;
}

/**
 * Line solving to a fixed point on `grid` (changed in place).
 * `meter` counts the line deductions; past `cap` it stops with 'stuck'.
 * Only the lines named by `dirtyRows`/`dirtyCols` are (re)solved first;
 * a changed cell marks its crossing line dirty. Both default to all lines.
 */
function propagate(p, grid, meter, cap, dirtyRows = null, dirtyCols = null) {
  const { w, h } = p;
  const rowDirty = dirtyRows ?? new Uint8Array(h).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(w).fill(1);
  const rowBuf = new Int8Array(w);
  const rowOut = new Int8Array(w);
  const colBuf = new Int8Array(h);
  const colOut = new Int8Array(h);
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < h; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let open = 0;
      for (let x = 0; x < w; x++) { rowBuf[x] = grid[y * w + x]; if (rowBuf[x] === OPEN) open++; }
      if (open === 0) continue;
      if (++meter.n > cap) return 'stuck';
      if (!deduceLine(rowBuf, p.rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < w; x++) {
        if (rowOut[x] !== rowBuf[x]) { grid[y * w + x] = rowOut[x]; colDirty[x] = 1; more = true; }
      }
    }
    for (let x = 0; x < w; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let open = 0;
      for (let y = 0; y < h; y++) { colBuf[y] = grid[y * w + x]; if (colBuf[y] === OPEN) open++; }
      if (open === 0) continue;
      if (++meter.n > cap) return 'stuck';
      if (!deduceLine(colBuf, p.cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < h; y++) {
        if (colOut[y] !== colBuf[y]) { grid[y * w + x] = colOut[y]; rowDirty[y] = 1; more = true; }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === OPEN) return 'stuck';
  return gridFits(p, grid) ? 'solved' : 'contradiction';
}

/** First open cell of the line (row or column) with the fewest open cells. */
function branchCell(p, grid) {
  const { w, h } = p;
  let best = -1;
  let bestN = Infinity;
  for (let y = 0; y < h; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < w; x++) {
      if (grid[y * w + x] === OPEN) { n++; if (first < 0) first = y * w + x; }
    }
    if (n > 0 && n < bestN) { bestN = n; best = first; }
  }
  for (let x = 0; x < w; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < h; y++) {
      if (grid[y * w + x] === OPEN) { n++; if (first < 0) first = y * w + x; }
    }
    if (n > 0 && n < bestN) { bestN = n; best = first; }
  }
  return best;
}

/** How many cells are still open. */
function countOpen(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === OPEN) n++;
  return n;
}

/** One trial: set a single cell, then propagate a copy. */
function trialSet(p, grid, cell, value, meter, cap) {
  const g = grid.slice();
  g[cell] = value;
  const dr = new Uint8Array(p.h);
  const dc = new Uint8Array(p.w);
  dr[(cell / p.w) | 0] = 1;
  dc[cell % p.w] = 1;
  const status = propagate(p, g, meter, cap, dr, dc);
  return { grid: g, status };
}

/**
 * Cell probing at the root: every open cell is tried both ways with
 * propagation. A value that contradicts is ruled out; cells both trials
 * agree on are settled. Passes repeat while each pass settles at least a
 * handful of cells; a pass that settles almost nothing ends probing, so a
 * puzzle probing cannot help does not eat the search allowance.
 * Returns 'solved' | 'stuck' | 'contradiction'; changes `grid` in place.
 */
function probeRoot(p, grid, meter, cap) {
  let status = propagate(p, grid, meter, cap);
  if (status !== 'stuck') return status;
  for (;;) {
    const before = countOpen(grid);
    let moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== OPEN) continue;
      if (meter.n > cap) return 'stuck';
      const a = trialSet(p, grid, cell, DARK, meter, cap);
      if (a.status === 'solved') { grid.set(a.grid); return 'solved'; }
      if (meter.n > cap) return 'stuck';
      const b = trialSet(p, grid, cell, BLANK, meter, cap);
      if (b.status === 'solved') { grid.set(b.grid); return 'solved'; }
      if (meter.n > cap) return 'stuck';
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      let changed = false;
      if (a.status === 'contradiction') { grid.set(b.grid); changed = true; }
      else if (b.status === 'contradiction') { grid.set(a.grid); changed = true; }
      else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === OPEN && a.grid[i] !== OPEN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            changed = true;
          }
        }
        if (changed) {
          const s2 = propagate(p, grid, meter, cap);
          if (s2 !== 'stuck') return s2;
        }
      }
      if (changed) moved = true;
    }
    const after = countOpen(grid);
    if (!moved || before - after < 8) return 'stuck';
    status = propagate(p, grid, meter, cap);
    if (status !== 'stuck') return status;
  }
}

/**
 * Iterative depth-first search for one puzzle, after root probing. A stack
 * of frames replaces recursion, so deep searches cannot overflow the call
 * stack. Returns the solved grid, or null when the counted-work allowance
 * runs out.
 */
function solvePuzzle(p, cap) {
  const meter = { n: 0 };
  const start = new Int8Array(p.w * p.h);
  const probed = probeRoot(p, start, meter, cap);
  if (probed === 'solved') return start;
  if (probed === 'contradiction') return null;
  if (meter.n > cap) return null;
  const stack = [{ grid: start, cell: -1, next: 0, dirtyR: null, dirtyC: null, settled: false }];
  while (stack.length > 0) {
    const frame = stack[stack.length - 1];
    if (!frame.settled) {
      const status = propagate(p, frame.grid, meter, cap, frame.dirtyR, frame.dirtyC);
      if (status === 'solved') return frame.grid;
      if (status === 'contradiction') { stack.pop(); continue; }
      if (meter.n > cap) return null;
      const cell = branchCell(p, frame.grid);
      if (cell < 0) { stack.pop(); continue; }
      frame.cell = cell;
      frame.settled = true;
      frame.next = 0;
    }
    if (frame.next >= 2) { stack.pop(); continue; }
    const value = frame.next === 0 ? DARK : BLANK;
    frame.next++;
    const child = frame.grid.slice();
    child[frame.cell] = value;
    const dr = new Uint8Array(p.h);
    const dc = new Uint8Array(p.w);
    dr[(frame.cell / p.w) | 0] = 1;
    dc[frame.cell % p.w] = 1;
    stack.push({ grid: child, cell: -1, next: 0, dirtyR: dr, dirtyC: dc, settled: false });
  }
  return null;
}

/** Grid -> solution.txt text (open cells written as '.'). */
function renderGrid(p, grid) {
  const lines = [];
  for (let y = 0; y < p.h; y++) {
    let row = '';
    for (let x = 0; x < p.w; x++) row += grid[y * p.w + x] === DARK ? '#' : '.';
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(IN).sort()) {
  const puzzle = readPuzzle(readFileSync(join(IN, id, 'puzzle.txt'), 'utf8'));
  const solved = solvePuzzle(puzzle, allowance(Math.max(puzzle.w, puzzle.h)));
  const grid = solved ?? new Int8Array(puzzle.w * puzzle.h);
  mkdirSync(join(OUT, id), { recursive: true });
  writeFileSync(join(OUT, id, 'solution.txt'), renderGrid(puzzle, grid));
}
