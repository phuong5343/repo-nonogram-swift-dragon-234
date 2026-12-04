// Nonogram solver: exact DP line solving + propagation + probing + DFS.
// Deterministic: every budget is counted in solver work units, never wall
// clock, so repeated runs produce byte-identical output.
import * as fs from "node:fs";
import * as path from "node:path";

let work = 0;
let workLimit = 0;
let nodes = 0;
let nodeLimit = 0;
let budgetHit = false;

const lineCache = new Map<string, Int8Array | null>();
const countCache = new Map<string, number>();

type Puzzle = { W: number; H: number; rows: number[][]; cols: number[][] };

function parseClue(s: string): number[] {
  const t = s.trim();
  if (t === "" || t === "0") return [];
  return t.split(/\s+/).map(Number);
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split(/\r?\n/);
  const parts = lines[0].trim().split(/\s+/);
  const W = Number(parts[0]);
  const H = Number(parts[1]);
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let i = 0; i < H; i++) rows.push(parseClue(lines[1 + i] ?? "0"));
  for (let j = 0; j < W; j++) cols.push(parseClue(lines[1 + H + j] ?? "0"));
  return { W, H, rows, cols };
}

// Exact line solver. Returns forced cells (1 filled, 0 empty, -1 free),
// null when no placement is consistent with the known cells, undefined
// when the work budget is exhausted.
// DP: g/h forward (first j blocks in first p cells; h = cell p-1 empty),
// gs/hs backward. A cell is forced when only one value occurs in any
// consistent placement; both tables respect known cells (a known filled
// cell must be covered by a block, a known empty cell by none).
function solveLine(clues: number[], known: Int8Array): Int8Array | null | undefined {
  const n = known.length;
  const k = clues.length;
  const key = clues.join(",") + "|" + known.join("");
  if (lineCache.has(key)) return lineCache.get(key) as Int8Array | null;
  if (budgetHit || work > workLimit) {
    budgetHit = true;
    return undefined;
  }
  const W2 = n + 1;
  const size = (k + 1) * W2;
  work += 4 * size;
  const g = new Uint8Array(size);
  const h = new Uint8Array(size);
  const gs = new Uint8Array(size);
  const hs = new Uint8Array(size);
  const at = (j: number, p: number): number => j * W2 + p;
  const zp = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) zp[i + 1] = zp[i] + (known[i] === 0 ? 1 : 0);
  g[at(0, 0)] = 1;
  for (let p = 1; p <= n; p++) {
    g[at(0, p)] = g[at(0, p - 1)] && known[p - 1] !== 1 ? 1 : 0;
  }
  h[at(0, 0)] = 1;
  for (let p = 1; p <= n; p++) {
    for (let j = 0; j <= k; j++) {
      h[at(j, p)] = g[at(j, p - 1)] && known[p - 1] !== 1 ? 1 : 0;
    }
    for (let j = 1; j <= k; j++) {
      const c = clues[j - 1];
      let ok = h[at(j, p)];
      if (!ok && p - c >= 0 && zp[p] - zp[p - c] === 0 && h[at(j - 1, p - c)]) ok = 1;
      g[at(j, p)] = ok;
    }
  }
  gs[at(k, n)] = 1;
  for (let p = n - 1; p >= 0; p--) {
    gs[at(k, p)] = gs[at(k, p + 1)] && known[p] !== 1 ? 1 : 0;
  }
  for (let j = 0; j <= k; j++) hs[at(j, n)] = j === k ? 1 : 0;
  for (let p = n - 1; p >= 0; p--) {
    for (let j = 0; j <= k; j++) {
      hs[at(j, p)] = gs[at(j, p + 1)] && known[p] !== 1 ? 1 : 0;
    }
    for (let j = k - 1; j >= 0; j--) {
      const c = clues[j];
      let ok = hs[at(j, p)];
      if (!ok && p + c <= n && zp[p + c] - zp[p] === 0 && hs[at(j + 1, p + c)]) ok = 1;
      gs[at(j, p)] = ok;
    }
  }
  if (!g[at(k, n)]) {
    lineCache.set(key, null);
    return null;
  }
  const forced = new Int8Array(n).fill(-1);
  for (let i = 0; i < n; i++) {
    let canEmpty = 0;
    for (let j = 0; j <= k; j++) {
      if (g[at(j, i)] && gs[at(j, i + 1)]) {
        canEmpty = 1;
        break;
      }
    }
    let canFill = 0;
    for (let j = 0; j < k && !canFill; j++) {
      const c = clues[j];
      const sMin = Math.max(0, i - c + 1);
      const sMax = Math.min(i, n - c);
      for (let s = sMin; s <= sMax; s++) {
        if (zp[s + c] - zp[s] === 0 && h[at(j, s)] && hs[at(j + 1, s + c)]) {
          canFill = 1;
          break;
        }
      }
    }
    if (!canEmpty && !canFill) {
      lineCache.set(key, null);
      return null;
    }
    if (canFill && !canEmpty) forced[i] = 1;
    else if (canEmpty && !canFill) forced[i] = 0;
  }
  if (lineCache.size > 400000) lineCache.clear();
  lineCache.set(key, forced);
  return forced;
}

function rowKnown(puz: Puzzle, grid: Int8Array, r: number): Int8Array {
  const out = new Int8Array(puz.W);
  for (let x = 0; x < puz.W; x++) out[x] = grid[r * puz.W + x];
  return out;
}

function colKnown(puz: Puzzle, grid: Int8Array, c: number): Int8Array {
  const out = new Int8Array(puz.H);
  for (let y = 0; y < puz.H; y++) out[y] = grid[y * puz.W + c];
  return out;
}

// Propagate exact line solving to a fixpoint.
// Returns "ok" | "bad" (contradiction) | "budget" (work limit reached).
function propagate(puz: Puzzle, grid: Int8Array, seeds?: number[]): string {
  const W = puz.W;
  const H = puz.H;
  const rowDirty = new Uint8Array(H);
  const colDirty = new Uint8Array(W);
  const rowQ: number[] = [];
  const colQ: number[] = [];
  if (seeds === undefined) {
    rowDirty.fill(1);
    colDirty.fill(1);
    for (let r = 0; r < H; r++) rowQ.push(r);
    for (let c = 0; c < W; c++) colQ.push(c);
  } else {
    for (const cell of seeds) {
      const r = Math.floor(cell / W);
      const c = cell % W;
      if (!rowDirty[r]) {
        rowDirty[r] = 1;
        rowQ.push(r);
      }
      if (!colDirty[c]) {
        colDirty[c] = 1;
        colQ.push(c);
      }
    }
  }
  while (rowQ.length > 0 || colQ.length > 0) {
    while (rowQ.length > 0) {
      const r = rowQ.pop() as number;
      rowDirty[r] = 0;
      const forced = solveLine(puz.rows[r], rowKnown(puz, grid, r));
      if (forced === undefined) return "budget";
      if (forced === null) return "bad";
      for (let x = 0; x < W; x++) {
        if (forced[x] !== -1 && grid[r * W + x] === -1) {
          grid[r * W + x] = forced[x];
          if (!colDirty[x]) {
            colDirty[x] = 1;
            colQ.push(x);
          }
        }
      }
    }
    while (colQ.length > 0) {
      const c = colQ.pop() as number;
      colDirty[c] = 0;
      const forced = solveLine(puz.cols[c], colKnown(puz, grid, c));
      if (forced === undefined) return "budget";
      if (forced === null) return "bad";
      for (let y = 0; y < H; y++) {
        if (forced[y] !== -1 && grid[y * W + c] === -1) {
          grid[y * W + c] = forced[y];
          if (!rowDirty[y]) {
            rowDirty[y] = 1;
            rowQ.push(y);
          }
        }
      }
    }
  }
  return "ok";
}

function countUnknown(grid: Int8Array): number {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === -1) n++;
  return n;
}

// One probing round: try both values of chosen unknown cells; adopt
// failed-literal forces (one side contradicts) and consensus agreements
// (both trials force the same value elsewhere). Returns true on progress.
function probeRound(puz: Puzzle, grid: Int8Array): boolean {
  const W = puz.W;
  const H = puz.H;
  const rowU = new Int32Array(H);
  const colU = new Int32Array(W);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === -1) {
        rowU[y]++;
        colU[x]++;
      }
    }
  }
  const cands: number[] = [];
  for (let i = 0; i < grid.length; i++) if (grid[i] === -1) cands.push(i);
  cands.sort((a, b) => {
    const sa = rowU[Math.floor(a / W)] + colU[a % W];
    const sb = rowU[Math.floor(b / W)] + colU[b % W];
    return sa !== sb ? sa - sb : a - b;
  });
  const maxTrials = 4000;
  let trials = 0;
  let progress = false;
  for (const cell of cands) {
    if (trials >= maxTrials) break;
    if (grid[cell] !== -1) continue;
    if (work > workLimit * 0.6) break;
    const results: (Int8Array | null)[] = [];
    let contradiction = -1;
    for (const v of [1, 0]) {
      trials++;
      const trial = grid.slice();
      trial[cell] = v;
      const st = propagate(puz, trial, [cell]);
      if (st === "bad") {
        contradiction = v;
        break;
      }
      if (st === "budget") {
        results.push(null);
        continue;
      }
      results.push(trial);
    }
    if (contradiction !== -1) {
      grid[cell] = 1 - contradiction;
      progress = true;
      if (propagate(puz, grid, [cell]) !== "ok") return progress;
      continue;
    }
    if (results.length === 2 && results[0] !== null && results[1] !== null) {
      const t0 = results[0] as Int8Array;
      const t1 = results[1] as Int8Array;
      const adoptedCells: number[] = [];
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === -1 && t0[i] !== -1 && t0[i] === t1[i]) {
          grid[i] = t0[i];
          adoptedCells.push(i);
        }
      }
      if (adoptedCells.length > 0) {
        progress = true;
        if (propagate(puz, grid, adoptedCells) !== "ok") return progress;
      }
    }
  }
  return progress;
}

// Pick the unknown cell on the most-constrained lines: score each unknown
// cell by its row's plus its column's unknown count and take the minimum,
// tie-broken by index, so DFS branches where the puzzle is tightest in
// both directions at once.
function pickCell(puz: Puzzle, grid: Int8Array): number {
  const W = puz.W;
  const H = puz.H;
  const rowU = new Int32Array(H);
  const colU = new Int32Array(W);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === -1) {
        rowU[y]++;
        colU[x]++;
      }
    }
  }
  let best = -1;
  let bestScore = Infinity;
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === -1) {
      const s = rowU[Math.floor(i / W)] + colU[i % W];
      if (s < bestScore) {
        bestScore = s;
        best = i;
      }
    }
  }
  return best;
}

// Count consistent placements of a line, capped at cap+1. Capping only
// shrinks values, so a computed count above cap proves the true count is
// above cap too; a computed count at or below cap is verified later by
// enumeration before it is used.
function countPlacements(clues: number[], known: Int8Array, cap: number): number {
  const n = known.length;
  const k = clues.length;
  const key = clues.join(",") + "|" + known.join("");
  const hit = countCache.get(key);
  if (hit !== undefined) return hit;
  const W2 = n + 1;
  work += (k + 1) * W2;
  if (work > workLimit) return cap + 1;
  const cnt = new Float64Array((k + 1) * W2);
  const zp = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) zp[i + 1] = zp[i] + (known[i] === 0 ? 1 : 0);
  const at = (j: number, p: number): number => j * W2 + p;
  cnt[at(0, 0)] = 1;
  for (let p = 1; p <= n; p++) cnt[at(0, p)] = known[p - 1] !== 1 ? cnt[at(0, p - 1)] : 0;
  for (let p = 1; p <= n; p++) {
    for (let j = 1; j <= k; j++) {
      let v = known[p - 1] !== 1 ? cnt[at(j, p - 1)] : 0;
      const c = clues[j - 1];
      if (p - c >= 0 && zp[p] - zp[p - c] === 0) {
        let gap = 0;
        if (p - c - 1 >= 0) gap = known[p - c - 1] !== 1 ? cnt[at(j - 1, p - c - 1)] : 0;
        else gap = cnt[at(j - 1, 0)];
        v += gap;
      }
      cnt[at(j, p)] = v > cap ? cap + 1 : v;
    }
  }
  const result = cnt[at(k, n)] > cap ? cap + 1 : cnt[at(k, n)];
  if (countCache.size > 400000) countCache.clear();
  countCache.set(key, result);
  return result;
}

// Enumerate every consistent placement of a line (full 0/1 arrays).
// Returns null when there are more than `limit` placements.
function enumPlacements(clues: number[], known: Int8Array, limit: number): Int8Array[] | null {
  const n = known.length;
  const k = clues.length;
  const out: Int8Array[] = [];
  const line = new Int8Array(n);
  const sufMin = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) sufMin[j] = sufMin[j + 1] + clues[j] + (j + 1 < k ? 1 : 0);
  function rec(j: number, pos: number): void {
    if (out.length > limit) return;
    if (j === k) {
      for (let t = pos; t < n; t++) if (known[t] === 1) return;
      out.push(line.slice());
      return;
    }
    const c = clues[j];
    const lastStart = n - sufMin[j];
    for (let s = pos; s <= lastStart; s++) {
      let ok = true;
      for (let t = pos; t < s; t++) {
        if (known[t] === 1) {
          ok = false;
          break;
        }
      }
      if (!ok) break;
      for (let t = s; t < s + c; t++) {
        if (known[t] === 0) {
          ok = false;
          break;
        }
      }
      if (!ok) continue;
      if (j + 1 === k) {
        for (let t = s + c; t < n; t++) {
          if (known[t] === 1) {
            ok = false;
            break;
          }
        }
        if (!ok) continue;
      } else if (s + c < n && known[s + c] === 1) {
        continue;
      }
      for (let t = s; t < s + c; t++) line[t] = 1;
      rec(j + 1, s + c + 1);
      for (let t = s; t < s + c; t++) line[t] = 0;
      if (out.length > limit) return;
    }
  }
  rec(0, 0);
  return out.length > limit ? null : out;
}

// Pick the row/column with the fewest consistent placements (2..48) and
// return its placements, so DFS can branch on a whole line at once.
function lineBranch(puz: Puzzle, grid: Int8Array): { isRow: boolean; index: number; placements: Int8Array[]; seedCell: number } | null {
  if (work > workLimit) return null;
  const LIMIT = 48;
  let bestIsRow = true;
  let bestIndex = -1;
  let bestCount = Infinity;
  for (let r = 0; r < puz.H; r++) {
    const known = rowKnown(puz, grid, r);
    let u = 0;
    for (let i = 0; i < known.length; i++) if (known[i] === -1) u++;
    if (u === 0 || u > 24) continue;
    const cnt = countPlacements(puz.rows[r], known, LIMIT);
    if (cnt >= 2 && cnt <= LIMIT && cnt < bestCount) {
      bestIsRow = true;
      bestIndex = r;
      bestCount = cnt;
    }
  }
  for (let c = 0; c < puz.W; c++) {
    const known = colKnown(puz, grid, c);
    let u = 0;
    for (let i = 0; i < known.length; i++) if (known[i] === -1) u++;
    if (u === 0 || u > 24) continue;
    const cnt = countPlacements(puz.cols[c], known, LIMIT);
    if (cnt >= 2 && cnt <= LIMIT && cnt < bestCount) {
      bestIsRow = false;
      bestIndex = c;
      bestCount = cnt;
    }
  }
  if (bestIndex === -1) return null;
  const clues = bestIsRow ? puz.rows[bestIndex] : puz.cols[bestIndex];
  const known = bestIsRow ? rowKnown(puz, grid, bestIndex) : colKnown(puz, grid, bestIndex);
  const placements = enumPlacements(clues, known, LIMIT);
  if (placements === null || placements.length < 2) return null;
  const seedCell = bestIsRow ? bestIndex * puz.W : bestIndex;
  return { isRow: bestIsRow, index: bestIndex, placements, seedCell };
}

function dfs(puz: Puzzle, grid: Int8Array, seeds: number[] | null, depth: number): Int8Array | null | string {
  nodes++;
  if (nodes > nodeLimit || budgetHit) return "budget";
  const st = propagate(puz, grid, seeds === null ? undefined : seeds);
  if (st === "bad") return null;
  if (st === "budget") return "budget";
  const cell = pickCell(puz, grid);
  if (cell === -1) return grid;
  if (depth <= 6) {
    const lb = lineBranch(puz, grid);
    if (lb !== null) {
      const lineCells: number[] = [];
      if (lb.isRow) {
        for (let x = 0; x < puz.W; x++) lineCells.push(lb.index * puz.W + x);
      } else {
        for (let y = 0; y < puz.H; y++) lineCells.push(y * puz.W + lb.index);
      }
      for (const pl of lb.placements) {
        const next = grid.slice();
        if (lb.isRow) {
          for (let x = 0; x < puz.W; x++) next[lb.index * puz.W + x] = pl[x];
        } else {
          for (let y = 0; y < puz.H; y++) next[y * puz.W + lb.index] = pl[y];
        }
        const r = dfs(puz, next, lineCells, depth + 1);
        if (r !== null) return r;
      }
      return null;
    }
  }
  for (const v of [1, 0]) {
    const next = grid.slice();
    next[cell] = v;
    const r = dfs(puz, next, [cell], depth + 1);
    if (r !== null) return r;
  }
  return null;
}

function solvePuzzle(puz: Puzzle): Int8Array {
  work = 0;
  nodes = 0;
  budgetHit = false;
  workLimit = 2000000 + 10000 * puz.W * puz.H;
  nodeLimit = 50000;
  lineCache.clear();
  countCache.clear();
  const grid = new Int8Array(puz.W * puz.H).fill(-1);
  const st = propagate(puz, grid);
  if (st === "ok") {
    for (let round = 0; round < 30; round++) {
      if (countUnknown(grid) === 0) break;
      if (!probeRound(puz, grid)) break;
    }
  }
  if (countUnknown(grid) > 0 && !budgetHit) {
    const r = dfs(puz, grid, null, 0);
    if (r !== null && typeof r !== "string") {
      grid.set(r);
    }
  }
  return grid;
}

function gridToString(puz: Puzzle, grid: Int8Array): string {
  const lines: string[] = [];
  for (let y = 0; y < puz.H; y++) {
    let s = "";
    for (let x = 0; x < puz.W; x++) s += grid[y * puz.W + x] === 1 ? "#" : ".";
    lines.push(s);
  }
  return lines.join("\n") + "\n";
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  const ids = fs.readdirSync(inputDir).filter((d) => /^i\d+$/.test(d)).sort();
  for (const id of ids) {
    const text = fs.readFileSync(path.join(inputDir, id, "puzzle.txt"), "utf8");
    const puz = parsePuzzle(text);
    const grid = solvePuzzle(puz);
    fs.mkdirSync(path.join(outputDir, id), { recursive: true });
    fs.writeFileSync(path.join(outputDir, id, "solution.txt"), gridToString(puz, grid), "utf8");
  }
}

main();
