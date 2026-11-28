// A fast drop-in for makefun-diff 1.0.0: run(input) returns, for every { old, new } pair of texts,
// exactly the patch string makefun-diff 1.0.0 returns, computed with a leaner search.
//
// The output rule (makefun-diff/1): a text is cut into lines after every "\n" (the only separator; a
// "\r" stays part of its line), and a final line with no "\n" still counts as a line. Two lines match
// only when they are the same code units, newline or its absence included. The shared prefix of lines
// is kept first, then the shared suffix of what remains; between them runs Myers's greedy search from
// the first lines: on each diagonal the path reaching furthest into the old text wins, a deletion wins
// a tie against an insertion, no move passes either text's end, no edge diagonal is pruned, and every
// run of equal lines is followed to its end. The first path to reach both ends is the edit script.
// The patch opens with "makefun-diff/1 old=N new=M hunks=H deleted=D inserted=I", then per hunk a
// line "@ os ol ns nl" and one line per covered line ("=" kept, "-" deleted, "+" inserted); each run
// of changes lists deletions before insertions and shows up to 3 kept lines either side, and two runs
// at most 6 kept lines apart share a hunk. A line ending its text without a newline is written with
// one and followed by a line "%". Identical texts produce the first line alone.
//
// How this implementation gets the same answers faster: lines are interned to small integers once per
// case (so the search compares ints, not strings), and the search keeps its furthest-reaching points
// in typed arrays instead of linked path objects, snapshotting each depth so the winning path can be
// walked back at the end. The choice on every diagonal is the reference's own: furthest into the old
// text, deletion on a tie, moves past a text's end not candidates at all.
//
// The search also skips diagonals that cannot lie on any shortest path. A cheap common subsequence
// (patience-style: lines unique in both texts chained by longest increasing subsequence, gaps filled
// by exact LCS on small gaps) gives an upper bound D_ub on the edit count D. A cell at depth d on
// diagonal k needs at least |targetK - k| further edits to reach the far corner, so cells with
// d + |targetK - k| > D_ub are never on a shortest path, and every kept cell's two predecessors are
// kept too; the furthest points on kept diagonals are therefore exactly the reference's, and so is
// the script. Should the bound ever fail to reach the corner (it cannot when the subsequence is
// genuine), the search reruns unbanded.

// Run kinds inside the edit script.
const KEEP = 0;
const DEL = 1;
const INS = 2;

// Kept lines shown before and after each change run inside a hunk.
const CONTEXT = 3;

/**
 * Split a text into its lines. Returns the parts between "\n" separators plus how many lines the text
 * has and whether its last line is bare (ends the text with no newline). Every line but a bare last
 * one is parts[i] followed by "\n".
 */
function splitText(text) {
  const parts = text.split('\n');
  const tail = parts[parts.length - 1];
  const bare = tail !== '';
  return { parts, count: parts.length - 1 + (bare ? 1 : 0), bare };
}

/**
 * Intern both texts' lines to integer ids in one shared table, so equal lines share an id and the
 * search can compare ints. A bare last line (no newline) is a different line from the same content
 * with one, so bare lines take negative ids: the old text's is -1, the new text's is -1 when its
 * content matches the old one's and -2 otherwise (a text has at most one bare line). Also returns how
 * many distinct regular ids were handed out.
 */
function internLines(a, b) {
  const table = new Map();
  let next = 0;
  const fill = (t, bareId) => {
    const ids = new Int32Array(t.count);
    const regular = t.bare ? t.count - 1 : t.count;
    for (let i = 0; i < regular; i++) {
      const key = t.parts[i];
      let id = table.get(key);
      if (id === undefined) {
        id = next++;
        table.set(key, id);
      }
      ids[i] = id;
    }
    if (t.bare) ids[t.count - 1] = bareId;
    return ids;
  };
  const aIds = fill(a, -1);
  const bBareId = a.bare && b.bare && a.parts[a.count - 1] === b.parts[b.count - 1] ? -1 : -2;
  const bIds = fill(b, bBareId);
  return { aIds, bIds, distinct: next };
}

// DP rows for gapSubseq, reused across calls: prev is refilled with zeros each call, and cur[0]
// (the only slot read before it is written) is reset explicitly, so stale values are never read.
let dpPrev = new Int32Array(256);
let dpCur = new Int32Array(256);

/**
 * Length of a common subsequence of A[a0..a1) and B[b0..b1): exact LCS by DP while the gap is small,
 * else a greedy next-occurrence matching. Either way a genuine common subsequence, which is all the
 * edit-count bound needs.
 */
function gapSubseq(A, a0, a1, B, b0, b1) {
  const n = a1 - a0;
  const m = b1 - b0;
  if (n <= 0 || m <= 0) return 0;
  if (n * m <= 8192) {
    if (dpPrev.length < m + 1) {
      dpPrev = new Int32Array((m + 1) * 2);
      dpCur = new Int32Array((m + 1) * 2);
    }
    let prev = dpPrev.fill(0, 0, m + 1);
    let cur = dpCur;
    cur[0] = 0;
    for (let i = 1; i <= n; i++) {
      const av = A[a0 + i - 1];
      for (let j = 1; j <= m; j++) {
        cur[j] = av === B[b0 + j - 1] ? prev[j - 1] + 1 : prev[j] >= cur[j - 1] ? prev[j] : cur[j - 1];
      }
      const tmp = prev;
      prev = cur;
      cur = tmp;
    }
    return prev[m];
  }
  const pos = new Map();
  for (let j = b0; j < b1; j++) {
    const id = B[j];
    let arr = pos.get(id);
    if (arr === undefined) pos.set(id, (arr = []));
    arr.push(j);
  }
  let last = b0 - 1;
  let len = 0;
  for (let i = a0; i < a1; i++) {
    const arr = pos.get(A[i]);
    if (arr === undefined) continue;
    let lo = 0;
    let hi = arr.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (arr[mid] <= last) lo = mid + 1;
      else hi = mid;
    }
    if (lo < arr.length) {
      len++;
      last = arr[lo];
    }
  }
  return len;
}

/**
 * An upper bound on the edit count between A and B (whole arrays): N + M - 2L for a common
 * subsequence of length L built patience-style — lines occurring once in each text, chained by a
 * longest increasing subsequence of their B positions, with each gap between anchors filled by
 * gapSubseq. Ids run from -2 up, so counting arrays are indexed by id + 2.
 */
function upperBound(A, B, distinct) {
  const N = A.length;
  const M = B.length;
  const size = distinct + 2;
  const cntA = new Int32Array(size);
  const cntB = new Int32Array(size);
  for (let i = 0; i < N; i++) cntA[A[i] + 2]++;
  // One pass over B counts it and records each id's last position; posB is only read for ids
  // counted once, where last and only position coincide.
  const posB = new Int32Array(size);
  for (let j = 0; j < M; j++) {
    const id = B[j] + 2;
    cntB[id]++;
    posB[id] = j;
  }
  const seqB = new Int32Array(N);
  const seqA = new Int32Array(N);
  let seqLen = 0;
  for (let i = 0; i < N; i++) {
    const id = A[i] + 2;
    if (cntA[id] === 1 && cntB[id] === 1) {
      seqB[seqLen] = posB[id];
      seqA[seqLen] = i;
      seqLen++;
    }
  }
  const tails = new Int32Array(seqLen);
  const tailIdx = new Int32Array(seqLen);
  let tailsLen = 0;
  const parent = new Int32Array(seqLen).fill(-1);
  for (let i = 0; i < seqLen; i++) {
    const x = seqB[i];
    let lo = 0;
    let hi = tailsLen;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (tails[mid] < x) lo = mid + 1;
      else hi = mid;
    }
    tails[lo] = x;
    tailIdx[lo] = i;
    if (lo === tailsLen) tailsLen++;
    parent[i] = lo > 0 ? tailIdx[lo - 1] : -1;
  }
  let len = 0;
  let pa = -1;
  let pb = -1;
  if (tailsLen > 0) {
    const anchors = [];
    for (let i = tailIdx[tailsLen - 1]; i !== -1; i = parent[i]) anchors.push(i);
    for (let t = anchors.length - 1; t >= 0; t--) {
      const ai = anchors[t];
      const ga = seqA[ai];
      const gb = seqB[ai];
      if (ga > pa + 1 && gb > pb + 1) len += gapSubseq(A, pa + 1, ga, B, pb + 1, gb);
      len += 1;
      pa = ga;
      pb = gb;
    }
  }
  if (N > pa + 1 && M > pb + 1) len += gapSubseq(A, pa + 1, N, B, pb + 1, M);
  return N + M - 2 * len;
}

/**
 * The edit script between A and B (whole arrays) as runs [{ kind, count }], by the reference's Myers
 * search: depth d = number of edits, diagonal k = x - y (x old lines and y new lines consumed).
 * Depth d's furthest points are snapshotted into one growing history holding only the band cells,
 * depth d's row at bandOff[d] indexed by j - jLo(d) with k = -d + 2j; the deletion into (d, j)
 * comes from depth d-1's j-1 and the insertion from its j, so the winning path can be retraced
 * with the same choices. Only diagonals with d + |targetK - k| <= dUb are computed (in j terms:
 * d + c1 <= j <= c2); the rest cannot lie on a shortest path. A diagonal no path reaches holds
 * UNREACHED, a value so large that both move checks reject it without a separate test. Returns
 * null when the corner is not reached within dUb.
 */
const UNREACHED = 0x3fffffff;

// Snapshot buffers reused across runs: every slot the search or the backtrack reads was written
// earlier in the same run, so stale values left by a previous case are never observed, and the
// multi-megabyte history is allocated once instead of per case. When N + M <= 65534 every stored
// point fits a Uint16 and UNREACHED truncates to 0xFFFF, which both move checks still reject
// (65535 < N is false, and 65535 - (k + 1) < M is false for every k <= N), so the history is kept
// in 16 bits; larger inputs use 32 bits.
let histScratch = new Int32Array(1 << 16);
let histScratch16 = new Uint16Array(1 << 16);

// The search's two rolling rows, reused across runs: depth d writes only its band [jLo, jHi],
// and depth d + 1 reads only that band (plus slot jLo - 1 when jLo > 0, which the band's own
// lower edge guarantees was written), so stale values outside the band are never observed.
let rowScratchA = new Int32Array(1024);
let rowScratchB = new Int32Array(1024);

// Band row offsets for the compact history, reused across runs (rewritten each call).
let bandOffScratch = new Int32Array(1024);

function searchRuns(A, B, dUb) {
  const N = A.length;
  const M = B.length;
  const targetK = N - M;
  const c1 = Math.ceil((targetK - dUb) / 2);
  const c2 = Math.floor((targetK + dUb) / 2);
  const maxDepth = N + M;
  // History of depth snapshots, band cells only: depth d's row starts at bandOff[d] and holds
  // jHi - jLo + 1 points. Sized for dUb when that is sane, else grown on demand.
  if (bandOffScratch.length < dUb + 2) bandOffScratch = new Int32Array(dUb + 2);
  const bandOff = bandOffScratch;
  bandOff[0] = 0;
  for (let d = 0; d <= dUb; d++) {
    const lo = Math.max(0, d + c1);
    const hi = Math.min(d, c2);
    bandOff[d + 1] = bandOff[d] + Math.max(0, hi - lo + 1);
  }
  const histSize = bandOff[dUb + 1];
  const use16 = N + M <= 65534;
  let hist = use16 ? histScratch16 : histScratch;
  if (histSize <= 1 << 26 && histSize > hist.length) {
    hist = new (use16 ? Uint16Array : Int32Array)(histSize);
    if (use16) histScratch16 = hist;
    else histScratch = hist;
  }
  if (rowScratchA.length < dUb + 2) {
    rowScratchA = new Int32Array(dUb + 2);
    rowScratchB = new Int32Array(dUb + 2);
  }
  let prev = rowScratchA;
  let cur = rowScratchB;
  // Sentinel-padded copies so a snake needs no bounds checks: the pad ids differ from every real
  // id (>= -2) and from each other, so a snake always stops at a text's end.
  const Ap = new Int32Array(N + 1);
  Ap.set(A);
  Ap[N] = -3;
  const Bp = new Int32Array(M + 1);
  Bp.set(B);
  Bp[M] = -4;

  // Depth 0: the snake from the very first lines.
  let x = 0;
  while (Ap[x] === Bp[x]) x++;
  prev[0] = x;
  hist[0] = x;
  let depth = -1;
  if (x === N && x === M) {
    depth = 0;
  } else {
    outer: for (let d = 1; d <= maxDepth; d++) {
      const jLo = Math.max(0, d + c1);
      const jHi = Math.min(d, c2);
      if (jLo > jHi) break; // band exhausted: dUb was below the true edit count
      if (bandOff[d] + (jHi - jLo + 1) > hist.length) {
        let cap = hist.length * 2;
        while (cap < bandOff[d] + (jHi - jLo + 1)) cap *= 2;
        const grown = new (use16 ? Uint16Array : Int32Array)(cap);
        grown.set(hist);
        hist = grown;
        if (use16) histScratch16 = hist;
        else histScratch = hist;
      }
      // The j whose diagonal is the target diagonal, when parity allows one this depth.
      const jT = (targetK + d) % 2 === 0 ? (targetK + d) / 2 : -1;
      // pPrev carries the previous depth's j-1 point across iterations (the next deletion source).
      let pPrev = jLo > 0 ? prev[jLo - 1] : UNREACHED;
      // Insertion from prev[j] is valid while pCur - (k + 1) < M, i.e. pCur < limK; limK grows by
      // 2 as k does, so the test needs no per-cell subtraction.
      let limK = M - d + 2 * jLo + 1;
      for (let j = jLo, k = -d + 2 * jLo; j <= jHi; j++, k += 2, limK += 2) {
        const pCur = j < d ? prev[j] : UNREACHED;
        // Deletion candidate: from prev[j-1] (diagonal k-1), landing one old line further.
        const delX = pPrev < N ? pPrev + 1 : -1;
        // Insertion candidate: from prev[j] (diagonal k+1), landing at the same old line.
        const insX = pCur < limK ? pCur : -1;
        pPrev = pCur;
        if (delX < 0 && insX < 0) {
          cur[j] = UNREACHED; // no path reaches this diagonal
          continue;
        }
        let cx = delX >= insX ? delX : insX;
        while (Ap[cx] === Bp[cx - k]) cx++;
        cur[j] = cx;
        if (j === jT && cx === N) {
          depth = d;
          break outer;
        }
      }
      // Snapshot the finished row for the backtrack (which never reads the winning depth's row).
      hist.set(cur.subarray(jLo, jHi + 1), bandOff[d]);
      const tmp = prev;
      prev = cur;
      cur = tmp;
    }
  }
  if (depth < 0) return null;

  // Walk the winning path back from (depth, diagonal N-M, x = N), re-deriving each step's choice from
  // the snapshots with the same furthest-into-old, deletion-on-tie rule, and collecting ops in reverse.
  const revKinds = [];
  const revCounts = [];
  const emit = (kind, count) => {
    if (count <= 0) return;
    const last = revKinds.length - 1;
    if (last >= 0 && revKinds[last] === kind) revCounts[last] += count;
    else {
      revKinds.push(kind);
      revCounts.push(count);
    }
  };
  let d = depth;
  let k = N - M;
  let j = (k + d) / 2;
  x = N;
  while (d > 0) {
    // Virtual row offset: hist[prevOff + j'] is depth d-1's point at diagonal index j'.
    const prevOff = bandOff[d - 1] - Math.max(0, d - 1 + c1);
    let delX = -1;
    if (j > 0) {
      const px = hist[prevOff + j - 1];
      if (px >= 0 && px < N) delX = px + 1;
    }
    let insX = -1;
    if (j < d) {
      const px = hist[prevOff + j];
      if (px >= 0 && px - (k + 1) < M) insX = px;
    }
    if (delX >= insX) {
      emit(KEEP, x - delX);
      emit(DEL, 1);
      x = hist[prevOff + j - 1];
      j = j - 1;
      k = k - 1;
    } else {
      emit(KEEP, x - insX);
      emit(INS, 1);
      x = hist[prevOff + j];
      k = k + 1;
    }
    d--;
  }
  emit(KEEP, x); // the depth-0 snake
  const runs = [];
  for (let i = revKinds.length - 1; i >= 0; i--) runs.push({ kind: revKinds[i], count: revCounts[i] });
  return runs;
}

/** The edit script between aIds[a0..a1) and bIds[b0..b1) as runs [{ kind, count }]. */
function editRuns(aIds, a0, a1, bIds, b0, b1, distinct) {
  const N = a1 - a0;
  const M = b1 - b0;
  if (N === 0) return M === 0 ? [] : [{ kind: INS, count: M }];
  if (M === 0) return [{ kind: DEL, count: N }];
  const A = aIds.subarray(a0, a1);
  const B = bIds.subarray(b0, b1);
  let dUb = N + M;
  if (N + M > 256) dUb = Math.max(Math.abs(N - M), upperBound(A, B, distinct));
  const runs = searchRuns(A, B, dUb);
  // A genuine common subsequence makes dUb >= the true edit count, so this never triggers; it is
  // the unbanded search as a safety net.
  return runs !== null ? runs : searchRuns(A, B, N + M);
}

/** One line as the patch writes it: op, content, newline, plus a "%" line when the line was bare. */
function patchLine(op, text, index, count, bare) {
  const content = text.parts[index];
  if (bare && index === count - 1) return `${op}${content}\n%\n`;
  return `${op}${content}\n`;
}

/** makefun-diff 1.0.0's answer for one case's input { old, new }. */
export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  const a = splitText(input.old);
  const b = splitText(input.new);
  const n = a.count;
  const m = b.count;
  const { aIds, bIds, distinct } = internLines(a, b);

  // Keep the common prefix, then the common suffix of the lines left.
  let prefix = 0;
  while (prefix < n && prefix < m && aIds[prefix] === bIds[prefix]) prefix++;
  let suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix && aIds[n - 1 - suffix] === bIds[m - 1 - suffix]) suffix++;

  const runs = [];
  if (prefix > 0) runs.push({ kind: KEEP, count: prefix });
  for (const r of editRuns(aIds, prefix, n - suffix, bIds, prefix, m - suffix, distinct)) runs.push(r);
  if (suffix > 0) runs.push({ kind: KEEP, count: suffix });

  // Fold the runs into change records: each a stretch of deletions and insertions between kept lines,
  // at old line o and new line p.
  const changes = [];
  let o = 0;
  let p = 0;
  let deleted = 0;
  let inserted = 0;
  for (const r of runs) {
    if (r.kind === KEEP) {
      o += r.count;
      p += r.count;
      continue;
    }
    let c = changes[changes.length - 1];
    if (c === undefined || c.o + c.dels !== o || c.p + c.ins !== p) {
      c = { o, p, dels: 0, ins: 0 };
      changes.push(c);
    }
    if (r.kind === DEL) {
      c.dels += r.count;
      o += r.count;
      deleted += r.count;
    } else {
      c.ins += r.count;
      p += r.count;
      inserted += r.count;
    }
  }

  // Group changes into hunks: two changes at most 2*CONTEXT kept lines apart share one.
  const hunks = [];
  for (const c of changes) {
    const h = hunks[hunks.length - 1];
    const prevChange = h === undefined ? undefined : h[h.length - 1];
    if (prevChange !== undefined && c.o - (prevChange.o + prevChange.dels) <= 2 * CONTEXT) h.push(c);
    else hunks.push([c]);
  }

  const out = [`makefun-diff/1 old=${n} new=${m} hunks=${hunks.length} deleted=${deleted} inserted=${inserted}\n`];
  for (const h of hunks) {
    const first = h[0];
    const last = h[h.length - 1];
    const oldStart = Math.max(0, first.o - CONTEXT);
    const newStart = first.p - (first.o - oldStart);
    const after = Math.min(CONTEXT, n - (last.o + last.dels));
    const oldEnd = last.o + last.dels + after;
    const newEnd = last.p + last.ins + after;
    out.push(`@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`);
    let at = oldStart;
    for (const c of h) {
      for (; at < c.o; at++) out.push(patchLine('=', a, at, n, a.bare));
      for (let i = 0; i < c.dels; i++) out.push(patchLine('-', a, c.o + i, n, a.bare));
      for (let i = 0; i < c.ins; i++) out.push(patchLine('+', b, c.p + i, m, b.bare));
      at = c.o + c.dels;
    }
    for (; at < oldEnd; at++) out.push(patchLine('=', a, at, n, a.bare));
  }
  return out.join('');
}
