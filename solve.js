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
 * content matches the old one's and -2 otherwise (a text has at most one bare line).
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
  return { aIds, bIds };
}

/**
 * The edit script between aIds[a0..a1) and bIds[b0..b1) as runs [{ kind, count }], by the reference's
 * Myers search: depth d = number of edits, diagonal k = x - y (x old lines and y new lines consumed).
 * Depth d's furthest points live in a compact array indexed by j with k = -d + 2j; the deletion into
 * (d, j) comes from depth d-1's j-1 and the insertion from its j. Each depth's array is snapshotted
 * into one growing history so the winning path can be retraced with the same choices.
 */
function editRuns(aIds, a0, a1, bIds, b0, b1) {
  const N = a1 - a0;
  const M = b1 - b0;
  if (N === 0) return M === 0 ? [] : [{ kind: INS, count: M }];
  if (M === 0) return [{ kind: DEL, count: N }];

  const maxDepth = N + M;
  let prev = new Int32Array(maxDepth + 1);
  let cur = new Int32Array(maxDepth + 1);
  // History of depth snapshots: depth d occupies d+1 slots starting at d*(d+1)/2.
  let hist = new Int32Array(1 << 16);
  const snapshot = (d, arr) => {
    const off = (d * (d + 1)) / 2;
    const need = off + d + 1;
    if (need > hist.length) {
      let cap = hist.length * 2;
      while (cap < need) cap *= 2;
      const grown = new Int32Array(cap);
      grown.set(hist);
      hist = grown;
    }
    hist.set(arr.subarray(0, d + 1), off);
  };

  // Depth 0: the snake from the very first lines.
  let x = 0;
  let y = 0;
  while (x < N && y < M && aIds[a0 + x] === bIds[b0 + y]) {
    x++;
    y++;
  }
  cur[0] = x;
  snapshot(0, cur);
  let depth = 0;
  if (x !== N || y !== M) {
    const A = aIds.subarray(a0, a1);
    const B = bIds.subarray(b0, b1);
    const targetK = N - M;
    outer: for (let d = 1; d <= maxDepth; d++) {
      const tmp = prev;
      prev = cur;
      cur = tmp;
      // pPrev carries prev[j-1] across iterations (it is the previous iteration's insertion source).
      let pPrev = -1;
      for (let j = 0, k = -d; j <= d; j++, k += 2) {
        const pCur = j < d ? prev[j] : -1;
        // Deletion candidate: from prev[j-1] (diagonal k-1), landing one old line further.
        const delX = pPrev >= 0 && pPrev < N ? pPrev + 1 : -1;
        // Insertion candidate: from prev[j] (diagonal k+1), landing at the same old line.
        const insX = pCur >= 0 && pCur - (k + 1) < M ? pCur : -1;
        pPrev = pCur;
        if (delX < 0 && insX < 0) {
          cur[j] = -1; // no path reaches this diagonal
          continue;
        }
        let cx = delX >= insX ? delX : insX;
        let cy = cx - k;
        while (cx < N && cy < M && A[cx] === B[cy]) {
          cx++;
          cy++;
        }
        cur[j] = cx;
        if (k === targetK && cx === N) {
          depth = d;
          snapshot(d, cur);
          break outer;
        }
      }
      snapshot(d, cur);
    }
  }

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
    const prevOff = ((d - 1) * d) / 2;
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
  const { aIds, bIds } = internLines(a, b);

  // Keep the common prefix, then the common suffix of the lines left.
  let prefix = 0;
  while (prefix < n && prefix < m && aIds[prefix] === bIds[prefix]) prefix++;
  let suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix && aIds[n - 1 - suffix] === bIds[m - 1 - suffix]) suffix++;

  const runs = [];
  if (prefix > 0) runs.push({ kind: KEEP, count: prefix });
  for (const r of editRuns(aIds, prefix, n - suffix, bIds, prefix, m - suffix)) runs.push(r);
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
