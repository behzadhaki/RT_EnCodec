/* groups.js — sorts a clip into at most N recurring phoneme sequences, using
 * only the clip's own frame scores and no predefined categories.
 *
 * groupHits()       onsets give the timing; hits whose scores unfold alike over
 *                   the next 120 ms share a group (k-means). They are compared
 *                   phoneme by phoneme, or on the phoneme map.
 * groupSequences()  no onsets: each group is a short template whose last frame
 *                   may be held, and segment boundaries are where the best path
 *                   through the clip enters a template. Much looser timing. */
import { SPECIAL, FRAME_S, CENTRE_S, frameEdge, mapPlaces } from './phonemes.js';

const STEPS = 4;          // 80 ms
const MIN_STEPS = 3;      // shortest segment, in frames
const ENTER_COST = 1;     // in units of the mean squared frame size; higher = fewer segments
const DIMS = 20;          // principal components kept
const RESTARTS = 12, ROUNDS = 25;

// Small seeded generator, so the same clip always gives the same groups.
function random(seed) {
  let s = seed + 1;
  return () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Blank-free scores, square-rooted, reduced to DIMS dimensions and scaled to
// a mean squared length of 1. Returns Float64Array[nFrames * DIMS].
function features({ probs, nFrames: T, vocab }) {
  const V = vocab.length, N = V - SPECIAL, x = new Float64Array(T * N), mean = new Float64Array(N);
  for (let t = 0; t < T; t++) {
    let sum = 1e-12;
    for (let k = 0; k < N; k++) sum += probs[t * V + SPECIAL + k];
    for (let k = 0; k < N; k++) mean[k] += (x[t * N + k] = Math.sqrt(probs[t * V + SPECIAL + k] / sum)) / T;
  }
  for (let t = 0; t < T; t++) for (let k = 0; k < N; k++) x[t * N + k] -= mean[k];

  // principal directions by subspace iteration
  const rnd = random(0), basis = Float64Array.from({ length: DIMS * N }, () => rnd() - 0.5);
  const out = new Float64Array(T * DIMS);
  const project = () => {
    for (let t = 0; t < T; t++) for (let d = 0; d < DIMS; d++) {
      let s = 0;
      for (let k = 0; k < N; k++) s += x[t * N + k] * basis[d * N + k];
      out[t * DIMS + d] = s;
    }
  };
  const orthonormalise = () => {
    for (let d = 0; d < DIMS; d++) {
      for (let e = 0; e < d; e++) {
        let dot = 0;
        for (let k = 0; k < N; k++) dot += basis[d * N + k] * basis[e * N + k];
        for (let k = 0; k < N; k++) basis[d * N + k] -= dot * basis[e * N + k];
      }
      let len = 0;
      for (let k = 0; k < N; k++) len += basis[d * N + k] ** 2;
      len = Math.sqrt(len) || 1;
      for (let k = 0; k < N; k++) basis[d * N + k] /= len;
    }
  };
  orthonormalise();
  for (let i = 0; i < 15; i++) {
    project();
    basis.fill(0);
    for (let t = 0; t < T; t++) for (let d = 0; d < DIMS; d++) {
      const a = out[t * DIMS + d];
      for (let k = 0; k < N; k++) basis[d * N + k] += a * x[t * N + k];
    }
    orthonormalise();
  }
  project();
  let power = 0;
  for (const v of out) power += v * v / T;
  const scale = 1 / Math.sqrt(power || 1);
  return out.map((v) => v * scale);
}

function frameCosts(x, T, model, S) {
  const cost = new Float64Array(T * S);
  for (let t = 0; t < T; t++) for (let s = 0; s < S; s++) {
    let sum = 0;
    for (let d = 0; d < DIMS; d++) sum += (x[t * DIMS + d] - model[s * DIMS + d]) ** 2;
    cost[t * S + s] = sum;
  }
  return cost;
}

// Cheapest path through the templates. State s = group * STEPS + step.
function decode(x, T, model, S) {
  const cost = frameCosts(x, T, model, S), back = new Int32Array(T * S);
  let now = new Float64Array(S), next = new Float64Array(S);
  for (let s = 0; s < S; s++) now[s] = s % STEPS ? 1e9 : cost[s];
  for (let t = 1; t < T; t++) {
    let exit = 0, exitCost = Infinity;
    for (let s = 0; s < S; s++) if (s % STEPS >= MIN_STEPS - 1 && now[s] < exitCost) { exitCost = now[s]; exit = s; }
    for (let s = 0; s < S; s++) {
      const step = s % STEPS;
      let from = step ? s - 1 : exit, c = step ? now[s - 1] : exitCost + ENTER_COST;
      if (step === STEPS - 1 && now[s] < c) { c = now[s]; from = s; }
      next[s] = c + cost[t * S + s];
      back[t * S + s] = from;
    }
    [now, next] = [next, now];
  }
  const path = new Int32Array(T);
  let total = Infinity;
  for (let s = 0; s < S; s++) if (now[s] < total) { total = now[s]; path[T - 1] = s; }
  for (let t = T - 1; t > 0; t--) path[t - 1] = back[t * S + path[t]];
  return { path, total, cost };
}

// Picks K well-spread stretches of the clip as starting templates.
function seedTemplates(x, T, K, rnd) {
  const starts = T - STEPS + 1, size = STEPS * DIMS, nearest = new Float64Array(starts).fill(Infinity);
  const model = new Float64Array(K * size);
  let pick = Math.floor(rnd() * starts);
  for (let k = 0; k < K; k++) {
    model.set(x.subarray(pick * DIMS, pick * DIMS + size), k * size);
    let sum = 0;
    for (let i = 0; i < starts; i++) {
      let dist = 0;
      for (let d = 0; d < size; d++) dist += (x[i * DIMS + d] - x[pick * DIMS + d]) ** 2;
      sum += nearest[i] = Math.min(nearest[i], dist);
    }
    let r = rnd() * sum;
    for (pick = 0; pick < starts - 1 && (r -= nearest[pick]) > 0;) pick++;
  }
  return model;
}

// Likeliest symbol at each step after the given frames, averaged, blank ignored.
function typicalSymbols({ probs, nFrames: T, vocab }, starts) {
  const V = vocab.length, out = [];
  for (let j = 0; j < STEPS; j++) {
    const sum = new Float64Array(V);
    for (const t of starts) {
      if (t + j >= T) continue;
      let total = 1e-12;
      for (let k = SPECIAL; k < V; k++) total += probs[(t + j) * V + k];
      for (let k = SPECIAL; k < V; k++) sum[k] += probs[(t + j) * V + k] / total;
    }
    const symbol = vocab[sum.indexOf(Math.max(...sum))];
    if (symbol !== out.at(-1)) out.push(symbol);
  }
  return out;
}

// How much each frame resembles each group, adding up to 1 per frame: the
// distance to the closest step of the group's pattern, softened by the clip's
// usual distance. Returns Float32Array[frames * K].
const SOFT = 0.3;         // lower = more decided
function groupShares(x, model, K, steps) {
  const D = model.length / K / steps, T = x.length / D, dist = new Float64Array(T * K), out = new Float32Array(T * K);
  let usual = 0;
  for (let t = 0; t < T; t++) {
    let least = Infinity;
    for (let k = 0; k < K; k++) {
      let min = Infinity;
      for (let j = 0; j < steps; j++) {
        let sum = 0;
        for (let d = 0; d < D; d++) sum += (x[t * D + d] - model[(k * steps + j) * D + d]) ** 2;
        min = Math.min(min, sum);
      }
      dist[t * K + k] = min;
      least = Math.min(least, min);
    }
    usual += least / T;
  }
  for (let t = 0; t < T; t++) {
    const row = dist.subarray(t * K, (t + 1) * K), least = Math.min(...row), w = row.map((d) => Math.exp((least - d) / (SOFT * usual + 1e-12)));
    const total = w.reduce((a, b) => a + b, 0);
    for (let k = 0; k < K; k++) out[t * K + k] = w[k] / total;
  }
  return out;
}
// Puts the columns of a frames * K table in the order groups are numbered.
function reorder(table, K, number) {
  const T = table.length / K, G = number.size, out = new Float32Array(T * G);
  for (const [k, g] of number) for (let t = 0; t < T; t++) out[t * G + g] = table[t * K + k];
  return out;
}

const HIT_STEPS = 6;      // 120 ms from each onset

// Blank-free share of each place on the map ([[symbol, x, y], ...]) per frame.
function placeShares({ probs, nFrames: T, vocab }, map) {
  const V = vocab.length, N = map.length, to = mapPlaces(vocab, map), out = new Float64Array(T * N);
  for (let t = 0; t < T; t++) {
    let sum = 1e-12;
    for (let k = SPECIAL; k < V; k++) {
      sum += probs[t * V + k];
      if (to[k] >= 0) out[t * N + to[k]] += probs[t * V + k];
    }
    for (let i = 0; i < N; i++) out[t * N + i] /= sum;
  }
  return out;
}

const GLOW = 0.06;        // blur as a share of the map's width
// Square-rooted shares spread over the map, so near phonemes count as similar.
function glowFeatures(scores, map) {
  const T = scores.nFrames, N = map.length, share = placeShares(scores, map).map(Math.sqrt), out = new Float64Array(T * N);
  const near = map.map(([, x, y]) => map.map(([, a, b]) => Math.exp(-((x - a) ** 2 + (y - b) ** 2) / (2 * GLOW ** 2))));
  for (let t = 0; t < T; t++) for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) out[t * N + i] += near[i][j] * share[t * N + j];
  return out;
}

// Splits the map's places into at most K areas around where this clip's
// probability lies (weighted k-means). Returns the area of each place.
function mapAreas(map, weight, K) {
  const N = map.length, dist = (i, [x, y]) => (map[i][1] - x) ** 2 + (map[i][2] - y) ** 2;
  let best = null;
  for (let r = 0; r < 30; r++) {
    const rnd = random(r + 1), nearest = new Float64Array(N).fill(Infinity);
    let centres = [], pick = Math.floor(rnd() * N), last = Infinity;
    for (let k = 0; k < K; k++) {
      centres.push(map[pick].slice(1));
      let sum = 0;
      for (let i = 0; i < N; i++) { nearest[i] = Math.min(nearest[i], dist(i, centres[k])); sum += nearest[i] * weight[i]; }
      let left = rnd() * sum;
      for (pick = 0; pick < N - 1 && (left -= nearest[pick] * weight[pick]) > 0;) pick++;
    }
    for (let round = 0; round < 40; round++) {
      let total = 0;
      const area = map.map((_, i) => {
        const d = centres.map((c) => dist(i, c)), min = Math.min(...d);
        total += min * weight[i];
        return d.indexOf(min);
      });
      if (!best || total < best.total) best = { total, area };
      if (total > last - 1e-12) break;
      last = total;
      centres = centres.map((c, k) => {
        let w = 0, x = 0, y = 0;
        area.forEach((a, i) => { if (a === k) { w += weight[i]; x += weight[i] * map[i][1]; y += weight[i] * map[i][2]; } });
        return w ? [x / w, y / w] : c;
      });
    }
  }
  return best.area;
}

/* Same result as groupSequences(), with one segment per onset (times in
 * seconds, ascending), lasting until the next. `by` is how hits are compared:
 *   phonemes  every phoneme on its own
 *   glow      by their glow on the phoneme map, so near phonemes count as similar
 *   areas     the map is split into areas, and a hit belongs to the area holding
 *             most of its probability. The result then has `areas`: the group of
 *             each place on the map, or null where no hit landed. */
export function groupHits(scores, onsets, maxGroups, { by = 'phonemes', map } = {}) {
  const T = scores.nFrames, n = onsets.length, K = Math.min(maxGroups, n), J = HIT_STEPS;
  if (T < 2 || !n) return { segments: [], groups: [], shares: new Float32Array(0) };
  const x = by === 'phonemes' ? features(scores) : by === 'glow' ? glowFeatures(scores, map) : placeShares(scores, map);
  const DIMS = x.length / T;

  // Scores read at exact times after each onset, so the 20 ms frame grid
  // doesn't matter. `has` marks steps that come before the next hit.
  const hits = new Float64Array(n * J * DIMS), has = new Uint8Array(n * J);
  onsets.forEach((t, h) => {
    for (let j = 0; j < J; j++) {
      const at = t + j * FRAME_S;
      if (j > 1 && at > (onsets[h + 1] ?? Infinity) - 0.01) break;
      const pos = Math.max(0, Math.min(T - 1, (at - CENTRE_S) / FRAME_S)), f = Math.min(T - 2, Math.floor(pos)), w = pos - f;
      has[h * J + j] = 1;
      for (let d = 0; d < DIMS; d++) hits[(h * J + j) * DIMS + d] = x[f * DIMS + d] * (1 - w) + x[(f + 1) * DIMS + d] * w;
    }
  });
  const distance = (h, model, k) => {
    let sum = 0, steps = 0;
    for (let j = 0; j < J; j++) {
      if (!has[h * J + j]) continue;
      steps++;
      for (let d = 0; d < DIMS; d++) sum += (hits[(h * J + j) * DIMS + d] - model[(k * J + j) * DIMS + d]) ** 2;
    }
    return sum / steps;
  };

  let best = null, areas = null;
  if (by === 'areas') {
    const mean = onsets.map((_, h) => {
      const sum = new Float64Array(DIMS);
      let steps = 0;
      for (let j = 0; j < J; j++) if (has[h * J + j]) { steps++; for (let d = 0; d < DIMS; d++) sum[d] += hits[(h * J + j) * DIMS + d]; }
      return sum.map((v) => v / steps);
    });
    areas = mapAreas(map, map.map((_, i) => mean.reduce((a, m) => a + m[i], 1e-9)), K);
    const table = new Float64Array(T * K);
    for (let t = 0; t < T; t++) {
      let sum = 1e-12;
      for (let i = 0; i < DIMS; i++) { table[t * K + areas[i]] += x[t * DIMS + i]; sum += x[t * DIMS + i]; }
      for (let k = 0; k < K; k++) table[t * K + k] /= sum;
    }
    best = { group: [], fit: [], table };
    for (const m of mean) {
      const held = new Float64Array(K);
      m.forEach((v, i) => { held[areas[i]] += v; });
      const most = Math.max(...held);
      best.group.push(held.indexOf(most));
      best.fit.push(1 - most);
    }
  }
  for (let r = 0; r < 30 && !areas; r++) {
    // start from well-spread hits
    const rnd = random(r + 1), model = new Float64Array(K * J * DIMS), nearest = new Float64Array(n).fill(Infinity);
    let pick = Math.floor(rnd() * n);
    for (let k = 0; k < K; k++) {
      model.set(hits.subarray(pick * J * DIMS, (pick + 1) * J * DIMS), k * J * DIMS);
      let sum = 0;
      for (let h = 0; h < n; h++) sum += nearest[h] = Math.min(nearest[h], distance(h, model, k));
      let left = rnd() * sum;
      for (pick = 0; pick < n - 1 && (left -= nearest[pick]) > 0;) pick++;
    }
    let last = Infinity;
    for (let round = 0; round < 40; round++) {
      const fit = new Float64Array(n);
      const group = onsets.map((_, h) => {
        let g = 0;
        fit[h] = Infinity;
        for (let k = 0; k < K; k++) { const c = distance(h, model, k); if (c < fit[h]) { fit[h] = c; g = k; } }
        return g;
      });
      const total = fit.reduce((a, b) => a + b, 0);
      if (!best || total < best.total) best = { total, group, fit, model: model.slice() };
      if (total > last - 1e-9) break;
      last = total;
      const sum = new Float64Array(model.length), count = new Float64Array(K * J);
      for (let h = 0; h < n; h++) for (let j = 0; j < J; j++) {
        if (!has[h * J + j]) continue;
        count[group[h] * J + j]++;
        for (let d = 0; d < DIMS; d++) sum[(group[h] * J + j) * DIMS + d] += hits[(h * J + j) * DIMS + d];
      }
      for (let c = 0; c < count.length; c++) if (count[c]) for (let d = 0; d < DIMS; d++) model[c * DIMS + d] = sum[c * DIMS + d] / count[c];
    }
  }

  const number = new Map(), clipEnd = frameEdge(T);
  const segments = onsets.map((t, h) => {
    if (!number.has(best.group[h])) number.set(best.group[h], number.size);
    return { t, end: onsets[h + 1] ?? Math.max(t, clipEnd), group: number.get(best.group[h]) };
  });
  const groups = [...number.values()].map((g) => {
    const members = segments.flatMap((s, i) => s.group === g ? [i] : []);
    return {
      count: members.length,
      example: mostTypical(members, (i) => segments[i].end - segments[i].t, (i) => best.fit[i]),
      symbols: typicalSymbols(scores, members.map((i) => Math.max(0, Math.round((segments[i].t - CENTRE_S) / FRAME_S)))),
    };
  });
  const shares = reorder(best.table || groupShares(x, best.model, K, J), K, number);
  return { segments, groups, shares, ...(areas && { areas: areas.map((a) => number.get(a) ?? null) }) };
}

// The best-fitting member, among those at least as long as is usual.
function mostTypical(members, length, fit) {
  const usual = members.map(length).sort((a, b) => a - b)[members.length >> 1];
  return members.filter((i) => length(i) >= usual).reduce((a, b) => fit(b) < fit(a) ? b : a);
}

/* scores: { probs, nFrames, vocab } from phoneme-worker.js.
 * Returns { segments: [{ t, end, group }], groups: [{ symbols, count, example }] }.
 * Groups are numbered by first appearance; example indexes the most typical
 * segment. Times are in seconds. `shares` says how much each frame resembles
 * each group, [nFrames * groups.length], adding up to 1 per frame. */
export function groupSequences(scores, maxGroups) {
  const T = scores.nFrames;
  if (T < STEPS * 2) return { segments: [], groups: [], shares: new Float32Array(0) };
  const x = features(scores), S = maxGroups * STEPS;
  let best = null;
  for (let r = 0; r < RESTARTS; r++) {
    const rnd = random(r + 1), model = seedTemplates(x, T, maxGroups, rnd);
    let last = Infinity;
    for (let round = 0; round < ROUNDS; round++) {
      const fit = decode(x, T, model, S);
      if (!best || fit.total < best.total) best = { ...fit, model: model.slice() };
      if (fit.total > last - 1e-6) break;
      last = fit.total;
      const sum = new Float64Array(S * DIMS), n = new Float64Array(S);
      for (let t = 0; t < T; t++) {
        n[fit.path[t]]++;
        for (let d = 0; d < DIMS; d++) sum[fit.path[t] * DIMS + d] += x[t * DIMS + d];
      }
      for (let s = 0; s < S; s++) if (n[s]) for (let d = 0; d < DIMS; d++) model[s * DIMS + d] = sum[s * DIMS + d] / n[s];
    }
  }

  const { path, cost } = best, number = new Map(), segments = [], groups = [];
  for (let t = 0; t < T; t++) {
    if (path[t] % STEPS === 0) {
      const g = Math.floor(path[t] / STEPS);
      if (!number.has(g)) { number.set(g, number.size); groups.push({ first: [], count: 0 }); }
      const group = number.get(g);
      groups[group].count++;
      groups[group].first.push(t);
      segments.push({ first: t, group, fit: 0 });
    }
    const seg = segments.at(-1);
    seg.last = t;
    seg.fit += cost[t * S + path[t]];
  }
  const frames = (i) => segments[i].last - segments[i].first + 1;
  groups.forEach((g, n) => {
    const members = segments.flatMap((seg, i) => seg.group === n ? [i] : []);
    g.example = mostTypical(members, frames, (i) => segments[i].fit / frames(i));
  });
  return {
    segments: segments.map((s) => ({ t: Math.max(0, frameEdge(s.first)), end: frameEdge(s.last + 1), group: s.group })),
    groups: groups.map(({ first, count, example }) => ({ count, example, symbols: typicalSymbols(scores, first) })),
    shares: reorder(groupShares(x, best.model, maxGroups, STEPS), maxGroups, number),
  };
}

const PRE_ROLL = 0.005;  // s kept before each start, so attacks aren't shaved off
const MAX_BOOST = 4;      // 12 dB, so a near-silent example isn't blown up into noise

// Loudest 20 ms RMS inside a segment; unlike the average, it doesn't depend on
// how long the tail is.
function segmentLevel(samples, sr, { t, end }) {
  const from = Math.max(0, Math.round(t * sr)), to = Math.min(samples.length, Math.round(end * sr));
  const size = Math.round(0.02 * sr), hop = size >> 1;
  let best = 0;
  for (let a = from; a < to; a += hop) {
    let sum = 0;
    for (let i = a; i < Math.min(to, a + size); i++) sum += samples[i] ** 2;
    best = Math.max(best, sum / size);
  }
  return Math.sqrt(best);
}

/* Rebuilds the clip using only each group's example, started at every segment
 * of that group and cut off by the next segment.
 *   found   groupSequences() result
 *   sound   samples the examples are cut from
 *   levels  samples the groups were found in, time-aligned with `sound`
 *   follow  true: each copy gets the loudness of the segment it replaces;
 *           false: every copy is equally loud
 *   several true: every group's example starts at every segment, and `shares`
 *           sets how much of each is heard from frame to frame (equal power,
 *           so the total stays as loud); false: only the segment's own group */
export function renderGroups({ segments, groups, shares }, { sound, levels, sampleRate: sr, follow, several = false }) {
  const out = new Float32Array(sound.length);
  const at = (t) => Math.max(0, Math.round((t - PRE_ROLL) * sr));
  const examples = groups.map((g) => segments[g.example]);
  const measured = examples.map((seg) => segmentLevel(follow ? levels : sound, sr, seg));
  const loudest = Math.max(0, ...measured);
  const fade = Math.round(PRE_ROLL * sr);
  const G = groups.length, last = shares.length / G - 1;
  // share of group g at a sample, between frame centres
  const shareAt = (i, g) => {
    const pos = Math.max(0, Math.min(last, (i / sr - CENTRE_S) / FRAME_S)), f = Math.floor(pos), next = Math.min(last, f + 1);
    return shares[f * G + g] * (1 - pos + f) + shares[next * G + g] * (pos - f);
  };
  for (const seg of segments) {
    const to = at(seg.t), target = follow ? segmentLevel(levels, sr, seg) : loudest;
    for (let g = 0; g < G; g++) {
      if (!several && g !== seg.group) continue;
      const example = examples[g], from = at(example.t);
      const n = Math.min(at(example.end) - from, at(seg.end) - to, out.length - to, sound.length - from);
      const gain = Math.min(MAX_BOOST, target / (measured[g] || Infinity));
      for (let i = 0; i < n; i++) {
        const heard = several ? Math.sqrt(shareAt(to + i, g)) : 1;
        out[to + i] += sound[from + i] * gain * heard * Math.min(1, i / fade, (n - 1 - i) / fade);
      }
    }
  }
  const peak = out.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
  return peak > 1 ? out.map((v) => v / peak) : out;   // copies can be boosted past full scale
}
