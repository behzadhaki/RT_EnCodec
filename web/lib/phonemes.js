// Turns the frame scores from phoneme-worker.js into timed phonemes.
// A phoneme is { t, end, symbol, confidence, vowel }, times in seconds.
export const FRAME_S = 0.02, CENTRE_S = 0.0125;
export const SPECIAL = 4;                       // <pad> (the CTC blank), <s>, </s>, <unk>
const LEAD_S = 0.02, WINDOW_S = 0.1;     // around an onset
const MAX_LENGTH_S = 0.25;

const VOWEL = /^[aeiouyæɐɑɒɔəɚɛɜɝɞɨɪɯɵøœɶʉʊʌᵻ]/;
const make = (t, symbol, confidence) => ({ t, symbol, confidence, vowel: VOWEL.test(symbol) });
// A phoneme lasts until the next one, within reason.
function withEnds(list) {
  return list.map((p, i) => ({ ...p, end: Math.min(p.t + MAX_LENGTH_S, list[i + 1]?.t ?? Infinity) }));
}

// Ordinary CTC reading: best symbol per frame, repeats merged, blanks dropped.
// Finds only what the model is sure enough to call a phoneme.
export function transcribe({ probs, nFrames, vocab }) {
  const V = vocab.length, out = [];
  let prev = -1;
  for (let f = 0; f < nFrames; f++) {
    let best = 0;
    for (let k = 1; k < V; k++) if (probs[f * V + k] > probs[f * V + best]) best = k;
    const p = probs[f * V + best];
    if (best >= SPECIAL) {
      if (best !== prev) out.push(make(f * FRAME_S + CENTRE_S, vocab[best], p));
      else if (p > out[out.length - 1].confidence) out[out.length - 1].confidence = p;
    }
    prev = best;
  }
  return withEnds(out);
}

// One phoneme per onset: the symbol with the highest average score just after
// it, ignoring blanks. Every onset gets one, however unsure the model is.
// Confidence is that symbol's share among all non-blank symbols.
export function phonemesAtOnsets({ probs, nFrames, vocab }, onsets) {
  if (!nFrames) return [];
  const V = vocab.length;
  return withEnds(onsets.map(({ t }, i) => {
    const until = Math.min(t + WINDOW_S, onsets[i + 1]?.t ?? Infinity);
    const a = Math.min(nFrames - 1, Math.max(0, Math.floor((t - LEAD_S) / FRAME_S)));
    const b = Math.min(nFrames, Math.max(a + 1, Math.ceil(until / FRAME_S)));
    const score = new Float64Array(V);
    for (let f = a; f < b; f++) {
      let total = 1e-12;
      for (let k = SPECIAL; k < V; k++) total += probs[f * V + k];
      for (let k = SPECIAL; k < V; k++) score[k] += Math.log(probs[f * V + k] / total + 1e-9);
    }
    let best = SPECIAL;
    for (let k = SPECIAL; k < V; k++) if (score[k] > score[best]) best = k;
    return make(t, vocab[best], Math.exp(score[best] / (b - a)));
  }));
}

// ---- sound families, for the heatmap ----
const FAMILIES = [
  ['p b', /^[pb]/],
  ['t d', /^[tdʈɖ]/],
  ['k g', /^[kɡgcɟq]/],
  ['ts ch', /^(ts|tʃ|tɕ|tS|dʒ|dz|dʑ|dZ|ʈʂ|pf)/],
  ['s sh z', /^[szʃʒʂʐɕʑS]/],
  ['f v th', /^[fvθðɸβʋɬ]/],
  ['h', /^([hxɣχʁħʕʔX]|c\u0327)/],
  ['m n ng', /^[mnŋɲɳɴN]/],
  ['l r w y', /^[lrɹɾɻɽɭʎɫjʝw]/],
  ['ee eh', /^[iɪeɛæyøœɶʏ]/],
  ['ah uh', /^[aɐəɚɜɝɞɨʉɵᵻʌ]/],
  ['oo oh', /^[uʊoɔɑɒɯ]/],
];
// Test order: affricates before the stops they start with, h before k (ç is c + cedilla).
const PRIORITY = [3, 6, 0, 1, 2, 4, 5, 7, 8, 9, 10, 11];
export const FAMILY_NAMES = FAMILIES.map(([name]) => name);

// Index into FAMILY_NAMES, or -1 for the few symbols that are only marks.
export function familyOf(symbol) {
  const s = symbol.normalize('NFD');     // so that ã counts as a
  return PRIORITY.find((i) => FAMILIES[i][1].test(s)) ?? -1;
}

// Sums the frame scores per family. Returns { sums, blank, nFrames, rows }:
// sums is [nFrames * rows], blank is the "nothing heard" share of each frame.
export function familyScores({ probs, nFrames, vocab }) {
  const V = vocab.length, rows = FAMILIES.length;
  const map = vocab.map((s, k) => k < SPECIAL ? -1 : familyOf(s));
  const sums = new Float32Array(nFrames * rows), blank = new Float32Array(nFrames);
  for (let f = 0; f < nFrames; f++) {
    for (let k = 0; k < V; k++) {
      const p = probs[f * V + k];
      if (k < SPECIAL) blank[f] += p;
      else if (map[k] >= 0) sums[f * rows + map[k]] += p;
    }
  }
  return { sums, blank, nFrames, rows };
}

// Start and end time of a run of frames as drawn: each covers one 20 ms step
// around its centre.
export const frameEdge = (f) => f * FRAME_S + CENTRE_S - FRAME_S / 2;

// Every frame and symbol as CSV: a time column (frame centre, seconds), then
// one column per symbol. "<pad>" is the blank.
export function scoresToCsv({ probs, nFrames, vocab }) {
  const V = vocab.length;
  const lines = [['time', ...vocab].map((s) => `"${s.replaceAll('"', '""')}"`).join(',')];
  for (let f = 0; f < nFrames; f++) {
    let line = (f * FRAME_S + CENTRE_S).toFixed(4);
    for (let k = 0; k < V; k++) line += ',' + +probs[f * V + k].toPrecision(6);
    lines.push(line);
  }
  return lines.join('\n') + '\n';
}

/* Where each frame sits on the phoneme map ([[symbol, x, y], ...] with x and y
 * 0..1): the average position of the map's symbols, weighted by squared
 * probability so that clear winners aren't dragged to the middle.
 * Returns Float32Array[nFrames * 2]. */
export function mapFrames({ probs, nFrames, vocab }, map) {
  const V = vocab.length, places = map.map(([s, x, y]) => [vocab.indexOf(s), x, y]).filter(([k]) => k >= 0);
  const out = new Float32Array(nFrames * 2);
  for (let f = 0; f < nFrames; f++) {
    let top = 1e-30, sum = 0, sx = 0, sy = 0;
    for (const [k] of places) top = Math.max(top, probs[f * V + k]);
    for (const [k, x, y] of places) { const w = (probs[f * V + k] / top) ** 2; sum += w; sx += w * x; sy += w * y; }
    out[f * 2] = sum ? sx / sum : 0.5;
    out[f * 2 + 1] = sum ? sy / sum : 0.5;
  }
  return out;
}
// Position at time t (s) along a mapFrames() result.
export function mapAt(frames, t) {
  const last = frames.length / 2 - 1, pos = Math.max(0, Math.min(last, (t - CENTRE_S) / FRAME_S));
  const f = Math.min(Math.floor(pos), Math.max(0, last - 1)), w = pos - f, g = Math.min(last, f + 1);
  return [0, 1].map((d) => frames[f * 2 + d] * (1 - w) + frames[g * 2 + d] * w);
}

/* Which place on the map each symbol of the vocabulary counts towards, or -1.
 * Variants the map leaves out (long, aspirated, toned, diphthongs) count as
 * the plain phoneme they start with. */
export function mapPlaces(vocab, map) {
  const names = map.map(([s]) => s);
  return vocab.map((symbol, k) => {
    if (k < SPECIAL) return -1;
    const plain = symbol.normalize('NFD').replace(/[\u0300-\u036f]/g, '').normalize('NFC');
    for (const s of [symbol, plain]) for (let n = Math.min(2, s.length); n > 0; n--) {
      const at = names.indexOf(s.slice(0, n));
      if (at >= 0) return at;
    }
    return -1;
  });
}
