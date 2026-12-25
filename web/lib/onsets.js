import { fft } from './stft.js';

// Onset detection by spectral flux: how much energy rises, band by band, from
// one moment to the next. Compression makes quiet hits count too.
const N = 1024, HOP_S = 0.005, BANDS = 40;
const MIN_GAP_S = 0.05;       // two onsets are never closer than this

// Returns { env, hop }: onset strength every `hop` seconds, scaled so that the
// strongest rise is 1. Independent of sensitivity, so it can be cached.
export function onsetStrength(samples, sampleRate) {
  const step = Math.max(1, Math.round(HOP_S * sampleRate)), hop = step / sampleRate;
  const nFrames = Math.ceil(samples.length / step);
  const win = Float32Array.from({ length: N }, (_, i) => 0.5 * (1 - Math.cos(2 * Math.PI * i / N)));
  // log-spaced band edges, 40 Hz to Nyquist, each at least one bin wide
  const edges = [];
  for (let b = 0; b <= BANDS; b++) {
    const bin = Math.round(40 * (sampleRate / 2 / 40) ** (b / BANDS) * N / sampleRate);
    edges.push(Math.max(bin, b ? edges[b - 1] + 1 : 1));
  }
  const re = new Float32Array(N), im = new Float32Array(N);
  const bands = new Float32Array(nFrames * BANDS);
  let peak = 0;
  for (let f = 0; f < nFrames; f++) {
    const s = f * step - N / 2;
    for (let i = 0; i < N; i++) re[i] = (samples[s + i] || 0) * win[i];
    im.fill(0);
    fft(re, im);
    for (let b = 0; b < BANDS; b++) {
      let p = 0;
      for (let k = edges[b]; k < Math.min(edges[b + 1], N / 2); k++) p += re[k] * re[k] + im[k] * im[k];
      const m = bands[f * BANDS + b] = Math.sqrt(p);
      if (m > peak) peak = m;
    }
  }
  const env = new Float32Array(nFrames);
  if (!peak) return { env, hop };
  for (let i = 0; i < bands.length; i++) bands[i] = Math.log1p(100 * bands[i] / peak);
  const lag = 3;              // compare across 15 ms, so slower attacks register
  let top = 0;
  for (let f = 0; f < nFrames; f++) {
    let sum = 0;
    for (let b = 0; b < BANDS; b++) {
      // strongest of the neighbouring bands before, so vibrato is not an onset
      let before = 0;
      if (f >= lag) for (let j = Math.max(0, b - 1); j <= Math.min(BANDS - 1, b + 1); j++) before = Math.max(before, bands[(f - lag) * BANDS + j]);
      sum += Math.max(0, bands[f * BANDS + b] - before);
    }
    env[f] = sum;
    if (sum > top) top = sum;
  }
  if (top) for (let f = 0; f < nFrames; f++) env[f] /= top;
  return { env, hop };
}

// sensitivity: 0 (only the strongest hits) .. 1 (nearly every rise).
// Returns [{ t, strength }] in seconds, strength 0..1.
export function pickOnsets({ env, hop }, sensitivity) {
  const need = 0.5 * (1 - sensitivity) ** 2 + 0.02;   // rise above the local average
  const r = Math.round(0.1 / hop), near = Math.round(0.03 / hop), gap = MIN_GAP_S / hop;
  const out = [];
  for (let f = 0; f < env.length; f++) {
    const v = env[f];
    let isPeak = v > 0, sum = 0, n = 0;
    for (let j = Math.max(0, f - r); j <= Math.min(env.length - 1, f + r); j++) {
      sum += env[j]; n++;
      if (Math.abs(j - f) <= near && (env[j] > v || (env[j] === v && j < f))) isPeak = false;
    }
    if (!isPeak || v < sum / n + need) continue;
    const last = out[out.length - 1];
    if (last && f - last.f < gap) { if (v > last.strength) out[out.length - 1] = { f, strength: v }; continue; }
    out.push({ f, strength: v });
  }
  return out.map(({ f, strength }) => ({ t: f * hop, strength }));
}
