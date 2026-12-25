import { FFT_N, HOP, WINDOW, fft } from './stft.js';

// Salience filtering: threshold an STFT, then resynthesise audio from what is left.
//
// method 'contrast': keep bins at least `threshold` dB above their surroundings,
//                    measured across frequency (tones) or across time (onsets).
// method 'level':    keep bins at least `threshold` dB relative to `peakDb`
//                    (threshold is negative, e.g. -40).
const N_BINS = FFT_N >> 1;
const KNEE_DB = 6;          // gain fades in over this range, which softens musical noise
const FLOOR_DB = -80;       // 'contrast' ignores anything this far below the peak
const FREQ_RADIUS_HZ = 300; // neighbourhood half-widths for 'contrast'
const TIME_RADIUS_S = 0.25;

// Loads the frame centred on sample f * HOP (zeros past either end).
function loadFrame(samples, f, re, im) {
  const s = f * HOP - FFT_N / 2;
  for (let i = 0; i < FFT_N; i++) re[i] = (samples[s + i] || 0) * WINDOW[i];
  im.fill(0);
  fft(re, im);
}

function levels(samples, nFrames) {
  const db = new Float32Array(nFrames * N_BINS);
  const re = new Float32Array(FFT_N), im = new Float32Array(FFT_N);
  let peakDb = -120;
  for (let f = 0; f < nFrames; f++) {
    loadFrame(samples, f, re, im);
    for (let k = 0; k < N_BINS; k++) {
      const v = Math.max(-120, 20 * Math.log10(Math.hypot(re[k], im[k]) + 1e-12));
      db[f * N_BINS + k] = v;
      if (v > peakDb) peakDb = v;
    }
  }
  return { db, peakDb };
}

// Writes the running mean of src[offset + i * stride] over i ± radius into out.
function runningMean(src, offset, stride, n, radius, out) {
  let sum = 0, lo = 0, hi = 0;
  for (let i = 0; i < n; i++) {
    while (hi < n && hi <= i + radius) sum += src[offset + stride * hi++];
    while (lo < i - radius) sum -= src[offset + stride * lo++];
    out[i] = sum / (hi - lo);
  }
}

// Gain per bin, 0..255.
function buildMask(db, nFrames, sampleRate, method, threshold, peakDb) {
  const gain = new Uint8Array(nFrames * N_BINS);
  const toGain = (over) => {
    const t = Math.max(0, Math.min(1, over / KNEE_DB + 0.5));
    return Math.round(255 * t * t * (3 - 2 * t));
  };
  if (method === 'level') {
    for (let i = 0; i < db.length; i++) gain[i] = toGain(db[i] - peakDb - threshold);
    return gain;
  }
  const floor = peakDb + FLOOR_DB;
  const apply = (i, background) => {
    if (db[i] < floor) return;
    const g = toGain(db[i] - background - threshold);
    if (g > gain[i]) gain[i] = g;     // standing out along either axis is enough
  };
  const acrossF = new Float64Array(N_BINS), acrossT = new Float64Array(nFrames);
  const rF = Math.max(4, Math.round(FREQ_RADIUS_HZ * FFT_N / sampleRate));
  const rT = Math.max(2, Math.round(TIME_RADIUS_S * sampleRate / HOP));
  for (let f = 0; f < nFrames; f++) {
    runningMean(db, f * N_BINS, 1, N_BINS, rF, acrossF);
    for (let k = 0; k < N_BINS; k++) apply(f * N_BINS + k, acrossF[k]);
  }
  for (let k = 0; k < N_BINS; k++) {
    runningMean(db, k, N_BINS, nFrames, rT, acrossT);
    for (let f = 0; f < nFrames; f++) apply(f * N_BINS + k, acrossT[f]);
  }
  return gain;
}

// Weighted overlap-add of the masked frames.
function resynthesise(samples, gain, nFrames) {
  const out = new Float32Array(samples.length), norm = new Float32Array(samples.length);
  const re = new Float32Array(FFT_N), im = new Float32Array(FFT_N);
  for (let f = 0; f < nFrames; f++) {
    loadFrame(samples, f, re, im);
    for (let k = 0; k <= N_BINS; k++) {
      const g = gain[f * N_BINS + Math.min(k, N_BINS - 1)] / 255;
      re[k] *= g; im[k] *= g;
      if (k > 0 && k < N_BINS) { re[FFT_N - k] *= g; im[FFT_N - k] *= g; }
    }
    for (let i = 0; i < FFT_N; i++) im[i] = -im[i];   // inverse FFT via conjugation
    fft(re, im);
    const s = f * HOP - FFT_N / 2;
    for (let i = Math.max(0, -s); i < FFT_N && s + i < out.length; i++) {
      out[s + i] += re[i] / FFT_N * WINDOW[i];
      norm[s + i] += WINDOW[i] * WINDOW[i];
    }
  }
  for (let i = 0; i < out.length; i++) out[i] /= norm[i] || 1;
  return out;
}

// Returns { audio, mask: { gain, nFrames, hop }, peakDb, kept }.
// Mask frame f is centred on sample f * hop; `kept` is the share of energy left.
// Pass one signal's peakDb to another call to threshold both against the same peak.
export function salientFilter(samples, sampleRate, { method, threshold, peakDb }) {
  const nFrames = Math.ceil(samples.length / HOP) + 1;
  const { db, peakDb: ownPeak } = levels(samples, nFrames);
  const peak = peakDb ?? ownPeak;
  const gain = buildMask(db, nFrames, sampleRate, method, threshold, peak);
  const audio = resynthesise(samples, gain, nFrames);
  const energy = (x) => x.reduce((s, v) => s + v * v, 0);
  return { audio, mask: { gain, nFrames, hop: HOP }, peakDb: peak, kept: energy(audio) / (energy(samples) || 1) };
}

// Applies a mask to a computeSTFT() result whose frame f is centred on sample
// start + f * hop. The two hops may differ; gains are interpolated in time.
export function maskSTFT(stft, start, hop, mask) {
  const magDB = new Float32Array(stft.magDB.length);
  for (let f = 0; f < stft.nFrames; f++) {
    const pos = Math.min(mask.nFrames - 1, (start + f * hop) / mask.hop);
    const m0 = Math.floor(pos), m1 = Math.min(mask.nFrames - 1, m0 + 1), w = pos - m0;
    for (let k = 0; k < stft.nBins; k++) {
      const g = (1 - w) * mask.gain[m0 * N_BINS + k] + w * mask.gain[m1 * N_BINS + k];
      const i = f * stft.nBins + k;
      magDB[i] = g > 0 ? stft.magDB[i] + 20 * Math.log10(g / 255) : -200;
    }
  }
  return { ...stft, magDB };
}
