import { fft } from './stft.js';

// Single-channel late-reverb suppression (Lebart / Habets style).
//
// If a room decays exponentially with time constant RT60, the late reverb now
// is the power heard LATE_S or more ago, scaled by the decay since then. Every
// past frame predicts the same tail, so SPAN_S worth of them are averaged. That
// estimate is subtracted from each STFT bin's power: onsets pass, a tail decaying at
// RT60 or faster is removed, and sustained sounds lose a few dB.
const LATE_S = 0.05;          // reflections earlier than this are left alone
const SPAN_S = 0.15;          // how much of the past the estimate averages
const MAX_CUT_DB = 30;        // deepest attenuation, at amount = 1
const MAX_SUBTRACTION = 1.5;  // over-subtraction factor, at amount = 1

// Mean over a (2 * r + 1)-wide neighbourhood in frequency and time.
function smooth(src, nFrames, nBins, r) {
  const pass = (from, step, count, lineStep, lines) => {
    const to = new Float32Array(from.length);
    for (let l = 0; l < lines; l++) {
      for (let i = 0; i < count; i++) {
        let sum = 0, n = 0;
        for (let j = Math.max(0, i - r); j <= Math.min(count - 1, i + r); j++) { sum += from[l * lineStep + j * step]; n++; }
        to[l * lineStep + i * step] = sum / n;
      }
    }
    return to;
  };
  return pass(pass(src, 1, nBins, nBins, nFrames), nBins, nFrames, 1, nBins);
}

// Returns a new Float32Array of the same length.
// rt60: decay time in seconds. amount: 0 (unchanged) .. 1 (strongest).
export function suppressReverb(samples, sampleRate, { rt60, amount }) {
  const N = sampleRate > 32000 ? 2048 : 1024;   // about 32-46 ms, shorter than LATE_S
  const hop = N / 4, nBins = N / 2 + 1;
  const nFrames = Math.ceil(samples.length / hop) + 1;
  const win = Float32Array.from({ length: N }, (_, i) => 0.5 * (1 - Math.cos(2 * Math.PI * i / N)));
  const re = new Float32Array(N), im = new Float32Array(N);
  const load = (f) => {
    const s = f * hop - N / 2;
    for (let i = 0; i < N; i++) re[i] = (samples[s + i] || 0) * win[i];
    im.fill(0);
    fft(re, im);
  };

  let power = new Float32Array(nFrames * nBins);
  for (let f = 0; f < nFrames; f++) {
    load(f);
    for (let k = 0; k < nBins; k++) power[f * nBins + k] = re[k] * re[k] + im[k] * im[k];
  }
  power = smooth(power, nFrames, nBins, 1);   // steadier estimate, less musical noise

  const lag = Math.max(1, Math.round(LATE_S * sampleRate / hop));
  const span = Math.max(1, Math.round(SPAN_S * sampleRate / hop));
  const weights = Float64Array.from({ length: span }, (_, j) =>
    Math.pow(10, -6 * (lag + j) * hop / sampleRate / rt60) / span);
  const late = new Float64Array(nBins);
  const factor = amount * MAX_SUBTRACTION;
  const floor = Math.pow(10, -MAX_CUT_DB * amount / 20);

  const out = new Float32Array(samples.length), norm = new Float32Array(samples.length);
  for (let f = 0; f < nFrames; f++) {
    load(f);
    late.fill(0);
    for (let j = 0; j < span && f - lag - j >= 0; j++) {
      const row = (f - lag - j) * nBins;
      for (let k = 0; k < nBins; k++) late[k] += weights[j] * power[row + k];
    }
    for (let k = 0; k < nBins; k++) {
      const now = power[f * nBins + k];
      const g = now > 0 ? Math.max(floor, Math.sqrt(Math.max(0, 1 - factor * late[k] / now))) : 1;
      re[k] *= g; im[k] *= g;
      if (k > 0 && k < N / 2) { re[N - k] *= g; im[N - k] *= g; }
    }
    for (let i = 0; i < N; i++) im[i] = -im[i];   // inverse FFT via conjugation
    fft(re, im);
    const s = f * hop - N / 2;
    for (let i = Math.max(0, -s); i < N && s + i < out.length; i++) {
      out[s + i] += re[i] / N * win[i];
      norm[s + i] += win[i] * win[i];
    }
  }
  for (let i = 0; i < out.length; i++) out[i] /= norm[i] || 1;
  return out;
}
