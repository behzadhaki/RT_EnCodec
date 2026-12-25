// Zero-phase low-pass: a Butterworth filter run forwards, then backwards, so the
// result stays time-aligned with the input. The two passes give twice the slope
// of one, and -6 dB at the cutoff.

// Second-order sections for a Butterworth low-pass of order 1, 2 or 4.
function sections(order, cutoff, sampleRate) {
  const w = 2 * Math.PI * cutoff / sampleRate;
  if (order === 1) {
    const t = Math.tan(w / 2), b = t / (1 + t);
    return [[b, b, 0, (t - 1) / (t + 1), 0]];
  }
  const out = [];
  for (let i = 0; i < order / 2; i++) {
    const alpha = Math.sin(w) * Math.cos(Math.PI * (2 * i + 1) / (2 * order));   // sin(w) / 2Q
    const cos = Math.cos(w), a0 = 1 + alpha;
    out.push([(1 - cos) / 2 / a0, (1 - cos) / a0, (1 - cos) / 2 / a0, -2 * cos / a0, (1 - alpha) / a0]);
  }
  return out;
}

function run(x, [b0, b1, b2, a1, a2], reverse) {
  let z1 = 0, z2 = 0;
  for (let n = 0; n < x.length; n++) {
    const i = reverse ? x.length - 1 - n : n, v = x[i], y = b0 * v + z1;
    z1 = b1 * v - a1 * y + z2;
    z2 = b2 * v - a2 * y;
    x[i] = y;
  }
}

// slope: 12, 24 or 48 dB per octave. Returns a new Float32Array; unchanged
// audio if the cutoff is at or near the Nyquist frequency.
export function lowPass(samples, sampleRate, { cutoff, slope }) {
  if (!lowPassActive(cutoff, sampleRate)) return samples.slice();
  const x = Float64Array.from(samples);
  const sos = sections(slope / 12, cutoff, sampleRate);
  for (const reverse of [false, true]) for (const s of sos) run(x, s, reverse);
  return Float32Array.from(x);
}
export const lowPassActive = (cutoff, sampleRate) => cutoff < 0.475 * sampleRate;
