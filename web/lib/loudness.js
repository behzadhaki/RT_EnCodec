// Integrated loudness in LUFS, after ITU-R BS.1770: K-weighting, then the mean
// power of 400 ms blocks, leaving out silence and passages 10 LU below the rest.
// Mono input. Returns -Infinity when everything is below -70 LUFS.

// The two K-weighting stages (high shelf, then high-pass) for any sample rate.
function kWeighting(sr) {
  const shelf = () => {
    const K = Math.tan(Math.PI * 1681.974450955533 / sr), Q = 0.7071752369554196;
    const Vh = 10 ** (3.999843853973347 / 20), Vb = Vh ** 0.4996667741545416, a0 = 1 + K / Q + K * K;
    return [(Vh + Vb * K / Q + K * K) / a0, 2 * (K * K - Vh) / a0, (Vh - Vb * K / Q + K * K) / a0,
      2 * (K * K - 1) / a0, (1 - K / Q + K * K) / a0];
  };
  const highPass = () => {
    const K = Math.tan(Math.PI * 38.13547087602444 / sr), Q = 0.5003270373238773, a0 = 1 + K / Q + K * K;
    return [1, -2, 1, 2 * (K * K - 1) / a0, (1 - K / Q + K * K) / a0];
  };
  return [shelf(), highPass()];
}

export function loudness(samples, sampleRate) {
  const [s, h] = kWeighting(sampleRate);
  const step = Math.round(0.1 * sampleRate);            // blocks of 4 steps, 75 % overlap
  const sums = new Float64Array(Math.max(1, Math.floor(samples.length / step)));
  let s1 = 0, s2 = 0, h1 = 0, h2 = 0;
  for (let i = 0; i < samples.length; i++) {
    const x = samples[i];
    const y = s[0] * x + s1; s1 = s[1] * x - s[3] * y + s2; s2 = s[2] * x - s[4] * y;
    const z = h[0] * y + h1; h1 = h[1] * y - h[3] * z + h2; h2 = h[2] * y - h[4] * z;
    const n = Math.floor(i / step);
    if (n < sums.length) sums[n] += z * z;
  }
  const width = Math.min(4, sums.length), size = Math.min(samples.length, width * step);
  const blocks = [];
  for (let i = 0; i + width <= sums.length; i++) {
    let p = 0;
    for (let j = 0; j < width; j++) p += sums[i + j];
    blocks.push(p / size);
  }
  const mean = (list) => list.reduce((a, b) => a + b, 0) / list.length;
  const lufs = (p) => -0.691 + 10 * Math.log10(p);
  const audible = blocks.filter((p) => lufs(p) > -70);
  if (!audible.length) return -Infinity;
  const gate = mean(audible) / 10;
  return lufs(mean(audible.filter((p) => p > gate)));
}
