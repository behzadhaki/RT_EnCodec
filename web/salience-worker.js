/* salience-worker.js — runs lib/salience.js off the main thread (module worker).
 * in:  { orig, recon, sampleRate, method, threshold }
 * out: { orig, recon } as salientFilter() results, or { error }
 * Both signals are thresholded against the original's peak. */
import { salientFilter } from './lib/salience.js';

onmessage = ({ data: { orig, recon, sampleRate, method, threshold } }) => {
  try {
    const a = salientFilter(orig, sampleRate, { method, threshold });
    const b = salientFilter(recon, sampleRate, { method, threshold, peakDb: a.peakDb });
    postMessage({ orig: a, recon: b },
      [a, b].flatMap((r) => [r.audio.buffer, r.mask.gain.buffer]));
  } catch (err) {
    postMessage({ error: err.message });
  }
};
