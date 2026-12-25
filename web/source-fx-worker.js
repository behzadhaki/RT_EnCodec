/* source-fx-worker.js — source processing off the main thread (module worker).
 * in:  { op: 'dereverb' | 'lowpass', samples, sampleRate, params }
 * out: { audio } or { error } */
import { suppressReverb } from './lib/dereverb.js';
import { lowPass } from './lib/eq.js';

const OPS = { dereverb: suppressReverb, lowpass: lowPass };

onmessage = ({ data: { op, samples, sampleRate, params } }) => {
  try {
    const audio = OPS[op](samples, sampleRate, params);
    postMessage({ audio }, [audio.buffer]);
  } catch (err) {
    postMessage({ error: err.message });
  }
};
