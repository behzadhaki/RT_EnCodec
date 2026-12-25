/* phoneme-worker.js — wav2vec2 (espeak IPA) phoneme scores in a Web Worker.
 * in:  { audio: Float32Array mono 16 kHz }
 * out: { progress: text } while working, then
 *      { probs: Float32Array [nFrames * vocab.length], nFrames, vocab } or { error }
 * Frame i covers 25 ms starting at i * 20 ms. Decoding lives in lib/phonemes.js. */
importScripts('https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.min.js');
ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';

const BASE = '/serialization/phoneme_onnx';
const STRIDE = 320, FIELD = 400;   // samples per frame step, samples one frame sees
const CORE = 500, MARGIN = 50;     // frames per chunk (10 s), context each side (1 s)

let loading = null;
function load() {
  loading ||= (async () => {
    const res = await fetch(`${BASE}/vocab.json`);
    if (!res.ok) throw new Error(`phoneme model not found in ${BASE}`);
    const ids = await res.json(), vocab = [];
    for (const [symbol, i] of Object.entries(ids)) vocab[i] = symbol;
    return { vocab, session: await ort.InferenceSession.create(`${BASE}/model.onnx`) };
  })().catch((err) => { loading = null; throw err; });
  return loading;
}

async function run(audio, onProgress) {
  if (!loading) onProgress('loading phoneme model (318 MB)…');
  const { vocab, session } = await load();
  const V = vocab.length, nFrames = Math.max(0, Math.floor((audio.length - FIELD) / STRIDE) + 1);
  const probs = new Float32Array(nFrames * V);

  // the model expects zero mean, unit variance
  let mean = 0, power = 0;
  for (const v of audio) mean += v;
  mean /= audio.length || 1;
  for (const v of audio) power += (v - mean) ** 2;
  const scale = 1 / Math.sqrt(power / (audio.length || 1) + 1e-7);
  const x = audio.map((v) => (v - mean) * scale);

  for (let core = 0; core < nFrames; core += CORE) {
    onProgress(`listening for phonemes… ${Math.round(100 * core / nFrames)}%`);
    const from = Math.max(0, core - MARGIN), to = Math.min(nFrames, core + CORE + MARGIN);
    const seg = x.slice(from * STRIDE, (to - 1) * STRIDE + FIELD);
    const { logits } = await session.run({ input_values: new ort.Tensor('float32', seg, [1, seg.length]) });
    for (let f = core; f < Math.min(nFrames, core + CORE); f++) {
      const row = logits.data.subarray((f - from) * V, (f - from + 1) * V);
      let max = -Infinity, sum = 0;
      for (const v of row) if (v > max) max = v;
      for (let k = 0; k < V; k++) sum += probs[f * V + k] = Math.exp(row[k] - max);
      for (let k = 0; k < V; k++) probs[f * V + k] /= sum;
    }
  }
  return { probs, nFrames, vocab };
}

onmessage = async ({ data: { audio } }) => {
  try {
    const out = await run(audio, (progress) => postMessage({ progress }));
    postMessage(out, [out.probs.buffer]);
  } catch (err) {
    postMessage({ error: err.message });
  }
};
