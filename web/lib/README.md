# lib — shared modules for EnCodec web experiments

All modules are plain ES modules. Import them with `<script type="module">`.

---

## Typical experiment layout

```js
import { createSingleSourceWidget } from './lib/single-source-widget.js'; // or double
import { createModelPanel }         from './lib/model-panel.js';
import { normalizePeak }            from './lib/audio-utils.js';
import { computeSTFT, stftToOffscreen, drawStrip, PLASMA } from './lib/stft.js';
```

---

## `single-source-widget.js`

One source panel + duration section, bundled into a single element. For experiments with a single audio input.

```js
const srcWidget = createSingleSourceWidget({
  defaultFreq: 440,   // Hz — initial synth frequency
  defaultDur:  2,     // s
  minDur:      0.1,
  maxDur:      10,
  stepDur:     0.1,
  onChange: delay => scheduleEncode(delay),
});
controls.appendChild(srcWidget.element);  // display:contents — sections slot directly into #controls flex column
const srcPanel = srcWidget.panel;         // full source-panel API if needed (getType, getFreq, …)
```

**Returns**

| Member | Description |
|---|---|
| `element` | Wrapper div (`display:contents`) — append to `#controls` |
| `panel` | The underlying `createSourcePanel` object |
| `getDuration()` | Current duration value (s), clamped to `maxDur` |
| `buildAudio(sr)` | `async` — generates or loads the audio, then applies volume and gate. Returns `Float32Array`. Throws if type is `'file'` and no file is selected. |

**Example**

```js
let audio = await srcWidget.buildAudio(sourceSR);
audio = normalizePeak(audio, 0.8);  // optional — useful for synth sources
```

---

## `double-source-widget.js`

Two source panels (A + B) + shared duration section. For experiments that compare or combine two audio inputs.

```js
const srcWidget = createDoubleSourceWidget({
  defaultDur:   4,     // s
  minDur:       0.5,
  maxDur:       10,    // defaults to MAX_S from audio-utils
  stepDur:      0.5,
  defaultFreqA: 440,   // Hz
  defaultFreqB: 880,
  onChange: delay => scheduleEncode(delay),
});
controls.appendChild(srcWidget.element);
const { panelA, panelB } = srcWidget;
```

**Returns**

| Member | Description |
|---|---|
| `element` | Wrapper div (`display:contents`) |
| `panelA` / `panelB` | The underlying `createSourcePanel` objects |
| `getDuration()` | Current duration value (s), clamped to `maxDur` |
| `buildAudio(panel, finalLen, sr)` | `async` — generates or loads audio, trims/loops to `finalLen` samples, then applies volume and gate. Returns `Float32Array`. |
| `buildBothAudios(finalLen, sr)` | `async` convenience — calls `buildAudio` for both panels sequentially. Returns `{ audioA, audioB }`. |

A **Swap A / B** button is rendered between the two panels. Clicking it swaps all source state (type, file, freq, volume, gate) and fires `onChange(0)`.

**Example**

```js
const sr       = mp.getSampleRate();
const finalLen = Math.round(srcWidget.getDuration() * sr);

// with status messages between the two loads:
setStatus('Loading A…');
const audioA = await srcWidget.buildAudio(panelA, finalLen, sr);
setStatus('Loading B…');
const audioB = await srcWidget.buildAudio(panelB, finalLen, sr);

// or as a single call when status messages aren't needed:
const { audioA, audioB } = await srcWidget.buildBothAudios(finalLen, sr);
```

`buildAudio` applies volume and gate internally — **do not apply them again** after the call.

---

## `source-panel.js`

Low-level building block used by both widgets. Use directly only if you need a source panel without the duration section, or with non-standard options.

```js
import { createSourcePanel } from './lib/source-panel.js';

const panel = createSourcePanel({
  title:       'Source',
  defaultFreq: 440,
  defaultVol:  0.8,
  showVol:     true,
  showGate:    true,
  showSilence: true,
  onChange:    delay => scheduleEncode(delay),
  onFilePicked: async file => { /* update dependent fields before recalc */ },
});
controls.appendChild(panel.element);
```

**Returns**

| Member | Description |
|---|---|
| `element` | `<div class="section">` to append to `#controls` |
| `getType()` | `'sine'` \| `'triangle'` \| `'sawtooth'` \| `'square'` \| `'sweep'` \| `'silence'` \| `'file'` |
| `getFreq()` | Hz |
| `getFile()` | `File` or `null` |
| `getVolume()` | 0–1 (always 1 if `showVol` is false) |
| `isGateEnabled()` | boolean |
| `getGateFreq()` | Gate repetition rate (Hz) |
| `getGateDecay()` | Gate decay (ms) |
| `setEnabled(bool)` | Enables or disables all controls |

---

## `model-panel.js`

Model and Mode selector. Produces two separate `.section` elements.

```js
const mp = createModelPanel({
  defaultModel:    '24k',   // '24k' | '48k'
  defaultBw:       6,       // kbps — nearest option chosen
  defaultStreaming: false,
  onChange: () => scheduleEncode(0),
});
controls.appendChild(mp.modelSection);
controls.appendChild(mp.modeSection);
```

**Returns**

| Member | Description |
|---|---|
| `modelSection` | `<div class="section">` — model + bandwidth selectors |
| `modeSection` | `<div class="section">` — streaming toggle + frame size |
| `getModelHz()` | `'24k'` or `'48k'` |
| `getSampleRate()` | `24000` or `48000` |
| `getBwKbps()` | number |
| `isStreaming()` | boolean |
| `getFrameSize()` | samples per frame (24k streaming only) |

---

## `audio-utils.js`

Stateless audio helpers. All functions return new `Float32Array`s — inputs are never mutated.

```js
import {
  MAX_S,
  generateSource, applyPulseGate,
  loadFile, getAudioFileDuration,
  normalizePeak, loopToLength,
} from './lib/audio-utils.js';
```

| Export | Description |
|---|---|
| `MAX_S` | Maximum clip duration in seconds (10) |
| `generateSource(type, freq, dur, sr)` | Synthesises a `Float32Array` — sine, triangle, sawtooth, square, sweep, silence |
| `applyPulseGate(audio, sr, freq, decayMs)` | Repeating exponential-decay amplitude gate |
| `loadFile(file, sr, maxS?)` | Decodes an audio `File`, resamples to mono at `sr`, trims to `maxS` seconds |
| `getAudioFileDuration(file)` | Returns file duration in seconds, capped at `MAX_S` |
| `normalizePeak(audio, target?)` | Scales so peak magnitude equals `target` (default 0.8) |
| `loopToLength(audio, targetLen)` | Loops or trims to exactly `targetLen` samples |

---

## `stft.js`

STFT computation and canvas rendering.

```js
import {
  computeSTFT, stftToMel, hzToMel, melToHz, stftToOffscreen, drawStrip, cmap,
  FFT_N, HOP, PLASMA, OCEAN, HOT,
} from './lib/stft.js';
```

| Export | Description |
|---|---|
| `FFT_N` | FFT window size (2048) |
| `HOP` | Hop size in samples (512) |
| `PLASMA` / `OCEAN` / `HOT` | Built-in colormap stop arrays |
| `computeSTFT(samples, hop = HOP)` | Returns `{ magDB, nFrames, nBins, dBmin, dBmax }`; `magDB` is a flat `Float32Array` in dB, indexed `[frame * nBins + bin]` |
| `stftToMel(stft, sampleRate, nMels = 128)` | Pools an STFT into Slaney mel bands; same return shape, so it works with `stftToOffscreen` |
| `hzToMel(hz)` / `melToHz(mel)` | Slaney mel scale conversion |
| `stftToOffscreen(stft, stops)` | Renders STFT to an `OffscreenCanvas`; cache and invalidate on resize |
| `drawStrip(canvas, stft, stops, dpr)` | Draws directly to a visible canvas (re-renders each call) |
| `cmap(t, stops)` | Maps a 0–1 value to an `[r,g,b]` colour via a stop array |

---

## `salience.js`

Thresholds an STFT and resynthesises the audio that is left, so masked figures and playback match. `snac.html` runs it through `../salience-worker.js`.

```js
import { salientFilter, maskSTFT } from './lib/salience.js';
```

| Export | Description |
|---|---|
| `salientFilter(samples, sampleRate, { method, threshold, peakDb? })` | Returns `{ audio, mask, peakDb, kept }`. `'contrast'` keeps bins `threshold` dB above their neighbourhood in frequency or time; `'level'` keeps bins above `threshold` dB (negative) relative to the peak |
| `maskSTFT(stft, start, hop, mask)` | Applies that mask to a `computeSTFT()` result with any hop, for display |

---

## `dereverb.js`

Single-channel late-reverb suppression. `snac.html` runs it on the source through `../source-fx-worker.js` before encoding.

| Export | Description |
|---|---|
| `suppressReverb(samples, sampleRate, { rt60, amount })` | Returns a new `Float32Array`. `rt60` is the decay time in seconds; `amount` runs from 0 (unchanged) to 1 |

---

## `eq.js`

Zero-phase Butterworth low-pass (run forwards and backwards, so output stays time-aligned). `snac.html` runs it on the source after dereverb, through `../source-fx-worker.js`.

| Export | Description |
|---|---|
| `lowPass(samples, sampleRate, { cutoff, slope })` | Returns a new `Float32Array`. `cutoff` in Hz (-6 dB point); `slope` is 12, 24 or 48 dB per octave |
| `lowPassActive(cutoff, sampleRate)` | False when the cutoff is too close to Nyquist to do anything |

---

## `loudness.js`

| Export | Description |
|---|---|
| `loudness(samples, sampleRate)` | Integrated loudness of a mono signal in LUFS (ITU-R BS.1770 weighting and gating); `-Infinity` for silence. `snac.html` uses it to match playback volumes |

---

## `onsets.js` and `phonemes.js`

Used by `snac.html` to mark hits and phonemes. Phoneme scores come from `../phoneme-worker.js` (wav2vec2 espeak IPA, needs `serialization/phoneme_onnx/model.onnx`).

| Export | Description |
|---|---|
| `onsetStrength(samples, sampleRate)` | Spectral-flux envelope `{ env, hop }`; cache it |
| `pickOnsets(strength, sensitivity)` | `[{ t, strength }]`; sensitivity 0–1 |
| `transcribe(scores)` | CTC reading: `[{ t, end, symbol, confidence, vowel }]` |
| `phonemesAtOnsets(scores, onsets)` | Exactly one phoneme per onset, same shape |
| `familyScores(scores)` | Frame scores summed into the sound families in `FAMILY_NAMES`, plus the blank share |
| `scoresToCsv(scores)` | Every frame and symbol as CSV text |
| `mapFrames(scores, map)`, `mapAt(frames, t)` | Each frame's position on the 2-D map in `phoneme-map.json`, and the position at a time. The map is built by `serialization/phoneme_onnx/build_phoneme_map.py` |
| `mapPlaces(vocab, map)` | Which map symbol each vocabulary symbol counts towards, for heatmaps; variants count as their plain phoneme |

---

## `groups.js`

Experimental. Finds the few short phoneme sequences that recur in one clip, without predefined categories. `snac.html` runs it through `../groups-worker.js`.

| Export | Description |
|---|---|
| `groupHits(scores, onsets, maxGroups, { by, map }?)` | Default. One segment per onset; hits that unfold alike share a group. `by`: `'phonemes'` (default), `'glow'` (near phonemes on `map`, from `phoneme-map.json`, count as similar) or `'areas'` (the map is split into areas and each hit gets its strongest one; adds `areas`, the group of each place). Same result shape as below |
| `groupSequences(scores, maxGroups)` | No onsets. `{ segments: [{ t, end, group }], groups: [{ symbols, count, example }] }`; groups are numbered by first appearance and only mean something within that clip |
| `shares` | In both results: `Float32Array[nFrames * groups.length]`, how much each 20 ms frame resembles each group, adding up to 1 per frame |
| `renderGroups(found, { sound, levels, sampleRate, follow, several? })` | The clip rebuilt from each group's example, cut from `sound`; `follow` copies the loudness of the replaced segments, measured in `levels`; `several` mixes all groups' examples by their `shares` instead of playing one per segment |

On synthetic drums, about 84% of hits were found within 30 ms and grouped with the right drum by `groupHits` (at most 3 groups), against 36% by `groupSequences`.

---

## `layers.js`

Experimental. Explains a clip as a mix of a few short recurring sounds that may overlap (convolutive non-negative matrix factorisation on the spectrogram, started from the detected hits). `snac.html` runs it through `../layers-worker.js`.

| Export | Description |
|---|---|
| `findLayers(samples, sampleRate, onsets, maxLayers)` | `{ amounts, nFrames, count, hop }`: `amounts[f * count + k]` (1 = a typical strong hit) says how strongly layer `k` starts at `f * hop` seconds; layers are in order of appearance. Also `hits` (`[{ t, layer, amount }]`, one or more per onset) and `examples` (each layer's least mixed hit) |
| `renderLayers(found, { sound, sampleRate, follow })` | The clip rebuilt from one filtered example per layer; layers present at the same hit sound together |
| `cutLayer(sound, sampleRate, example, hop)` | One example with the other layers filtered out |

---

## `limit-codes.js`

A classic script, not a module: `../snac-worker.js` loads it with `importScripts()`.

| Global | Description |
|---|---|
| `limitCodes(levels, K)` | New codes per level using at most `K` different ones each, chosen from those the clip already uses by distance between the vectors they add to the decoder's input |
