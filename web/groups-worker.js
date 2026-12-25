/* groups-worker.js — runs lib/groups.js off the main thread (module worker).
 * in:  { probs, nFrames, vocab, maxGroups, onsets }; onsets (times in s) may be null
 * out: groupHits() result, or groupSequences() without onsets, or { error } */
import { groupHits, groupSequences } from './lib/groups.js';

onmessage = ({ data: { maxGroups, onsets, ...scores } }) => {
  try {
    postMessage(onsets ? groupHits(scores, onsets, maxGroups) : groupSequences(scores, maxGroups));
  } catch (err) {
    postMessage({ error: err.message });
  }
};
