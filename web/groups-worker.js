/* groups-worker.js — runs lib/groups.js off the main thread (module worker).
 * in:  { probs, nFrames, vocab, maxGroups, onsets, by, map }; onsets (times in s) may
 *      be null; by and map only matter with onsets, see groupHits()
 * out: groupHits() result, or groupSequences() without onsets, or { error } */
import { groupHits, groupSequences } from './lib/groups.js';

onmessage = ({ data: { maxGroups, onsets, by, map, ...scores } }) => {
  try {
    postMessage(onsets ? groupHits(scores, onsets, maxGroups, { by, map }) : groupSequences(scores, maxGroups));
  } catch (err) {
    postMessage({ error: err.message });
  }
};
