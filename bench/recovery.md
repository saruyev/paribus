# bench.recovery: does slice search find the slices that were put in?

`make recovery` runs the no-agent slice search (`search_slices` without hypotheses) on the
population test set (`t3-population`, where every phrase has exactly one condition) and scores
it against those conditions. Features and transcripts come from the cache, so run
`make features` and `make signals` first.

## What is scored

- **Symptom.** For each symptom (`hallucination`, `high_error`) one search runs per rung-1
  signal of it, plus one on the gold label itself (`gold:<symptom>`): the ceiling a perfect
  signal would give.
- **Target conditions.** A condition is a target of a symptom when gold shows the symptom
  enriched in it (rate above the rate outside, BH-corrected q < 0.05 over the conditions).
  Music at 5 dB is a slice of the input, not necessarily a slice of hallucinations, and the
  search is not punished for ignoring it. The same targets judge every signal of a symptom.
- **Recall**: share of target conditions with a reported slice whose Jaccard with the
  condition's rows is at least 0.5.
- **Precision**: share of reported slices where at least 80% of the rows are in corrupted
  (non-clean) conditions. A slice that unites several corruptions (`speech_ratio < 0.3`) is
  true, though it recovers none of them alone. The rest are **false slices**, listed.
- Not scored: `switch_en` (no gold, a mid-clip insert leaves the reference unknown) and the
  duplicates (no feature detects them yet).

- **Covered recall** (second, looser): a target is covered when a true slice no larger than 4x it holds at least 80% of its rows. It credits a pure slice that merges several corruptions (`speech_ratio < 0.4` for padding and silence). It sits beside recall, never replaces it.

## Output

`summary.csv` (one line per search), `recovery.csv` (per search and condition: rows, target,
recovered, Jaccard, coverage, best slice), `slices.jsonl` (every reported slice with its
verdict), `run.json`.

The set is synthetic: these numbers measure sensitivity to a known corruption, not how a
search does on real traffic (architecture section 1). The agent does not exist yet, so only
the no-agent baseline is scored here; its comparison with the agent waits for it.
