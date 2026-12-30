# bench: input portrait

`bench.portrait` answers which input features of a set say something and which only repeat
each other, so the default feature set can be a short one (architecture section 6). It
reads the `features.jsonl` of `bench.features` and runs no model, so it takes seconds.

## Quick start

```bash
make features                                      # once; portrait reads its output
make portrait                                      # T3, grouped by `condition`
make portrait PORTRAIT_LABEL=flag.hallucination    # a yes/no meta flag as the label
make portrait FEATURES_SET=my-real-set PORTRAIT_STRATUM=customer
```

Directly: `python -m bench.portrait --features-jsonl F --features CONFIG --manifest M
[--label META_KEY] [--stratum META_KEY] [--packs audio] [--threshold 0.9] --out DIR`.

## What it looks at

Only input features: the packs named by `--packs` (default `audio`) and the duplicate count
of the whole set. What the ASR wrote (`asr_output`) or how sure it was (`asr_model`) are
signals, not properties of the input. Channels become one value per record by each
feature's `across_channels` rule.

| Column | Meaning |
|---|---|
| missing | Records with no value (no speech to divide by, no pause to measure noise on) |
| distinct | Different values; one or none means the feature is constant and separates nothing |
| by label | AUROC against the yes/no `--label`, folded: 0.5 is nothing, 1 is perfect |
| by stratum | Best one-against-rest AUROC over the values of `--stratum`, folded the same way |

Features whose Spearman correlation is at least `--threshold` (directly or through others)
form a group, and the group keeps the member that separates best, else the one with the
fewest gaps. On a synthetic set "separates" means sensitivity to the condition that was put
in, not a claim about real traffic; decide on real records.

## Output

`portrait.md` (table, groups, proposed short list), `portrait.csv`, and `keep.yaml`: the short
list in the form a features config takes, `keep: {audio: [names]}` per pack, with the set-level
duplicate features under `set_level`. Paste `keep` into the config (`FeaturesConfig.keep`) to
compute only those; the other packs keep all their features.
