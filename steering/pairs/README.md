# Steering contrast pairs

Each file holds matched pairs of texts that differ only in one trait. `oil steer compute` captures
the model's residual stream for both sides and takes the mean difference (see
`specs/002-glass-box-engine/contracts/steering-vector.md`).

One JSON object per line:

```json
{"id": "formal-casual-001", "positive": "...", "negative": "...", "topic": "work"}
```

- `positive` is the first-named pole: formal, concise, cheerful.
- `negative` is the second: casual, wordy, gloomy.
- `id` is unique within the file. `topic` is one of 22 subject areas, at most 10 pairs each (4.5%).
- The contract only requires `positive` and `negative`; the other fields are for auditing and are ignored by the loader.

Files: `formal-casual.jsonl`, `concise-wordy.jsonl`, `cheerful-gloomy.jsonl`, 220 pairs each.

Notes on the trait contrast:

- formal-casual keeps meaning and politeness the same and changes register only. Casual sides run shorter, so the length ratio is below 1 for most pairs.
- concise-wordy keeps the facts the same; the wordy side adds filler and hedging, so length differs by design.
- cheerful-gloomy keeps the event the same and changes the emotional colouring; lengths are matched (median ratio about 1.0).
