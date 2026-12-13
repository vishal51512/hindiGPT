# Doubling the Hindi training sample at fixed model size

## Reproduce

Use the [CPU environment](native.md) and a new output directory.

```sh
python data_scale.py runs/data-scale
python data_scale.py runs/data-scale --score-only
```

The first command prepares both datasets, trains six checkpoints and writes
`results.json`. The second rechecks the corpora and summarizes saved test
metrics with freshly computed bigram scores. The [published results](../benchmarks/data-scale.json)
include corpus and vocabulary fingerprints, target counts and validation-selected epochs.

## Controls

The source is the repository's `train/*.txt` collection at `e415f049`. Each
file contributes at most one excerpt. This is a new paired experiment with
its own held-out set. Scores cannot be compared directly to the earlier
[Wikipedia study](quality-milestone.md) or attributed to the legacy checkpoint.

Files are ordered by SHA-256 of filename. The existing corpus builder normalizes
Unicode and whitespace, clips at a word boundary to at most 400 characters,
and requires at least 160 characters and 50% Devanagari. It scanned 1,295 files,
discarding 513 unsuitable samples and 38 exact or near duplicates (word-trigram
Jaccard similarity at least 0.80). Filtering precedes the deterministic split
with seed 42. Overlap below this threshold and related subjects can remain.

The smaller training set is the first 320 of 640 training excerpts. Both arms
use the same 40 validation and 64 test excerpts. Starting from scratch, each
uses the prior 1,327,872-parameter architecture (four blocks, width 128,
four heads, context 64), AdamW at 0.001, batch 16 and eight epochs for each
of seeds 11, 42 and 73. The lowest validation perplexity selects each checkpoint.
The larger arm sees more optimizer updates and learns its own training-only
2,048-entry SentencePiece BPE vocabulary. This measures expanding the training
sample at fixed epochs, with changes in compute and tokenization included.

Byte fallback and identity normalization allow exact round trips of all test
texts, checked during scoring. Bits per UTF-8 byte equal the summed test
negative log likelihood in bits divided by 59,768 bytes of normalized text.
Each target is counted once, including one EOS per document. BOS and padding
are excluded. Within each arm, the add-one unigram and bigram with a
10-pseudocount unigram prior score the same targets as the model.

## Held-out results

Lower bits per byte are better. The final column shows mean and sample
standard deviation across seeds.

| Training excerpts | Unigram | Bigram | Seed 11 | Seed 42 | Seed 73 | Model mean ± SD |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 320 | 1.3046 | 1.1192 | 1.1455 | 1.1414 | 1.1443 | 1.1437 ± 0.0021 |
| 640 | 1.2842 | 1.0665 | 1.0540 | 1.0554 | 1.0530 | 1.0541 ± 0.0012 |

Doubling the sample reduced mean bits per byte by **7.84%**. The transformer
trailed its bigram baseline for all three seeds at 320 excerpts and beat it
for all three at 640. Training targets per epoch grew from 40,093 to 79,512.
The tokenizers produced 8,300 and 8,177 test targets respectively, which is
why the comparison uses bytes. The evidence covers next-token prediction
on one small held-out set. It does not establish fluency or factual accuracy.
