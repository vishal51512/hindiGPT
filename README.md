# HindiGPT: a decoder-only Transformer for Hindi text

An educational PyTorch implementation of Hindi next-token prediction, from a
SentencePiece BPE tokenizer through causal attention and autoregressive sampling.
The default architecture uses six decoder blocks, eight attention heads,
256-dimensional embeddings, and a 128-token context window. This is a text
generator, not an instruction-tuned chatbot or a fact-checker.

## C++17 CPU inference

[Build, verify and benchmark the standalone runtime](docs/native.md).
On the tracked checkpoint, caching raised median single-thread C++ decode
throughput from 38.55 to 405.20 tokens/s with peak RSS of 53.14 MiB in both
modes. Both matched PyTorch on all 77 greedy choices in the fixed Hindi fixtures.

## Hindi data-size experiment

At fixed model size, doubling the deduplicated training sample from 320 to 640
excerpts lowered three-seed mean held-out bits per byte from 1.1437 to 1.0541.
See the [controlled experiment and baselines](docs/data-scale.md) for the
shared test split, training budget and per-seed results.

## CPU quickstart

Use Python 3.11 or 3.12. From the repo directory:

```sh
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python generate.py --prompt "भारत" --seed 42 --max-new-tokens 20
```

That last command uses the existing legacy checkpoint and its matching tokenizer
without retraining. If an older PowerShell terminal garbles Devanagari, use a
UTF-8-capable terminal and run `python -X utf8 generate.py ...`. The published
checkpoint predates the held-out evaluation pipeline; don't interpret its samples
as benchmark results.

## Reproduce a small training and evaluation run

The repo includes 18 short, synthetic Hindi passages written for the smoke test
(12 train, 3 validation, 3 test). No external dataset is required. The tiny
configuration is intentionally different from the 13M-parameter model.

```sh
python train.py --data examples/hindi_smoke.jsonl --output runs/smoke --device cpu --width 32 --heads 4 --layers 2 --seq-len 32 --vocab-size 256 --epochs 3 --seed 42
python generate.py --run-dir runs/smoke --prompt "भारत की भाषा" --seed 42 --max-new-tokens 20
python -m unittest discover -s checks -v
```

Use a new output directory for each run. Each run saves a tokenizer, the best
validation checkpoint and `metrics.json`. Training and inference read the
same config and tokenizer for each new checkpoint.

### How evaluation works

- Assign complete documents to train, validation or test **before** tokenization.
  Exact duplicate normalized documents and IDs are rejected.
- Train SentencePiece on training text only. Next-token windows stay inside
  documents; padding does not contribute to loss.
- Select the best epoch by validation perplexity and score it on test once.
  Report test perplexity and the target-token count.
- Compare to an add-one-smoothed unigram model fit on training targets and
  evaluated on the same test targets and tokenizer. Lower perplexity is better.

A smoke run verifies that data, training, evaluation and inference are connected.
It does **not** establish Hindi fluency or generalization. Use a larger,
licensed corpus and a separately held-out test set before making quality claims.
For your own corpus, record the source, license and split procedure. Store
one JSON object per line:

```json
{"id":"unique-document-id","split":"train","text":"यह एक उदाहरण है।"}
```

Valid splits are `train`, `validation` and `test`; all three must be present.
For realistic evaluation, remove near-duplicates and keep related documents
(e.g. the same source article) in one split. Within a single split, the current
loader keeps token windows in memory.

### Measured CPU smoke run

Seed 42, 3 epochs, 43,136 parameters, and 128 scored
test tokens from 3 held-out documents:

| Model | Test perplexity (lower is better) |
| --- | ---: |
| Tiny HindiGPT | 292.42 |
| Smoothed unigram baseline | 209.91 |

The Transformer lost to the baseline on this small run. For example, the prefix
`भारत की भाषा` continued as `भारत की भाषातासलास् बाड़ीकाशले बच्च…`, which is not
a coherent completion. Other prompts such as `बारिश के बाद` and `पुस्तकालय में`
showed the same limitation. This result is useful as a pipeline check, not a
quality claim for the legacy checkpoint.

## Hindi quality and CPU benchmark

See the [measured pilot and reproduction commands](docs/cpu-benchmark.md).
The benchmark compares two HindiGPT sizes on the same training data and adds
a public-model reference for held-out Hindi text and CPU inference speed.

## Three-seed quality experiment

See [the quality milestone](docs/quality-milestone.md) for a larger
deduplicated Hindi corpus, a byte-fallback tokenizer, and comparison against
unigram and bigram baselines.

## Optional: retrain with uploaded documents

Put only text you have permission to train on into `uploads/`. The watcher
supports TXT, DOCX, and text-based PDF (PDF extraction requires installing
`pypdf` separately; scanned PDFs need OCR first).

```sh
python custom_agent.py --data examples/hindi_smoke.jsonl --run-once --tiny
```

Omit `--run-once` to poll, or `--tiny` for the default model configuration.
The watcher adds unique uploads to **train** without altering validation/test.
It retrains from scratch and writes each model/tokenizer pair to a new run
directory; `runs/watcher/latest.json` points to the last successful run.
The source corpus and old checkpoints are not overwritten. This is batch
retraining, not continual learning or an autonomous agent.
