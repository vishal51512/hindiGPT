# HindiGPT on a single CPU thread

The standalone C++17 executable takes token IDs and performs FP32 greedy decoding.
Python handles SentencePiece, export and comparison. The frozen checkpoint is
`hindi_gpt.pth` from commit `e415f049` with `tokenizer/hindi.model` and the
legacy configuration in `generate.py`. It has six post-norm blocks, eight heads,
width 256, hidden width 1024, 16,000 vocabulary entries and 128 learned positions.

## Reproduce

Use Linux, GNU Make, GCC and Python 3.12 in a fresh virtual environment.
Run from the repository root.

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt numpy==2.2.6
make native
make test-native
make benchmark-native
```

The build targets the current CPU. Rebuild on a different machine with
`make -B native`. The benchmark includes export and parity checks. Outputs go
to `runs/native/`, including the binary checkpoint, fixture metadata,
PyTorch reference tensors (`legacy.N.pt`) and raw timings (`results.json`).

For example, भारत encodes to ID 198. After export, generate four tokens with

```sh
runs/native/hindi runs/native/legacy.bin cached 4 - 198
```

The first two columns are seconds to the first greedy choice and seconds for
the remaining choices. The following IDs should be `17 1256 2437 15225`.
Use `uncached` to recompute the prefix or replace `-` with a file path to
write raw FP32 logits in step-major order. The reserved value `bench` selects
one warmup and five timed repetitions. No sliding window is applied.
A request must satisfy `prompt_length + output_count - 1 <= 128` because
the final prediction is returned without embedding it.

## Correctness

[Golden fixtures](../checks/native-golden.json) pin SHA-256 hashes, input IDs
and exact greedy outputs. CI starts with a seeded tiny model and compares both
modes to the PyTorch model on every step, including a 127-token prompt with
two predictions. Each vocabulary logit must satisfy
`abs(error) <= 1e-4 + 1e-5 * abs(reference)` to allow different FP32 reduction
orders. The largest absolute difference observed on the legacy model was
0.00001145 (rounded up). All 77 greedy choices matched in each mode.
Negative tests cover truncated and extra bytes, bad magic, invalid dimensions,
nonfinite weights, invalid IDs, empty input and context overflow.

The HGP1 file starts with four ASCII magic bytes followed by six little-endian
uint32 fields (vocabulary size, width, heads, layers, hidden width, context).
Row-major IEEE FP32 tensors follow in export order. Token and position tables
come first. Each block stores query, key, value, output, FFN expansion, FFN
contraction and both layer norms. The final norm and vocabulary projection
come last. Each module stores its weight then bias if present. Attention reads
only positions up to the current index. The loader validates shape limits and
exact payload length before allocating tensors. The file has no internal checksum.

## Measured results

AMD EPYC 9V74 cloud CPU, GCC 14.2.0 with `-O3 -march=native -fopenmp-simd`,
PyTorch 2.8.0+cpu, batch one, one thread per implementation. The SIMD flag
enables vectorized reductions without a thread pool.

| Mode | Median first token (ms) | Median decode (tokens/s) | Peak RSS (MiB) |
| --- | ---: | ---: | ---: |
| PyTorch uncached | 12.69 | 53.73 | 302.44 |
| C++ uncached | 7.09 | 38.55 | 53.14 |
| C++ cached | 6.56 | 405.20 | 53.14 |

[Raw measurements](../benchmarks/native-results.json) cover भारत, आज सुबह जब सूरज निकला तो,
and हिंदी साहित्य और भारतीय संस्कृति का इतिहास (1, 6 and 7 IDs). Each
mode runs in a fresh process for each prompt, generating 24 tokens per request.
The medians pool 15 trials per mode. First-token time includes prefill and
argmax. Decode rate divides 23 by the remaining seconds. Startup, loading,
tokenization and output printing are excluded. Peak memory is the maximum
Linux VmHWM across the three processes per mode, including runtime and loading.
Each process has one peak repeated across its five rows.

Caching increased median C++ decode throughput **10.51×**. Both paths use
the same 1.5 MiB of preallocated key and value storage. Uncached forward
overwrites all visible rows every step. Cached forward appends one row per
layer after prefill. Both prefill identically, so small first-token differences
can reflect timing noise. The original PyTorch forward projects every position
to vocabulary logits while C++ projects only the final position. The two
C++ rows isolate cache reuse. Results are specific to these short prompts,
hardware and software versions.
