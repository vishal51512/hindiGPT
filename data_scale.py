"""Paired data-size study on the repository's Hindi training files."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

import sentencepiece as spm

from lm_data import TokenWindows, read_documents
from quality_baseline import evaluate
from quality_corpus import build
from quality_runs import CONFIG, SEEDS


def digest(data):
    return hashlib.sha256(data).hexdigest()


def rows():
    for path in sorted(Path("train").glob("*.txt"), key=lambda p: digest(p.name.encode())):
        yield dict(id=path.name, text=path.read_text(encoding="utf-8"))


def score(data, run):
    docs = read_documents(data)
    tokenizer = spm.SentencePieceProcessor(model_file=str(run / "tokenizer.model"))
    metrics = json.loads((run / "metrics.json").read_text())
    cfg = metrics["config"]
    train, test = [TokenWindows(docs[k], tokenizer, cfg["seq_len"]) for k in ("train", "test")]
    bigram = evaluate(train, test, cfg["vocab_size"])
    for text in docs["test"]:
        if tokenizer.decode(tokenizer.encode(text)) != text:
            raise ValueError("Lossy test tokenization")
    targets = metrics["test"]["target_tokens"]
    if targets != bigram["test_tokens"] or targets != metrics["unigram_test"]["target_tokens"]:
        raise ValueError("Different target counts")
    nbytes = sum(len(text.encode()) for text in docs["test"])

    def bpb(ppl):
        return math.log2(ppl) * targets / nbytes

    return dict(
        seed=metrics["seed"],
        config=cfg,
        epoch=metrics["best_epoch"],
        vocabulary=digest((run / "tokenizer.vocab").read_bytes()),
        train_targets=sum(len(x) - 1 for x in train.examples),
        test_targets=targets,
        test_bytes=nbytes,
        model_bpb=bpb(metrics["test"]["perplexity"]),
        unigram_bpb=bpb(metrics["unigram_test"]["perplexity"]),
        bigram_bpb=bpb(bigram["test_perplexity"]),
    )


def corpus(docs, size):
    selected = docs[:size] + docs[640:]
    return "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in selected).encode()


def summarize(root, docs, stats):
    result = dict(filter_counts=stats, train_args=list(CONFIG), arms={})
    configs = []
    for size in (320, 640):
        data = root / f"{size}.jsonl"
        if data.read_bytes() != corpus(docs, size):
            raise ValueError("Corpus or split changed")
        records = [score(data, root / f"{size}-{seed}") for seed in SEEDS]
        if tuple(r["seed"] for r in records) != SEEDS:
            raise ValueError("Unexpected seeds")
        for key in ("vocabulary", "test_targets", "train_targets", "unigram_bpb", "bigram_bpb"):
            if len({r[key] for r in records}) != 1:
                raise ValueError(f"Inconsistent {key} across seeds")
        configs.extend(r["config"] for r in records)
        values = [r["model_bpb"] for r in records]
        result["arms"][size] = dict(
            sha256=digest(data.read_bytes()),
            runs=records,
            mean=statistics.mean(values),
            sd=statistics.stdev(values),
        )
    if any(config != configs[0] for config in configs):
        raise ValueError("Architecture changed")
    (root / "results.json").write_text(json.dumps(result, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="New output directory")
    parser.add_argument("--score-only", action="store_true", help="Rescore existing runs")
    args = parser.parse_args()
    root = args.root
    docs, stats = build(rows(), (640, 40, 64), 400, 0.80, 42)
    if not args.score_only:
        root.mkdir(parents=True, exist_ok=False)
        for size in (320, 640):
            data = root / f"{size}.jsonl"
            data.write_bytes(corpus(docs, size))
            for seed in SEEDS:
                run = root / f"{size}-{seed}"
                cmd = [
                    sys.executable,
                    "train.py",
                    "--data",
                    str(data),
                    "--output",
                    str(run),
                    "--threads",
                    "1",
                    "--device",
                    "cpu",
                    "--seed",
                    str(seed),
                    *CONFIG,
                ]
                subprocess.run(cmd, check=True)
    summarize(root, docs, stats)


if __name__ == "__main__":
    main()
