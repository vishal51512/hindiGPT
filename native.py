"""Export, verify and benchmark the tracked legacy HindiGPT on Linux."""

import hashlib
import json
from pathlib import Path
import statistics
import struct
import subprocess
import sys
import time

import sentencepiece as spm
import torch

from generate import LEGACY
from model import HindiGPT

ROOT = Path("runs/native")
EXE = ROOT / "hindi"
WEIGHTS = ROOT / "legacy.bin"
CHECKPOINT = Path("hindi_gpt.pth")
TOKENIZER = Path("tokenizer/hindi.model")
PROMPTS = ["भारत", "आज सुबह जब सूरज निकला तो", "हिंदी साहित्य और भारतीय संस्कृति का इतिहास"]
MODES = ("uncached", "cached")


def legacy():
    with torch.device("meta"):
        model = HindiGPT(**LEGACY)
    state = torch.load(CHECKPOINT, weights_only=True, map_location="cpu")
    model.load_state_dict(state, assign=True)
    return model.eval()


def export(model, config, path):
    fields = ("vocab_size", "d_model", "num_heads", "num_layers", "hidden_dim", "seq_len")
    with path.open("wb") as f:
        f.write(struct.pack("<4s6I", b"HGP1", *(config[k] for k in fields)))
        modules = [model.token_embedding, model.position_embedding]
        for b in model.blocks:
            a = b.attention
            if not torch.equal(a.mask, torch.ones_like(a.mask).tril()):
                raise ValueError("Expected causal mask")
            modules.extend(
                [a.query, a.key, a.value, a.out, b.ffn.net[0], b.ffn.net[2], b.norm1, b.norm2]
            )
        for module in [*modules, model.norm, model.lm_head]:
            for param in module.parameters():
                f.write(param.detach().numpy().astype("<f4", copy=False).tobytes())


@torch.inference_mode()
def greedy(model, prompt, count, trace=False):
    ids = list(prompt)
    rows = []
    start = time.perf_counter()
    for i in range(count):
        logits = model(torch.tensor([ids]))[0, -1]
        ids.append(logits.argmax().item())
        if i == 0:
            first = time.perf_counter()
        if trace:
            rows.append(logits.clone())
    end = time.perf_counter()
    return first - start, end - first, ids[len(prompt) :], rows


def command(path, mode, ids, count, dump="-"):
    return [EXE, path, mode, str(count), dump, *map(str, ids)]


def verify(model, path, cases):
    worst = 0
    greedy_ids = []
    for i, (ids, count) in enumerate(cases):
        _, _, tokens, rows = greedy(model, ids, count, True)
        greedy_ids.append(tokens)
        expected = torch.stack(rows)
        torch.save(dict(prompt=ids, tokens=tokens, logits=expected), path.with_suffix(f".{i}.pt"))
        for mode in MODES:
            dump = path.with_suffix(".logits")
            result = subprocess.check_output(command(path, mode, ids, count, dump), text=True)
            got = list(map(int, result.splitlines()[0].split()[2:]))
            if got != tokens or dump.stat().st_size != expected.numel() * 4:
                raise ValueError(f"{mode} case {i}: {got} vs {tokens}")
            actual = torch.from_file(str(dump), size=expected.numel()).view_as(expected)
            torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-5)
            worst = max(worst, (actual - expected).abs().max().item())
    print(path, "max absolute error", worst)
    return greedy_ids


def test():
    torch.manual_seed(42)
    cfg = dict(vocab_size=31, d_model=12, num_heads=3, num_layers=2, hidden_dim=27, seq_len=8)
    path = ROOT / "tiny.bin"
    tiny = HindiGPT(**cfg).eval()
    export(tiny, cfg, path)
    verify(tiny, path, [([0], 8), ([30] * 8, 1)])
    raw = path.read_bytes()
    bad = ROOT / "bad.bin"
    for payload in (
        b"",
        b"junk" + raw[4:],
        raw[:-1],
        raw + b"x",
        raw[:12] + bytes(4) + raw[16:],
        raw[:-4] + struct.pack("<f", float("nan")),
    ):
        bad.write_bytes(payload)
        reject(command(bad, "cached", [0], 1))
    for mode in MODES:
        for ids, count in [([], 1), ([-1], 1), ([31], 1), ([1] * 8, 2), ([1], 0)]:
            reject(command(path, mode, ids, count))
    model = legacy()
    export(model, LEGACY, WEIGHTS)
    tokenizer = spm.SentencePieceProcessor(model_file=str(TOKENIZER))
    if tokenizer.get_piece_size() != LEGACY["vocab_size"]:
        raise ValueError("Vocabulary mismatch")
    prompts = [tokenizer.encode(p) for p in PROMPTS]
    near = tokenizer.encode((PROMPTS[-1] + " ") * 128)[:127]
    cases = [(ids, 24) for ids in prompts] + [([prompts[0][0]], 3), (near, 2)]
    outputs = verify(model, WEIGHTS, cases)
    metadata = dict(
        config=LEGACY,
        prompts=PROMPTS,
        cases=cases,
        hashes={
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (CHECKPOINT, TOKENIZER, WEIGHTS)
        },
    )
    golden = json.loads(Path("checks/native-golden.json").read_text())
    if json.loads(json.dumps(dict(metadata, greedy=outputs))) != golden:
        raise ValueError("Checkpoint, tokenizer, prompt IDs or greedy reference changed")
    (ROOT / "fixtures.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2))


def reject(cmd):
    if subprocess.run(cmd, capture_output=True).returncode != 1:
        raise ValueError(f"Expected clean rejection: {cmd}")


def worker(ids, count):
    model = legacy()
    greedy(model, ids, count)
    for _ in range(5):
        first, decode, tokens, _ = greedy(model, ids, count)
        print(first, decode, *tokens)
    print(
        next(
            s for s in Path("/proc/self/status").read_text().splitlines() if s.startswith("VmHWM:")
        )
    )


def benchmark():
    test()
    metadata = json.loads((ROOT / "fixtures.json").read_text())
    samples = {mode: [] for mode in ("torch", *MODES)}
    for i, (ids, count) in enumerate(metadata["cases"][: len(PROMPTS)]):
        reference = torch.load(WEIGHTS.with_suffix(f".{i}.pt"), weights_only=True)["tokens"]
        for mode, records in samples.items():
            cmd = (
                [sys.executable, __file__, "worker", str(count), *map(str, ids)]
                if mode == "torch"
                else command(WEIGHTS, mode, ids, count, "bench")
            )
            *lines, memory = subprocess.check_output(cmd, text=True).strip().splitlines()
            if len(lines) != 5 or not memory.startswith("VmHWM:"):
                raise ValueError("Expected five trials and Linux peak RSS")
            for line in lines:
                first, decode, *tokens = line.split()
                if list(map(int, tokens)) != reference:
                    raise ValueError("Benchmark greedy mismatch")
                records.append(
                    dict(
                        prompt=i,
                        first_ms=float(first) * 1000,
                        tokens_s=(count - 1) / float(decode),
                        peak_kib=int(memory.split()[1]),
                    )
                )
    for mode, records in samples.items():
        print(
            mode,
            *(statistics.median(r[k] for r in records) for k in ("first_ms", "tokens_s")),
            max(r["peak_kib"] for r in records) / 1024,
        )
    metadata.update(torch=str(torch.__version__), samples=samples)
    (ROOT / "results.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    ROOT.mkdir(exist_ok=True, parents=True)
    if sys.argv[1:] == ["test"]:
        test()
    elif sys.argv[1:] == ["benchmark"]:
        benchmark()
    elif sys.argv[1:2] == ["worker"]:
        worker(list(map(int, sys.argv[3:])), int(sys.argv[2]))
    else:
        sys.exit("usage: python native.py test|benchmark")
