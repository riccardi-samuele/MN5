# MN5 benchmarks

## Benchmark on your machine

Run `python3 mn5.py prepare` if you have not downloaded the model yet. Stop any running server first. The runner starts its own process and stops it when done. Use a new output directory each time. Keep raw logs private.

```bash
python3 mn5.py plan
python3 mn5.py corpus
python3 mn5.py run --suite smoke --arms mtp2 --output runs/smoke
python3 mn5.py run --output runs/256k
python3 report.py runs/256k
```

The public workload uses selected library files from the verified [CPython 3.12.3 source archive](https://www.python.org/ftp/python/3.12.3/Python-3.12.3.tar.xz). The resulting UTF-8 corpus has SHA-256 `ea73a355522f0ee337924038b538fd2f8a0e0b280284b715b288cfd45412667d`. Use `--corpus FILE` with run for your own text. MN5 tokenizes blocks locally through NInfer-all and constructs each prompt to the exact input length.

The default run asks three questions, checks retrieval of three values at 5%, 50% and 95% of the context, then tests a simulated tool call. Use `--runs 2` to repeat on a fresh process or `--arms plain mtp2` to compare against speculative decoding disabled. The report counts early stops separately and computes aggregate speed on full completions. Its sustained threshold field applies only to the 128K long suite.

## Reading reasoning counters

The speed suite uses raw token completions to preserve the original workload. It does not test the interactive chat budget. New request receipts count tokens inside the leading Tekken v15 reasoning block in `thinking_tokens` and check for nonblank decoded text after it in `has_answer`. The report counts requests without visible text in `without_answer` when those fields are available. No generated text is saved in these receipts. An output that fills the requested length counts for throughput even if it has no answer.

In the original two debugging runs the native counters recorded 4,095 reasoning tokens out of 4,096 generated tokens each. Both reached the output limit. The six-run aggregate measures decode speed and cannot establish task success.

## What 208.06 tok/s means

The original experiment ran on one RTX 5090 (32 GB, 575 W), PCIe 5.0 x16, AMD EPYC 9754, 241.6 GiB container RAM limit, NVIDIA driver 620.73.04. About 44.6 GiB of host memory was pinned for weights alone. Desktop CPU and memory performance can change results substantially.

| Server capacity | Requests | Decode tok/s | Mean first token | Mean client time |
|---:|---:|---:|---:|---:|
| 532,480 | 3 | 207.95 | 33.17 s | 52.98 s |
| 270,336 (default) | 3 | 208.17 | 33.41 s | 53.21 s |
| Combined | 6 | 208.06 | 33.29 s | 53.09 s |

Each request processed **262,144 fresh input tokens** with no prefix reuse. Three questions covered code review, test writing and debugging. Input and output token hashes matched per question across two launches on the same host. The larger launch had already run 128K prompts. Expert cache state could vary. Temperature was zero, seed 42, high reasoning effort. Generated token counts include reasoning.

Individual results ranged from **196.43 to 223.31 tok/s**. Decode counts 4,095 intervals per completion and excludes prefill. The combined rate divides total intervals by total decode seconds. Draft acceptance was 73.86%. Speed depends on text and speculation success.

The original input included a private project snapshot and Python library files. The public CPython workload has [separate GPU measurements with and without steering](STEERING.md#rtx-5090-results). The CSV lets anyone check the original arithmetic and hash consistency. It cannot reconstruct private prompts or independently validate hardware.

```bash
python3 benchmarks/verify.py
python3 -m pytest -q  # optional, requires pytest
```
