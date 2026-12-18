# MN5

Serve and benchmark **Mistral 5 Nano Preview** on one **RTX 5090**. MN5 pins the model and runtime, configures CPU expert offload and runs single-stream benchmarks. [NInfer-all](https://github.com/iamwavecut/ninfer-all) supplies the inference engine, API server and CUDA kernels.

**208.06 tok/s decode at 256K input** on the original code workload. Six single-stream completions, 4,096 generated tokens each, 33.29 s mean time to first token. The host CPU and RAM matter. [Inspect the six measurements](benchmarks/256k.csv) or [read the methodology](#what-20806-toks-means).

## Start the server

On Linux x86-64 with Python 3.11+, curl, GNU tar, zstd and a CUDA 13.4 compatible driver, run the following commands. Allow at least 65 GiB of free disk and substantial system RAM. The model file alone is 61.1 GB. Review the [original model](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) and [MXFP4 conversion](https://huggingface.co/WaveCut/NemoChonk-Nano-95B-A7B-Preview-MXFP4-NInfer-all) terms before downloading.

```bash
git clone https://github.com/riccardi-samuele/MN5.git
cd MN5
python3 mn5.py prepare
python3 mn5.py serve
```

The foreground server listens on 127.0.0.1:8080. Use Ctrl+C to stop it. Run the benchmark separately with the GPU free.

From a second terminal, try a chat request.

```bash
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"nemochonk-nano","messages":[{"role":"user","content":"Write a Python binary search."}],"max_tokens":1024,"reasoning_effort":"low","temperature":0}'
```

Use `--port 9000` to change the port. The server binds to loopback with no authentication. The launcher selects GPU 0. Downloads go to `~/.cache/mn5` by default. Pass the same `--root /path/to/cache` to each command for a different location. Startup reads the model file to verify its SHA-256 before launching.

## Benchmark on your machine

Stop any running server first. The runner starts its own process and stops it when done. Use a new output directory each time. Keep raw logs private.

```bash
python3 mn5.py plan
python3 mn5.py corpus
python3 mn5.py run --suite smoke --arms mtp2 --output runs/smoke
python3 mn5.py run --output runs/256k
python3 report.py runs/256k
```

The public workload uses selected library files from the verified [CPython 3.12.3 source archive](https://www.python.org/ftp/python/3.12.3/Python-3.12.3.tar.xz). The resulting UTF-8 corpus has SHA-256 `ea73a355522f0ee337924038b538fd2f8a0e0b280284b715b288cfd45412667d`. Use `--corpus FILE` with run for your own text. MN5 tokenizes blocks locally through NInfer-all and constructs each prompt to the exact input length.

The default run asks three questions, checks retrieval of three values at 5%, 50% and 95% of the context, then tests a simulated tool call. Use `--runs 2` to repeat on a fresh process or `--arms plain mtp2` to compare against speculative decoding disabled. The report counts early stops separately and computes aggregate speed on full completions. Its sustained threshold field applies only to the 128K long suite.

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

## Profile and credits

[The pinned profile](nano.json) selects NInfer-all 2026-12-18.13 and the WaveCut MXFP4 conversion. MN5 uses host expert residency, automatic DMA sharing, 12 CPU workers, FP8 KV cache, one sequence and two MTP drafts with a 0.5 probability floor. The default 270,336 positions leave 8,192 positions beyond the input for generation and speculation.

MN5 provides the launcher, tuned profile, benchmark and reporting tools. The engine, weights and CPython source archive are downloaded separately from their respective publishers. Their terms apply independently.

## Remote GPU

Clone MN5 and run `python3 mn5.py prepare` on your Linux GPU host. Set up a trusted SSH alias such as `gpu` with its user, port, identity and verified host key. On the client, choose one of these commands.

```bash
# Start the server on the GPU host and forward it to your laptop
python3 remote.py --start /workspace/MN5 gpu --root /workspace/mn5-cache

# Or connect to an existing server, leaving it running on disconnect
python3 remote.py gpu
```

Use the same cache directory you prepared on the remote host. Point your OpenAI-compatible client at `http://127.0.0.1:8080/v1`, model `nemochonk-nano`. Wait for `curl -fsS http://127.0.0.1:8080/v1/models` to succeed. Put SSH options before the host, server options after it. Press Ctrl+C twice within five seconds if the foreground server asks for confirmation. SSH disconnects never pause or release a cloud GPU. Check billing separately.

## Pi and steering

Run `python3 pi_profile.py` on your client, then start Pi using the isolated provider below. Use `--port` with the profile generator to match a custom tunnel. The local API credential is a placeholder. Keep the port private.

```bash
PI_CODING_AGENT_DIR="$HOME/.mn5/pi" pi --provider mn5 --model nemochonk-nano --thinking low
```

[Build and evaluate experimental CUDA steering](STEERING.md) to compare post-FFN projection strengths with the unmodified model. The same profile works over SSH and directly on the GPU host.
